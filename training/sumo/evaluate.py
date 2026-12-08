# Evaluates saved PPO/DQN checkpoints on 20 dev test seeds (100000..100019), merges with sumo_baselines.csv, and plots docs/ai_vs_baselines.png.
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import DQN, PPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines_sumo import SCENARIOS, TEST_SEEDS, record_stage_timing
from junction_env import DEFAULT_REWARD_SCALE, eval_worker_main

POLICY_DISPLAY_NAMES = {
    "fixed": "Best Tuned Fixed",
    "capped60": "Capped <=60s Fixed",
    "webster": "Webster Fixed",
    "heuristic": "Best Queue Heuristic",
    "queue_heuristic_5s": "Best Queue Heuristic 5s",
}


# Infers observation version (1 for 19-dim, 2 for 21-dim) from a loaded SB3 checkpoint's observation space.
# Keeps evaluate.py compatible with both v1 (19-dim) and v2 (21-dim) models automatically.
def infer_obs_version(model: PPO | DQN) -> int:
    shape = tuple(getattr(model.observation_space, "shape", ()) or ())
    if shape == (19,):
        return 1
    if shape == (21,):
        return 2
    raise ValueError(f"Unsupported observation_space.shape {shape}; expected (19,) or (21,).")


class ParallelPolicyEvaluator:
    """Evaluates any SB3 model deterministically across spawned SUMO workers without serializing PyTorch."""

    # Spawns `n_workers` persistent SUMO environment subprocesses with isolated C++ state.
    # Reusing this pool across validation checkpoints avoids repeated Python interpreter startups.
    def __init__(
        self,
        n_workers: int = 4,
        episode_length_seconds: float = 3600.0,
        reward_scale: float = DEFAULT_REWARD_SCALE,
        wait_penalty_weight: float = 0.1,
        use_libsumo: bool = True,
        obs_version: int = 1,
    ) -> None:
        self.n_workers = max(1, int(n_workers))
        self.obs_version = int(obs_version)
        self._ctx = mp.get_context("spawn")
        self._parent_conns: list[Any] = []
        self._procs: list[Any] = []

        for idx in range(self.n_workers):
            parent_conn, child_conn = self._ctx.Pipe()
            proc = self._ctx.Process(
                target=eval_worker_main,
                args=(
                    child_conn,
                    idx,
                    episode_length_seconds,
                    reward_scale,
                    wait_penalty_weight,
                    use_libsumo,
                    self.obs_version,
                ),
            )
            proc.start()
            child_conn.close()
            self._parent_conns.append(parent_conn)
            self._procs.append(proc)

    # Queries the initialized validation worker process for its environment observation_space.shape.
    # Confirms validation workers match training workers cleanly before RL rollouts begin.
    def get_obs_shape(self) -> tuple[int, ...]:
        self._parent_conns[0].send(("obs_shape",))
        return tuple(self._parent_conns[0].recv())

    # Runs deterministic model inference on all `(scenario, seed)` pairs and returns result dicts.
    # Executes waves of `n_workers` episodes in lock-step using batched `model.predict(obs, deterministic=True)`.
    def evaluate(
        self,
        model: PPO | DQN,
        policy_name: str,
        tasks: list[tuple[str, int]],
        deterministic: bool = True,
    ) -> list[dict[str, object]]:
        results: list[dict[str, object]] = []
        for wave_start in range(0, len(tasks), self.n_workers):
            wave = tasks[wave_start : wave_start + self.n_workers]
            active_count = len(wave)

            for i, (scenario, seed) in enumerate(wave):
                self._parent_conns[i].send(("reset", scenario, seed))
            obs_list = [self._parent_conns[i].recv() for i in range(active_count)]
            obs_batch = np.stack(obs_list, axis=0)

            alive = [True] * active_count
            ep_returns = [0.0] * active_count
            while any(alive):
                active_indices = [i for i, is_alive in enumerate(alive) if is_alive]
                sub_obs = obs_batch[active_indices]
                actions, _ = model.predict(sub_obs, deterministic=deterministic)
                for idx_pos, worker_i in enumerate(active_indices):
                    self._parent_conns[worker_i].send(("step", int(actions[idx_pos])))

                for worker_i in active_indices:
                    obs_next, rew, done, payload = self._parent_conns[worker_i].recv()
                    ep_returns[worker_i] += rew
                    obs_batch[worker_i] = obs_next
                    if done:
                        alive[worker_i] = False
                        scenario, seed = wave[worker_i]
                        results.append(
                            {
                                "scenario": scenario,
                                "policy": policy_name,
                                "param_a": 0.0,
                                "param_b": 0.0,
                                "seed": int(seed),
                                "ep_return": float(ep_returns[worker_i]),
                                **payload,
                            }
                        )
        return results

    # Terminates all spawned evaluation worker subprocesses cleanly.
    # Must be called on exit so no SUMO background processes linger.
    def close(self) -> None:
        for conn in self._parent_conns:
            try:
                conn.send(("close",))
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
        self._parent_conns.clear()
        self._procs.clear()


# Loads a saved SB3 checkpoint, auto-detecting PPO vs DQN if `--algo` is not forced.
# Runs on CPU with single-thread PyTorch so inference stays deterministic and low-overhead.
def load_sb3_model(model_path: Path, algo_hint: str | None = None) -> tuple[PPO | DQN, str]:
    torch.set_num_threads(1)
    if algo_hint:
        cls = PPO if algo_hint.lower() == "ppo" else DQN
        return cls.load(str(model_path), device="cpu"), algo_hint.lower()

    stem_lower = model_path.as_posix().lower()
    order = [("dqn", DQN), ("ppo", PPO)] if "dqn" in stem_lower else [("ppo", PPO), ("dqn", DQN)]
    last_err: Exception | None = None
    for name, cls in order:
        try:
            return cls.load(str(model_path), device="cpu"), name
        except Exception as exc:
            last_err = exc
            try:
                return (
                    cls.load(
                        str(model_path),
                        device="cpu",
                        custom_objects={"learning_rate": 3e-4, "clip_range": 0.2},
                    ),
                    name,
                )
            except Exception as fallback_exc:
                last_err = fallback_exc
    raise RuntimeError(f"Failed to load {model_path} as PPO or DQN: {last_err}")


# Loads baseline evaluation rows from results/sumo_baselines.csv into per-scenario/policy lists.
# Preserves parameter annotations so fixed/capped60/webster/heuristic display their tuned settings.
def load_baselines_csv(csv_path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                {
                    "scenario": r["scenario"],
                    "policy": r["policy"],
                    "param_a": float(r["param_a"]),
                    "param_b": float(r["param_b"]),
                    "seed": int(r["seed"]),
                    "avg_delay": float(r["avg_delay"]),
                    "avg_queue": float(r["avg_queue"]),
                    "max_queue": int(float(r["max_queue"])),
                    "vehicles_served": int(float(r["vehicles_served"])),
                    "end_backlog": int(float(r["end_backlog"])),
                    "generated": int(float(r["generated"])),
                    "inserted": int(float(r["inserted"])),
                    "discharged": int(float(r["discharged"])),
                }
            )
    return rows


# Formats concise human-readable labels showing baseline parameters alongside policy names.
# Helps distinguish e.g. Best Tuned Fixed (100/40) from Capped <=60s (60/20) on plots and tables.
def _format_policy_label(policy: str, rows: list[dict[str, object]]) -> str:
    pa = float(rows[0]["param_a"])
    pb = float(rows[0]["param_b"])
    if policy == "fixed":
        return f"Tuned Fixed ({pa:.0f}/{pb:.0f}s)"
    if policy == "capped60":
        return f"Capped <=60s ({pa:.0f}/{pb:.0f}s)"
    if policy == "webster":
        return f"Webster ({pa:.0f}/{pb:.0f}s)"
    if policy == "heuristic":
        return f"Queue Heuristic (k={pa:.0f})"
    if policy == "queue_heuristic_5s":
        return f"Queue Heuristic 5s (k={pa:.0f})"
    return policy.upper()


# Plots 2x2 horizontal bar charts of average delay per scenario sorted best-to-worst with +/-1 std error bars.
# Visually compares RL agent(s) directly against tuned fixed, <=60s fixed, Webster, and both queue heuristics.
def save_ai_vs_baselines_chart(
    grouped: dict[str, dict[str, list[dict[str, object]]]], plot_path: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    for ax, sc in zip(axes.flat, SCENARIOS):
        entries: list[tuple[str, float, float, str]] = []
        for pol, rows in grouped[sc].items():
            delays = [float(r["avg_delay"]) for r in rows]
            mean_d = float(np.mean(delays))
            std_d = float(np.std(delays))
            label = _format_policy_label(pol, rows)
            is_ai = pol not in POLICY_DISPLAY_NAMES
            if is_ai:
                color = "#16a34a"
            elif pol == "queue_heuristic_5s":
                color = "#0284c7"
            elif pol == "heuristic":
                color = "#2563eb"
            else:
                color = "#64748b"
            entries.append((label, mean_d, std_d, color))

        entries.sort(key=lambda item: item[1])
        labels = [e[0] for e in entries]
        means = [e[1] for e in entries]
        stds = [e[2] for e in entries]
        colors = [e[3] for e in entries]
        y_pos = np.arange(len(labels))

        bars = ax.barh(
            y_pos,
            means,
            xerr=stds,
            capsize=4,
            color=colors,
            edgecolor="#0f172a",
            linewidth=0.8,
            error_kw={"ecolor": "#0f172a", "elinewidth": 1.1},
        )
        max_right = max(m + s for m, s in zip(means, stds))
        for bar, m, sd in zip(bars, means, stds):
            ax.text(
                m + sd + max_right * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{m:.1f} ± {sd:.1f} s",
                va="center",
                ha="left",
                fontsize=8.2,
                fontweight="bold" if bar.get_facecolor()[:3] == plt.matplotlib.colors.to_rgb("#16a34a") else "normal",
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.invert_yaxis()
        ax.set_xlim(0.0, max_right * 1.32)
        ax.set_title(f"{sc.capitalize()} Scenario (20 Unseen Test Seeds)", fontsize=10.8, fontweight="bold")
        ax.set_xlabel("Average Delay (s, incl. unfinished & backlog; lower is better)")
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        "AI Controller vs. Traffic Engineering Baselines in SUMO (Sorted Best to Worst)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# Resolves checkpoint training step provenance from sibling best_state.json / model.num_timesteps and prints it.
# Confirms which validation step best_model.zip was selected at alongside final checkpoint step counts.
def resolve_checkpoint_step(model_path: Path, model: PPO | DQN) -> int:
    model_step = int(getattr(model, "num_timesteps", 0))
    best_state_path = model_path.parent / "best_state.json"
    if best_state_path.exists() and "best" in model_path.stem.lower():
        state = json.loads(best_state_path.read_text(encoding="utf-8"))
        best_step = int(state.get("num_timesteps", model_step))
        best_core = state.get("best_core_delay")
        obs_v = state.get("obs_version", "?")
        core_str = f", val/mean_delay_core={float(best_core):.2f} s" if best_core is not None else ""
        print(
            f"[Checkpoint] {model_path.name} came from training step {best_step:,} "
            f"(obs_v={obs_v}{core_str}; {best_state_path})"
        )
        return best_step
    if "best" in model_path.stem.lower():
        print(
            f"[Checkpoint] {model_path.name}: best_state.json not found; "
            f"model.num_timesteps={model_step:,}"
        )
    else:
        print(f"[Checkpoint] {model_path.name}: trained to step {model_step:,}")
    return model_step


# Writes evaluated agent episode metrics to CSV including avg_delay, end_backlog, vehicles_served, max_wait, and switching stats.
# Preserves all 13 standard sumo_baselines.csv columns first so downstream parsers remain compatible.
def write_agent_eval_csv(rows: list[dict[str, object]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "scenario",
                "policy",
                "param_a",
                "param_b",
                "seed",
                "avg_delay",
                "avg_queue",
                "max_queue",
                "vehicles_served",
                "end_backlog",
                "generated",
                "inserted",
                "discharged",
                "max_wait",
                "switch_frac",
                "phase_changes",
                "longest_green_s",
                "obs_version",
                "model_step",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    str(r["scenario"]),
                    str(r["policy"]),
                    f"{float(r['param_a']):.2f}",
                    f"{float(r['param_b']):.2f}",
                    int(r["seed"]),
                    f"{float(r['avg_delay']):.4f}",
                    f"{float(r['avg_queue']):.4f}",
                    int(r["max_queue"]),
                    int(r["vehicles_served"]),
                    int(r["end_backlog"]),
                    int(r["generated"]),
                    int(r["inserted"]),
                    int(r["discharged"]),
                    f"{float(r['max_wait']):.4f}",
                    f"{float(r['switch_frac']):.4f}",
                    int(r["phase_changes"]),
                    f"{float(r['longest_green_s']):.2f}",
                    int(r["obs_version"]),
                    int(r["model_step"]),
                ]
            )


# CLI entrypoint: loads model(s), evaluates on dev test seeds (100,000..100,019), writes CSV, prints tables, and plots.
# Evaluates deterministically by default (pass --stochastic to also run deterministic=False) and compares against baselines.
def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    parser = argparse.ArgumentParser(description="Evaluate trained SUMO RL policy against baselines.")
    parser.add_argument(
        "--models",
        "--model",
        dest="models",
        type=Path,
        nargs="+",
        required=True,
        help="Path(s) to saved SB3 .zip model(s).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="dev",
        choices=["dev"],
        help="Seed split to evaluate ('dev' uses 100,000..100,019; 300,000..300,039 reserved for final report).",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Also run deterministic=False evaluation alongside deterministic=True.",
    )
    parser.add_argument(
        "--name",
        type=str,
        nargs="*",
        default=None,
        help="Optional policy label(s) corresponding to --models entries.",
    )
    parser.add_argument(
        "--algo",
        type=str,
        choices=["ppo", "dqn"],
        default=None,
        help="Optional algorithm override if auto-detection is ambiguous.",
    )
    parser.add_argument(
        "--baselines-csv",
        type=Path,
        default=repo_root / "results" / "sumo_baselines.csv",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=repo_root / "results" / "sumo_agent_eval.csv",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=repo_root / "docs" / "ai_vs_baselines.png",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=min(os.cpu_count() or 4, 8),
    )
    parser.add_argument("--episode-seconds", type=float, default=3600.0)
    parser.add_argument("--use-traci", action="store_true")
    args = parser.parse_args()

    if args.name and len(args.name) != len(args.models):
        raise ValueError("--name must match the number of --models arguments.")

    eval_seeds = TEST_SEEDS if args.seeds == "dev" else ()
    eval_modes = [(True, "det"), (False, "stoch")] if args.stochastic else [(True, "det")]

    total_t0 = time.monotonic()
    tasks = [(sc, seed) for sc in SCENARIOS for seed in eval_seeds]
    evaluators: dict[int, ParallelPolicyEvaluator] = {}

    all_agent_rows: list[dict[str, object]] = []
    agent_labels: list[str] = []
    used_base_labels: set[str] = set()
    try:
        for idx, model_path in enumerate(args.models):
            model, detected_algo = load_sb3_model(model_path, args.algo)
            obs_ver = infer_obs_version(model)
            model_step = resolve_checkpoint_step(model_path, model)
            if obs_ver not in evaluators:
                setup_t0 = time.monotonic()
                evaluators[obs_ver] = ParallelPolicyEvaluator(
                    n_workers=args.n_workers,
                    episode_length_seconds=args.episode_seconds,
                    reward_scale=DEFAULT_REWARD_SCALE,
                    wait_penalty_weight=0.1,
                    use_libsumo=not args.use_traci,
                    obs_version=obs_ver,
                )
                record_stage_timing(
                    "evaluate.py",
                    f"spawn_eval_workers_v{obs_ver}",
                    time.monotonic() - setup_t0,
                )
            evaluator = evaluators[obs_ver]

            if args.name:
                base_label = args.name[idx]
            else:
                stem = model_path.stem or f"{detected_algo}_agent"
                base_label = stem
                if base_label in used_base_labels and model_path.parent.name:
                    base_label = f"{model_path.parent.name}_{stem}"
                if base_label in used_base_labels:
                    base_label = f"{base_label}_{idx}"
            used_base_labels.add(base_label)

            for det_flag, suffix in eval_modes:
                pol_label = f"{base_label}_{suffix}"
                agent_labels.append(pol_label)
                print(
                    f"Evaluating {pol_label} ({model_path}, obs_v{obs_ver}, deterministic={det_flag}) "
                    f"on {len(tasks)} {args.seeds} episodes..."
                )
                stage_t0 = time.monotonic()
                rows = evaluator.evaluate(model, pol_label, tasks, deterministic=det_flag)
                for r in rows:
                    r["obs_version"] = obs_ver
                    r["model_step"] = model_step
                all_agent_rows.extend(rows)
                record_stage_timing(
                    "evaluate.py",
                    f"eval_{pol_label}",
                    time.monotonic() - stage_t0,
                    notes=f"{len(tasks)}_episodes_obs_v{obs_ver}",
                )
    finally:
        for ev in evaluators.values():
            ev.close()

    write_agent_eval_csv(all_agent_rows, args.out_csv)
    print(f"Saved {len(all_agent_rows)} agent test rows to {args.out_csv}")

    baseline_rows = load_baselines_csv(args.baselines_csv)
    grouped: dict[str, dict[str, list[dict[str, object]]]] = {sc: {} for sc in SCENARIOS}
    for row in baseline_rows + all_agent_rows:
        grouped[str(row["scenario"])].setdefault(str(row["policy"]), []).append(row)

    print(
        f"\n=== Unified SUMO Comparison ({args.seeds.upper()} Seeds: "
        f"{eval_seeds[0]:,}..{eval_seeds[-1]:,}) ==="
    )
    hdr = (
        f"{'Scenario':<10} | {'Controller':<26} | {'Avg Delay (s)':>17} | "
        f"{'Switch%':>7} | {'Chg/ep':>6} | {'MaxG(s)':>7} | {'AvgQueue':>8} | "
        f"{'Served':>7} | {'Backlog':>7} | {'MaxWait':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for sc in SCENARIOS:
        pol_items = sorted(
            grouped[sc].items(),
            key=lambda kv: float(np.mean([float(x["avg_delay"]) for x in kv[1]])),
        )
        for pol, rows in pol_items:
            delays = [float(r["avg_delay"]) for r in rows]
            queues = [float(r["avg_queue"]) for r in rows]
            served = [float(r["vehicles_served"]) for r in rows]
            bkls = [float(r["end_backlog"]) for r in rows]
            if "switch_frac" in rows[0]:
                sw_str = f"{100.0 * float(np.mean([float(r['switch_frac']) for r in rows])):6.1f}%"
                chg_str = f"{float(np.mean([float(r['phase_changes']) for r in rows])):6.1f}"
                maxg_str = f"{float(np.mean([float(r['longest_green_s']) for r in rows])):7.1f}"
            else:
                sw_str, chg_str, maxg_str = "      -", "     -", "      -"
            if "max_wait" in rows[0]:
                wait_str = f"{float(np.mean([float(r['max_wait']) for r in rows])):7.1f}"
            else:
                wait_str = "      -"
            label = _format_policy_label(pol, rows)
            print(
                f"{sc:<10} | {label:<26} | {np.mean(delays):7.2f} ± {np.std(delays):6.2f} | "
                f"{sw_str} | {chg_str} | {maxg_str} | {np.mean(queues):8.2f} | "
                f"{np.mean(served):7.1f} | {np.mean(bkls):7.2f} | {wait_str}"
            )
        print("-" * len(hdr))

    post_t0 = time.monotonic()
    print_paired_difference_table(grouped, agent_labels)
    save_ai_vs_baselines_chart(grouped, args.plot)
    print(f"Saved sorted comparison plot to {args.plot}")
    record_stage_timing("evaluate.py", "tables_and_plot", time.monotonic() - post_t0)
    record_stage_timing("evaluate.py", "total", time.monotonic() - total_t0)


# Returns two-sided 95% Student-t critical value for sample size `n` (uses exact t_{0.975, df} or scipy if available).
# Computes accurate confidence intervals on N=20 paired seed differences without assuming infinite-sample z=1.96.
def _t_crit_95(n: int) -> float:
    if n <= 1:
        return 0.0
    try:
        from scipy.stats import t as student_t

        return float(student_t.ppf(0.975, df=n - 1))
    except Exception:
        t_table = {19: 2.093024, 9: 2.262157, 4: 2.776445}
        return t_table.get(n - 1, 2.093024 if n >= 20 else 2.262157)


# Prints paired-seed mean difference and 95% CI of (agent delay - baseline delay) against best fixed and heuristics.
# Negative values indicate lower delay (improvement) over the reference controller on identical test seeds.
def print_paired_difference_table(
    grouped: dict[str, dict[str, list[dict[str, object]]]],
    agent_policies: list[str],
) -> None:
    print("\n=== Paired Per-Seed Delay Difference (Agent - Baseline, Mean & 95% CI over Dev Seeds) ===")
    hdr = (
        f"{'Scenario':<10} | {'Agent Policy':<22} | {'vs. Baseline':<20} | "
        f"{'Mean Diff (s)':>13} | {'95% CI (s)':>22} | Significant?"
    )
    print(hdr)
    print("-" * len(hdr))
    for sc in SCENARIOS:
        for agent_pol in agent_policies:
            agent_by_seed = {int(r["seed"]): float(r["avg_delay"]) for r in grouped[sc][agent_pol]}
            for base_pol, base_label in [
                ("fixed", "Best Tuned Fixed"),
                ("heuristic", "Best Queue Heuristic"),
                ("queue_heuristic_5s", "Queue Heuristic 5s"),
            ]:
                if base_pol not in grouped[sc]:
                    continue
                base_by_seed = {int(r["seed"]): float(r["avg_delay"]) for r in grouped[sc][base_pol]}
                common_seeds = sorted(set(agent_by_seed) & set(base_by_seed))
                diffs = np.array([agent_by_seed[s] - base_by_seed[s] for s in common_seeds], dtype=np.float64)
                mean_d = float(np.mean(diffs))
                se_d = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
                hw = _t_crit_95(len(diffs)) * se_d
                ci_lo, ci_hi = mean_d - hw, mean_d + hw
                if ci_hi < 0.0:
                    sig = "BETTER (CI < 0)"
                elif ci_lo > 0.0:
                    sig = "WORSE (CI > 0)"
                else:
                    sig = "tie (CI spans 0)"
                print(
                    f"{sc:<10} | {agent_pol:<22} | {base_label:<20} | "
                    f"{mean_d:+12.2f}s | [{ci_lo:+9.2f}, {ci_hi:+9.2f}] | {sig}"
                )
        print("-" * len(hdr))


if __name__ == "__main__":
    main()
