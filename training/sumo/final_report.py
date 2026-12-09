# Evaluates the 3 selected v2 PPO models (seeds 0, 100, 200) and all 5 frozen baselines on dev (100000+) or held-out final (300000+) seeds.
# Enforces --confirm-final and results/final_eval.lock for final seeds; outputs CSV, text report (a-d), and comparison chart.
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines_sumo import FINAL_TEST_SEEDS, SCENARIOS, TEST_SEEDS, record_stage_timing, run_sumo_batch
from evaluate import ParallelPolicyEvaluator, _t_crit_95, infer_obs_version, load_sb3_model
from junction_env import DEFAULT_REWARD_SCALE

BASELINE_ORDER = (
    ("fixed", "Tuned Fixed"),
    ("capped60", "Capped <=60s"),
    ("webster", "Webster"),
    ("heuristic", "Tick Heuristic"),
    ("queue_heuristic_5s", "5s Heuristic"),
)
DEFAULT_AI_MODELS = (
    ("v2_s0", "models/v2_s0_selected.zip"),
    ("v2_s100", "models/v2_s100_selected.zip"),
    ("v2_s200", "models/v2_s200_selected.zip"),
)
STAGE2_AI_MODELS = (
    ("v2_s0", "models/v2_s0_stage2.zip"),
    ("v2_s100", "models/v2_s100_stage2.zip"),
    ("v2_s200", "models/v2_s200_stage2.zip"),
)
MODEL_SETS = {
    "stage1": DEFAULT_AI_MODELS,
    "stage2": STAGE2_AI_MODELS,
}


# Reads frozen baseline parameters (param_a, param_b) for every (scenario, policy) from results/sumo_baselines.csv.
# Refuses to run if any required scenario or baseline controller is missing so no re-tuning occurs here.
def load_frozen_baseline_params(csv_path: Path) -> dict[tuple[str, str], tuple[float, float]]:
    frozen: dict[tuple[str, str], tuple[float, float]] = {}
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            key = (r["scenario"], r["policy"])
            if key not in frozen:
                frozen[key] = (float(r["param_a"]), float(r["param_b"]))

    missing = [
        (sc, pol)
        for sc in SCENARIOS
        for pol, _disp in BASELINE_ORDER
        if (sc, pol) not in frozen
    ]
    if missing:
        raise ValueError(f"Missing frozen baseline params in {csv_path}: {missing}")
    return frozen


# Evaluates all 5 frozen baselines on `eval_seeds` via baselines_sumo workers, deduplicating identical fixed pairs.
# Returns list of standardized row dicts containing avg_delay, avg_queue, max_queue, vehicles_served, end_backlog, max_wait.
def evaluate_frozen_baselines(
    frozen: dict[tuple[str, str], tuple[float, float]],
    eval_seeds: tuple[int, ...],
) -> list[dict[str, Any]]:
    unique_tasks: list[tuple[str, str, float, float, int]] = []
    seen_keys: set[tuple[str, str, float, float, int]] = set()
    specs: list[tuple[str, str, str, float, float]] = []

    for sc in SCENARIOS:
        for pol, _disp in BASELINE_ORDER:
            pa, pb = frozen[(sc, pol)]
            exec_mode = "fixed" if pol in ("fixed", "capped60", "webster") else pol
            specs.append((sc, pol, exec_mode, pa, pb))
            for seed in eval_seeds:
                key = (sc, exec_mode, round(pa, 2), round(pb, 2), int(seed))
                if key not in seen_keys:
                    seen_keys.add(key)
                    unique_tasks.append((sc, exec_mode, pa, pb, int(seed)))

    raw_rows = run_sumo_batch(unique_tasks, label="Frozen baselines evaluation")
    lookup: dict[tuple[str, str, float, float, int], tuple[Any, ...]] = {
        (str(r[0]), str(r[1]), round(float(r[2]), 2), round(float(r[3]), 2), int(r[4])): r
        for r in raw_rows
    }

    out_rows: list[dict[str, Any]] = []
    for sc, pol, exec_mode, pa, pb in specs:
        for seed in eval_seeds:
            r = lookup[(sc, exec_mode, round(pa, 2), round(pb, 2), int(seed))]
            out_rows.append(
                {
                    "group": "baseline",
                    "controller": pol,
                    "scenario": sc,
                    "param_a": float(pa),
                    "param_b": float(pb),
                    "eval_seed": int(seed),
                    "avg_delay": float(r[5]),
                    "avg_queue": float(r[6]),
                    "max_queue": int(r[7]),
                    "vehicles_served": int(r[8]),
                    "end_backlog": int(r[9]),
                    "switch_frac": float(r[13]),
                    "phase_changes": int(r[14]),
                    "longest_green_s": float(r[15]),
                    "max_wait": float(r[16]),
                }
            )
    return out_rows


# Saves all per-seed AI and baseline episode rows to results/final_report_<split>.csv.
# Includes avg_delay, avg_queue, max_queue, vehicles_served, end_backlog, max_wait, and switching metrics.
def write_final_csv(rows: list[dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "group",
        "controller",
        "scenario",
        "param_a",
        "param_b",
        "eval_seed",
        "avg_delay",
        "avg_queue",
        "max_queue",
        "vehicles_served",
        "end_backlog",
        "max_wait",
        "switch_frac",
        "phase_changes",
        "longest_green_s",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for r in rows:
            w.writerow(
                [
                    r["group"],
                    r["controller"],
                    r["scenario"],
                    f"{float(r['param_a']):.2f}",
                    f"{float(r['param_b']):.2f}",
                    int(r["eval_seed"]),
                    f"{float(r['avg_delay']):.4f}",
                    f"{float(r['avg_queue']):.4f}",
                    int(r["max_queue"]),
                    int(r["vehicles_served"]),
                    int(r["end_backlog"]),
                    f"{float(r['max_wait']):.4f}",
                    f"{float(r['switch_frac']):.4f}",
                    int(r["phase_changes"]),
                    f"{float(r['longest_green_s']):.2f}",
                ]
            )


# Formats tables (a), (b), (c), and (d) across the 3 AI seeds and 5 frozen baselines, returning the full report text.
# Computes exact paired 95% Student-t confidence intervals and significant-win counts out of 3 training seeds.
def build_report_text(
    split_name: str,
    eval_seeds: tuple[int, ...],
    ai_names: list[str],
    frozen: dict[tuple[str, str], tuple[float, float]],
    rows: list[dict[str, Any]],
) -> str:
    by_sc_ctrl: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by_sc_ctrl.setdefault((str(r["scenario"]), str(r["controller"])), []).append(r)

    lines: list[str] = [
        f"=== Final Multi-Seed Report ({split_name.upper()}: {len(eval_seeds)} seeds {eval_seeds[0]}..{eval_seeds[-1]}) ===",
        "",
        "--- (a) Mean Delay (s) per Scenario, AI Seed & Frozen Baseline (Mean +/- Std across eval seeds) ---",
    ]

    ctrl_list = ai_names + [pol for pol, _d in BASELINE_ORDER]
    lines.append(f"{'Scenario':<10} | {'Controller':<26} | {'Param':<11} | {'Mean +/- Std Delay (s)':>22}")
    lines.append("-" * 78)
    for sc in SCENARIOS:
        for pol in ctrl_list:
            rs = by_sc_ctrl[(sc, pol)]
            delays = [float(x["avg_delay"]) for x in rs]
            pa, pb = frozen.get((sc, pol), (0.0, 0.0))
            if pol in ai_names:
                lbl, p_str = pol, "obs_v2"
            else:
                disp = dict(BASELINE_ORDER)[pol]
                if pol in ("heuristic", "queue_heuristic_5s"):
                    p_str = f"k={pa:.0f}"
                else:
                    p_str = f"{pa:.0f}/{pb:.0f}s"
                lbl = f"{disp} ({p_str})"
            lines.append(
                f"{sc:<10} | {lbl:<26} | {p_str:<11} | {np.mean(delays):9.2f} +/- {np.std(delays):6.2f} s"
            )
        lines.append("-" * 78)

    lines.extend(
        [
            "",
            "--- (b) Across-Seed AI Summary (3 Training Seeds: s0, s100, s200 Mean Delay Statistics) ---",
            f"{'Scenario':<10} | {'AI Mean (s)':>11} | {'Across-Seed Std':>15} | {'Min Seed (s)':>12} | {'Max Seed (s)':>12}",
            "-" * 70,
        ]
    )
    for sc in SCENARIOS:
        seed_means = [
            float(np.mean([float(x["avg_delay"]) for x in by_sc_ctrl[(sc, name)]]))
            for name in ai_names
        ]
        lines.append(
            f"{sc:<10} | {np.mean(seed_means):10.2f}s | {np.std(seed_means, ddof=1):14.2f}s | "
            f"{np.min(seed_means):11.2f}s | {np.max(seed_means):11.2f}s"
        )

    lines.extend(
        [
            "",
            "--- (c) Paired Per-Seed Delay Difference (AI Seed - Baseline, Mean & 95% CI across eval seeds) ---",
            f"{'Scenario':<10} | {'AI Seed':<8} | {'Baseline':<16} | {'Mean Diff':>10} | {'95% CI':>21} | Sig?",
            "-" * 88,
        ]
    )
    win_summary_lines: list[str] = [
        "",
        "--- (c2) Significant AI Win Counts vs. Each Baseline (out of 3 training seeds; CI < 0) ---",
    ]
    for sc in SCENARIOS:
        for base_pol, base_disp in BASELINE_ORDER:
            base_by_seed = {
                int(x["eval_seed"]): float(x["avg_delay"]) for x in by_sc_ctrl[(sc, base_pol)]
            }
            wins = 0
            for ai_name in ai_names:
                ai_by_seed = {
                    int(x["eval_seed"]): float(x["avg_delay"]) for x in by_sc_ctrl[(sc, ai_name)]
                }
                common = sorted(set(ai_by_seed) & set(base_by_seed))
                diffs = np.array([ai_by_seed[s] - base_by_seed[s] for s in common], dtype=np.float64)
                mean_d = float(np.mean(diffs))
                se_d = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
                hw = _t_crit_95(len(diffs)) * se_d
                lo, hi = mean_d - hw, mean_d + hw
                if hi < 0.0:
                    sig = "BETTER (CI < 0)"
                    wins += 1
                elif lo > 0.0:
                    sig = "WORSE (CI > 0)"
                else:
                    sig = "tie (spans 0)"
                lines.append(
                    f"{sc:<10} | {ai_name:<8} | {base_disp:<16} | {mean_d:+9.2f}s | [{lo:+8.2f}, {hi:+8.2f}] | {sig}"
                )
            win_summary_lines.append(
                f"  {sc:<10} | vs {base_disp:<16}: {wins}/3 training seeds significantly BETTER (CI < 0)"
            )
        lines.append("-" * 88)
    lines.extend(win_summary_lines)

    lines.extend(
        [
            "",
            "--- (d) Queue, Wait, Throughput & Backlog Metrics (Mean across eval seeds) ---",
            f"{'Scenario':<10} | {'Controller':<18} | {'AvgQueue':>8} | {'MaxQueue':>8} | {'Served':>8} | {'Backlog':>8} | {'MaxWait(s)':>10}",
            "-" * 84,
        ]
    )
    for sc in SCENARIOS:
        # AI across-seed mean row plus individual seed rows and all baselines.
        ai_rows_all = [r for name in ai_names for r in by_sc_ctrl[(sc, name)]]
        rows_groups: list[tuple[str, list[dict[str, Any]]]] = [
            ("AI_3SEED_MEAN", ai_rows_all),
            *[(name, by_sc_ctrl[(sc, name)]) for name in ai_names],
            *[(disp, by_sc_ctrl[(sc, pol)]) for pol, disp in BASELINE_ORDER],
        ]
        for label, rs in rows_groups:
            lines.append(
                f"{sc:<10} | {label:<18} | "
                f"{np.mean([float(x['avg_queue']) for x in rs]):8.2f} | "
                f"{np.mean([float(x['max_queue']) for x in rs]):8.2f} | "
                f"{np.mean([float(x['vehicles_served']) for x in rs]):8.1f} | "
                f"{np.mean([float(x['end_backlog']) for x in rs]):8.2f} | "
                f"{np.mean([float(x['max_wait']) for x in rs]):10.1f}"
            )
        lines.append("-" * 84)
    return "\n".join(lines)


# Plots 2x2 per-scenario bars comparing the 3-seed AI mean + individual seed markers against all 5 frozen baselines.
# Saves the chart sorted from lowest to highest mean delay per scenario into docs/final_<dev|final>[_stage2].png.
def save_final_chart(
    split_name: str,
    model_set: str,
    eval_seeds: tuple[int, ...],
    ai_names: list[str],
    frozen: dict[tuple[str, str], tuple[float, float]],
    rows: list[dict[str, Any]],
    plot_path: Path,
) -> None:
    by_sc_ctrl: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by_sc_ctrl.setdefault((str(r["scenario"]), str(r["controller"])), []).append(r)

    seed_styles = [
        ("s0", "o", "#fef08a", -0.17),
        ("s100", "s", "#fb923c", 0.0),
        ("s200", "^", "#f472b6", +0.17),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    for ax_idx, (ax, sc) in enumerate(zip(axes.flat, SCENARIOS)):
        entries: list[tuple[str, float, float, str, bool]] = []
        seed_means = [
            float(np.mean([float(x["avg_delay"]) for x in by_sc_ctrl[(sc, name)]]))
            for name in ai_names
        ]
        entries.append(
            (
                "PPO v2 (3-seed mean)",
                float(np.mean(seed_means)),
                float(np.std(seed_means, ddof=1)),
                "#16a34a",
                True,
            )
        )
        for pol, disp in BASELINE_ORDER:
            pa, pb = frozen[(sc, pol)]
            ann = f"k={pa:.0f}" if pol in ("heuristic", "queue_heuristic_5s") else f"{pa:.0f}/{pb:.0f}s"
            delays = [float(x["avg_delay"]) for x in by_sc_ctrl[(sc, pol)]]
            color = "#0284c7" if pol == "queue_heuristic_5s" else ("#2563eb" if pol == "heuristic" else "#64748b")
            entries.append((f"{disp} ({ann})", float(np.mean(delays)), float(np.std(delays)), color, False))

        entries.sort(key=lambda e: e[1])
        y_pos = np.arange(len(entries))
        bars = ax.barh(
            y_pos,
            [e[1] for e in entries],
            xerr=[e[2] for e in entries],
            capsize=4,
            color=[e[3] for e in entries],
            edgecolor="#0f172a",
            linewidth=0.8,
            error_kw={"ecolor": "#0f172a", "elinewidth": 1.1},
        )
        ai_y = next(i for i, e in enumerate(entries) if e[4])
        for (s_lbl, marker, mcolor, dy), s_val in zip(seed_styles, seed_means):
            ax.scatter(
                [s_val],
                [ai_y + dy],
                marker=marker,
                s=46,
                color=mcolor,
                edgecolors="#0f172a",
                linewidths=0.9,
                zorder=6,
                label=s_lbl if ax_idx == 0 else None,
            )
        max_r = max(max(e[1] + e[2] for e in entries), max(seed_means))
        for bar, (_lbl, m, sd, _col, is_ai) in zip(bars, entries):
            x_text = max(m + sd, max(seed_means)) if is_ai else (m + sd)
            ax.text(
                x_text + max_r * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{m:.1f} ± {sd:.1f} s",
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="bold" if is_ai else "normal",
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels([e[0] for e in entries], fontsize=8.8)
        ax.invert_yaxis()
        ax.set_xlim(0.0, max_r * 1.35)
        ax.set_title(f"{sc.capitalize()} ({len(eval_seeds)} {split_name} seeds)", fontsize=10.8, fontweight="bold")
        ax.set_xlabel("Average Delay (s; AI err=3-seed std + seed dots, baseline=eval std)")
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        if ax_idx == 0:
            ax.legend(loc="lower right", title="AI seeds", fontsize=8.0, title_fontsize=8.0, framealpha=0.9)

    fig.suptitle(
        f"PPO v2 [{model_set}] (3 Seeds: s0/s100/s200) vs. Frozen Baselines ({split_name.upper()} Seeds)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# CLI entrypoint running deterministic multi-seed AI + frozen-baseline evaluations with lock protection for final seeds.
# Refuses --seeds final unless --confirm-final is passed and results/final_eval.lock does not exist.
def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    parser = argparse.ArgumentParser(description="Generate final multi-seed report on dev or reserved final seeds.")
    parser.add_argument("--seeds", type=str, required=True, choices=["dev", "final"])
    parser.add_argument(
        "--model-set",
        type=str,
        default="stage1",
        choices=["stage1", "stage2"],
        help="Which selected 3-seed checkpoint set to evaluate ('stage1' or 'stage2').",
    )
    parser.add_argument(
        "--confirm-final",
        action="store_true",
        help="Required confirmation flag to unlock evaluation on reserved seeds 300,000..300,039.",
    )
    parser.add_argument(
        "--baselines-csv",
        type=Path,
        default=repo_root / "results" / "sumo_baselines.csv",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=min(os.cpu_count() or 4, 8),
    )
    args = parser.parse_args()

    lock_path = repo_root / "results" / "final_eval.lock"
    if args.seeds == "final":
        if not args.confirm_final:
            raise SystemExit(
                "Refusing to run --seeds final without --confirm-final (reserved seeds 300,000..300,039)."
            )
        if lock_path.exists():
            raise SystemExit(
                f"Refusing to run --seeds final: lock file already exists at {lock_path}. "
                "Delete it by hand to re-run."
            )
        eval_seeds = tuple(int(s) for s in FINAL_TEST_SEEDS)
    else:
        eval_seeds = tuple(int(s) for s in TEST_SEEDS)

    total_t0 = time.monotonic()
    frozen = load_frozen_baseline_params(args.baselines_csv)
    ai_specs = [(name, repo_root / rel) for name, rel in MODEL_SETS[args.model_set]]
    ai_names = [name for name, _p in ai_specs]

    ai_rows: list[dict[str, Any]] = []
    tasks = [(sc, seed) for sc in SCENARIOS for seed in eval_seeds]
    evaluators: dict[int, ParallelPolicyEvaluator] = {}
    try:
        for name, model_path in ai_specs:
            if not model_path.exists():
                raise FileNotFoundError(f"Missing selected model: {model_path}")
            model, _algo = load_sb3_model(model_path, algo_hint="ppo")
            obs_ver = infer_obs_version(model)
            if obs_ver not in evaluators:
                evaluators[obs_ver] = ParallelPolicyEvaluator(
                    n_workers=args.n_workers,
                    episode_length_seconds=3600.0,
                    reward_scale=DEFAULT_REWARD_SCALE,
                    wait_penalty_weight=0.1,
                    obs_version=obs_ver,
                    use_libsumo=True,
                )
            t_m = time.monotonic()
            rows = evaluators[obs_ver].evaluate(model, name, tasks, deterministic=True)
            for r in rows:
                ai_rows.append(
                    {
                        "group": "ai",
                        "controller": name,
                        "scenario": str(r["scenario"]),
                        "param_a": float(obs_ver),
                        "param_b": float(getattr(model, "num_timesteps", 0)),
                        "eval_seed": int(r["seed"]),
                        "avg_delay": float(r["avg_delay"]),
                        "avg_queue": float(r["avg_queue"]),
                        "max_queue": int(r["max_queue"]),
                        "vehicles_served": int(r["vehicles_served"]),
                        "end_backlog": int(r["end_backlog"]),
                        "max_wait": float(r["max_wait"]),
                        "switch_frac": float(r["switch_frac"]),
                        "phase_changes": int(r["phase_changes"]),
                        "longest_green_s": float(r["longest_green_s"]),
                    }
                )
            record_stage_timing(
                "final_report.py",
                f"eval_{args.seeds}_{name}",
                time.monotonic() - t_m,
                notes=f"{len(tasks)}_episodes",
            )
    finally:
        for ev in evaluators.values():
            ev.close()

    t_b = time.monotonic()
    baseline_rows = evaluate_frozen_baselines(frozen, eval_seeds)
    record_stage_timing(
        "final_report.py",
        f"eval_{args.seeds}_baselines",
        time.monotonic() - t_b,
        notes=f"{len(baseline_rows)}_rows",
    )

    all_rows = ai_rows + baseline_rows
    suffix = "_stage2" if args.model_set == "stage2" else ""
    out_csv = repo_root / "results" / f"final_report_{args.seeds}{suffix}.csv"
    out_txt = repo_root / "results" / f"final_report_{args.seeds}{suffix}.txt"
    out_png = repo_root / "docs" / f"final_{args.seeds}{suffix}.png"

    write_final_csv(all_rows, out_csv)
    report_text = build_report_text(args.seeds, eval_seeds, ai_names, frozen, all_rows)
    out_txt.write_text(report_text + "\n", encoding="utf-8")
    save_final_chart(args.seeds, args.model_set, eval_seeds, ai_names, frozen, all_rows, out_png)

    print(report_text)
    print(f"\nSaved {out_csv}, {out_txt}, and {out_png}")

    if args.seeds == "final":
        lock_payload = {
            "locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seeds": [eval_seeds[0], eval_seeds[-1], len(eval_seeds)],
            "models": [str(p) for _n, p in ai_specs],
            "outputs": [str(out_csv), str(out_txt), str(out_png)],
        }
        lock_path.write_text(json.dumps(lock_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Created final evaluation lock: {lock_path}")

    record_stage_timing("final_report.py", f"total_{args.seeds}", time.monotonic() - total_t0)


if __name__ == "__main__":
    main()
