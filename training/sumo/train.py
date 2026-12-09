# Trains PPO or DQN agents on randomized SUMO demand using SubprocVecEnv, CPU threading control, staggered validation, TensorBoard logging, RAM guard, and 100k resumable checkpoints.
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines_sumo import (
    SCENARIOS,
    compute_and_save_validation_reference_delays,
    record_stage_timing,
)
from evaluate import ParallelPolicyEvaluator
from junction_env import DEFAULT_REWARD_SCALE, make_train_env_fn

CORE_VAL_SCENARIOS = ("balanced", "asymmetric", "shifting")
MAX_TRAIN_SEED_EXCLUSIVE = 100_000
VAL_SEED_START = 200_000


# Loads deterministic fixed-time reference delays for val/score_all from results/validation_reference_delays.json.
# Computes and caches them on seeds 200,000..200,004 if the JSON file does not exist yet.
def load_validation_reference_delays() -> dict[str, float]:
    repo_root = Path(__file__).resolve().parent.parent.parent
    ref_path = repo_root / "results" / "validation_reference_delays.json"
    if not ref_path.exists():
        payload = compute_and_save_validation_reference_delays(out_json=ref_path)
    else:
        payload = json.loads(ref_path.read_text(encoding="utf-8"))
    return {sc: float(payload["reference_delays"][sc]) for sc in SCENARIOS}


# Returns a plain closure computing linear learning-rate decay from `initial_value` to 0.
# Using a plain function closure ensures clean cloudpickle serialization across load/evaluate boundaries.
def linear_schedule(initial_value: float) -> Any:
    start_lr = float(initial_value)

    def _schedule(progress_remaining: float) -> float:
        return start_lr * float(progress_remaining)

    return _schedule


# Reads VmRSS (resident memory) for the current process and all Linux descendant workers from /proc.
# Gives true end-to-end training RAM including spawned libsumo subprocesses without external deps.
def measure_tree_rss_mb() -> tuple[float, float]:
    root_pid = os.getpid()
    ppid_map: dict[int, int] = {}
    rss_kb_map: dict[int, float] = {}

    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            text = (entry / "status").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        ppid = 0
        rss_kb = 0.0
        for line in text.splitlines():
            if line.startswith("PPid:"):
                ppid = int(line.split()[1])
            elif line.startswith("VmRSS:"):
                rss_kb = float(line.split()[1])
        ppid_map[pid] = ppid
        rss_kb_map[pid] = rss_kb

    tree_pids = {root_pid}
    changed = True
    while changed:
        changed = False
        for pid, ppid in ppid_map.items():
            if ppid in tree_pids and pid not in tree_pids:
                tree_pids.add(pid)
                changed = True

    main_mb = rss_kb_map.get(root_pid, 0.0) / 1024.0
    total_mb = sum(rss_kb_map.get(pid, 0.0) for pid in tree_pids) / 1024.0
    return main_mb, total_mb


# Reads MemAvailable in megabytes from /proc/meminfo for proactive OOM protection.
# Falls back to +inf on non-Linux hosts so the guard becomes a safe no-op.
def measure_system_available_mb() -> float:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return float("inf")
    for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return float(parts[1]) / 1024.0
    return float("inf")


class SumoValidationCallback(BaseCallback):
    """Logs 60 s SPS, runs staggered validation (50k core det, 250k overload + stoch), guards RAM, and saves checkpoints."""

    # Configures validation cadences, worker count, memory guard threshold, and best-core-delay tracking.
    # Evaluates balanced/asymmetric/shifting det every val_freq steps, and overload + stochastic every full_val_freq steps.
    def __init__(
        self,
        output_dir: Path,
        algo: str,
        val_freq: int = 50_000,
        full_val_freq: int = 250_000,
        checkpoint_freq: int = 100_000,
        val_seeds_count: int = 5,
        val_workers: int = 3,
        min_avail_mb: float = 800.0,
        episode_seconds: float = 3600.0,
        reward_scale: float = DEFAULT_REWARD_SCALE,
        wait_penalty_weight: float = 0.1,
        use_libsumo: bool = True,
        obs_version: int = 1,
        reference_delays: dict[str, float] | None = None,
        initial_best_core_delay: float = float("inf"),
        initial_best_score_all: float = float("inf"),
    ) -> None:
        super().__init__(verbose=1)
        self.output_dir = output_dir
        self.ckpt_dir = output_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.algo = algo
        self.val_freq = int(val_freq)
        self.full_val_freq = int(full_val_freq)
        self.checkpoint_freq = int(checkpoint_freq)
        self.val_seeds = tuple(VAL_SEED_START + i for i in range(val_seeds_count))
        self.core_val_tasks = [(sc, seed) for sc in CORE_VAL_SCENARIOS for seed in self.val_seeds]
        self.overload_val_tasks = [("overload", seed) for seed in self.val_seeds]
        self.all_val_tasks = self.core_val_tasks + self.overload_val_tasks
        self.val_workers = val_workers
        self.min_avail_mb = float(min_avail_mb)
        self.episode_seconds = episode_seconds
        self.reward_scale = reward_scale
        self.wait_penalty_weight = wait_penalty_weight
        self.use_libsumo = use_libsumo
        self.obs_version = int(obs_version)
        self.reference_delays = reference_delays or load_validation_reference_delays()
        self.best_core_delay = float(initial_best_core_delay)
        self.best_score_all = float(initial_best_score_all)
        self.low_mem_triggered = False

        self._evaluator: ParallelPolicyEvaluator | None = None
        self._start_wall: float = 0.0
        self._start_steps: int = 0
        self._printed_60s_sps: bool = False
        self._next_val_step: int = 0
        self._next_full_val_step: int = 0
        self._next_ckpt_step: int = 0

    # Initializes throughput timers, step thresholds, and persistent validation worker pool at learn start.
    # Aligns next core/full validation and checkpoint targets above already-completed timesteps when resuming.
    def _on_training_start(self) -> None:
        self._start_wall = time.monotonic()
        self._start_steps = int(self.num_timesteps)
        self._printed_60s_sps = False
        self._next_val_step = (
            (self._start_steps // self.val_freq) + 1
        ) * self.val_freq
        self._next_full_val_step = (
            (self._start_steps // self.full_val_freq) + 1
        ) * self.full_val_freq
        self._next_ckpt_step = (
            (self._start_steps // self.checkpoint_freq) + 1
        ) * self.checkpoint_freq

        self._evaluator = ParallelPolicyEvaluator(
            n_workers=self.val_workers,
            episode_length_seconds=self.episode_seconds,
            reward_scale=self.reward_scale,
            wait_penalty_weight=self.wait_penalty_weight,
            use_libsumo=self.use_libsumo,
            obs_version=self.obs_version,
        )
        train_obs_shape = tuple(int(d) for d in self.training_env.observation_space.shape)
        val_obs_shape = self._evaluator.get_obs_shape()
        expected_shape = (19,) if self.obs_version == 1 else (21,)
        print(
            f"[ObsSpace] train_obs_shape={train_obs_shape} | val_obs_shape={val_obs_shape} "
            f"(obs_version={self.obs_version})"
        )
        if train_obs_shape != expected_shape or val_obs_shape != expected_shape:
            raise RuntimeError(
                f"Observation shape mismatch: train={train_obs_shape}, val={val_obs_shape}, "
                f"expected={expected_shape}"
            )

    # Persists a full resumable checkpoint (model weights, optional DQN replay buffer, and state JSON).
    # Keeps latest_checkpoint.zip updated alongside numbered 100k checkpoints.
    def _save_resumable_checkpoint(self, tag: str) -> None:
        model_path = self.ckpt_dir / f"{tag}.zip"
        latest_path = self.output_dir / "latest_checkpoint.zip"
        self.model.save(str(model_path))
        self.model.save(str(latest_path))

        replay_path = None
        if isinstance(self.model, DQN):
            rb_path = self.ckpt_dir / f"{tag}_replay.pkl"
            latest_rb_path = self.output_dir / "latest_replay.pkl"
            self.model.save_replay_buffer(str(rb_path))
            self.model.save_replay_buffer(str(latest_rb_path))
            replay_path = str(latest_rb_path)

        state = {
            "algo": self.algo,
            "obs_version": int(self.obs_version),
            "num_timesteps": int(self.num_timesteps),
            "best_core_delay": float(self.best_core_delay),
            "best_score_all": float(self.best_score_all),
            "replay_buffer_path": replay_path,
        }
        (self.output_dir / "train_state.json").write_text(
            json.dumps(state, indent=2), encoding="utf-8"
        )

    # Aggregates per-episode evaluation metrics for one scenario and writes them to TensorBoard.
    # Shared helper across deterministic and stochastic validation modes.
    def _record_scenario_stats(
        self, prefix: str, sc: str, sc_rows: list[dict[str, Any]]
    ) -> dict[str, float]:
        st = {
            "avg_delay": float(np.mean([float(r["avg_delay"]) for r in sc_rows])),
            "end_backlog": float(np.mean([float(r["end_backlog"]) for r in sc_rows])),
            "max_wait": float(np.mean([float(r["max_wait"]) for r in sc_rows])),
            "vehicles_served": float(np.mean([float(r["vehicles_served"]) for r in sc_rows])),
            "switch_frac": float(np.mean([float(r["switch_frac"]) for r in sc_rows])),
            "phase_changes": float(np.mean([float(r["phase_changes"]) for r in sc_rows])),
            "longest_green_s": float(np.mean([float(r["longest_green_s"]) for r in sc_rows])),
        }
        for mk, mv in st.items():
            self.logger.record(f"{prefix}/{sc}/{mk}", mv)
        return st

    # Evaluates 5 validation seeds deterministically across all 4 scenarios at every validation, plus stochastic every full_val_freq steps.
    # Logs val/score_all and val/mean_delay_core to TensorBoard; saves best_model.zip by val/score_all and best_core_model.zip by core delay.
    def _run_validation(self) -> bool:
        assert self._evaluator is not None
        val_t0 = time.monotonic()
        run_full = self.num_timesteps >= self._next_full_val_step
        rows_det = self._evaluator.evaluate(
            self.model, f"{self.algo}_det", self.all_val_tasks, deterministic=True
        )
        rows_stoch: list[dict[str, Any]] = []
        if run_full:
            rows_stoch = self._evaluator.evaluate(
                self.model, f"{self.algo}_stoch", self.all_val_tasks, deterministic=False
            )
            while self._next_full_val_step <= self.num_timesteps:
                self._next_full_val_step += self.full_val_freq

        val_elapsed = time.monotonic() - val_t0
        elapsed_total = max(1e-6, time.monotonic() - self._start_wall)
        sps = float(self.num_timesteps - self._start_steps) / elapsed_total
        main_rss_mb, total_rss_mb = measure_tree_rss_mb()
        avail_mb = measure_system_available_mb()
        mode_tag = "FULL all4 det+stoch" if run_full else "ALL4 det"
        ep_count = len(rows_det) + len(rows_stoch)

        sc_delays_det: dict[str, float] = {}
        sc_delays_stoch: dict[str, float] = {}
        print(
            f"\n[Validation @ {self.num_timesteps:,} steps | {mode_tag}] "
            f"(eval took {val_elapsed:.1f} s | SPS={sps:.1f} | "
            f"RAM main={main_rss_mb:.1f} MB total={total_rss_mb:.1f} MB | SysAvail={avail_mb:.1f} MB)"
        )
        record_stage_timing(
            "train.py",
            f"val_{self.algo}_{self.num_timesteps}",
            val_elapsed,
            notes=f"{ep_count}_episodes_{'full' if run_full else 'all4_det'}",
        )
        for sc in SCENARIOS:
            det_rows = [r for r in rows_det if r["scenario"] == sc]
            if not det_rows:
                continue
            d = self._record_scenario_stats("val", sc, det_rows)
            sc_delays_det[sc] = d["avg_delay"]
            line = (
                f"  {sc:<10}: det delay={d['avg_delay']:6.2f}s (sw={100*d['switch_frac']:4.1f}%, "
                f"chg={d['phase_changes']:5.1f}, maxG={d['longest_green_s']:5.1f}s, "
                f"bkl={d['end_backlog']:5.1f}, wait={d['max_wait']:6.1f}s, srv={d['vehicles_served']:6.1f})"
            )
            stoch_rows = [r for r in rows_stoch if r["scenario"] == sc]
            if stoch_rows:
                s = self._record_scenario_stats("val_stoch", sc, stoch_rows)
                sc_delays_stoch[sc] = s["avg_delay"]
                line += (
                    f" | stoch delay={s['avg_delay']:6.2f}s (sw={100*s['switch_frac']:4.1f}%, "
                    f"chg={s['phase_changes']:5.1f}, maxG={s['longest_green_s']:5.1f}s)"
                )
            print(line)

        core_delay = float(np.mean([sc_delays_det[sc] for sc in CORE_VAL_SCENARIOS]))
        score_all = float(
            np.mean([sc_delays_det[sc] / float(self.reference_delays[sc]) for sc in SCENARIOS])
        )
        self.logger.record("val/mean_delay_core", core_delay)
        self.logger.record("val/score_all", score_all)
        if sc_delays_stoch:
            core_delay_stoch = float(np.mean([sc_delays_stoch[sc] for sc in CORE_VAL_SCENARIOS]))
            self.logger.record("val_stoch/mean_delay_core", core_delay_stoch)
        self.logger.record("perf/steps_per_sec", sps)
        self.logger.record("perf/rss_main_mb", main_rss_mb)
        self.logger.record("perf/rss_total_mb", total_rss_mb)
        self.logger.record("perf/sys_avail_mb", avail_mb)
        self.logger.dump(self.num_timesteps)

        if score_all < self.best_score_all:
            self.best_score_all = score_all
            best_path = self.output_dir / "best_model.zip"
            self.model.save(str(best_path))
            (self.output_dir / "best_state.json").write_text(
                json.dumps(
                    {
                        "criterion": "val/score_all",
                        "algo": self.algo,
                        "obs_version": int(self.obs_version),
                        "num_timesteps": int(self.num_timesteps),
                        "best_score_all": float(score_all),
                        "best_core_delay": float(core_delay),
                        "reference_delays": self.reference_delays,
                        "scenario_delays_det": sc_delays_det,
                        "scenario_delays_stoch": sc_delays_stoch,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"  -> New best val/score_all={score_all:.4f} (core={core_delay:.2f} s) -> saved {best_path}")

        if core_delay < self.best_core_delay:
            self.best_core_delay = core_delay
            best_core_path = self.output_dir / "best_core_model.zip"
            self.model.save(str(best_core_path))
            (self.output_dir / "best_core_state.json").write_text(
                json.dumps(
                    {
                        "criterion": "val/mean_delay_core",
                        "algo": self.algo,
                        "obs_version": int(self.obs_version),
                        "num_timesteps": int(self.num_timesteps),
                        "best_core_delay": float(core_delay),
                        "score_all": float(score_all),
                        "scenario_delays_det": sc_delays_det,
                        "scenario_delays_stoch": sc_delays_stoch,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"  -> New best core delay (det) {core_delay:.2f} s -> saved {best_core_path}")

        if avail_mb < self.min_avail_mb:
            print(
                f"  -> [MEMORY GUARD] SysAvail={avail_mb:.1f} MB < {self.min_avail_mb:.1f} MB! "
                "Saving resumable checkpoint and exiting cleanly."
            )
            self._save_resumable_checkpoint(f"low_mem_{self.num_timesteps}_steps")
            self.low_mem_triggered = True
            return False
        return True

    # Monitors 60 s SPS milestone and triggers periodic validation, 100k checkpointing, and memory guard exits.
    # Runs inside SB3's callback hook after every parallel vec_env step.
    def _on_step(self) -> bool:
        elapsed = time.monotonic() - self._start_wall
        if not self._printed_60s_sps and elapsed >= 60.0:
            delta_steps = self.num_timesteps - self._start_steps
            sps = float(delta_steps) / elapsed
            print(
                f"\n[SPS @ 60 s] {sps:.2f} agent steps/s "
                f"({delta_steps:,} steps across parallel envs in {elapsed:.1f} s)"
            )
            self._printed_60s_sps = True

        if self.num_timesteps >= self._next_val_step:
            keep_going = self._run_validation()
            while self._next_val_step <= self.num_timesteps:
                self._next_val_step += self.val_freq
            if not keep_going:
                return False

        if self.num_timesteps >= self._next_ckpt_step:
            self._save_resumable_checkpoint(f"model_{self.num_timesteps}_steps")
            print(
                f"  -> Saved resumable checkpoint at {self.num_timesteps:,} steps -> "
                f"{self.ckpt_dir / f'model_{self.num_timesteps}_steps.zip'}"
            )
            while self._next_ckpt_step <= self.num_timesteps:
                self._next_ckpt_step += self.checkpoint_freq

        return True

    # Saves final resumable checkpoint and shuts down validation worker subprocesses cleanly on exit.
    # Prevents orphaned libsumo worker processes when training completes or exits.
    def _on_training_end(self) -> None:
        self._save_resumable_checkpoint(f"model_{self.num_timesteps}_steps")
        if self._evaluator is not None:
            self._evaluator.close()
            self._evaluator = None


# Instantiates fresh or resumed PPO/DQN model using verified ToyJunctionEnv/SUMO hyperparameters.
# Forces device="cpu" and single-thread PyTorch without VecNormalize (obs already scaled [0, 1]).
def build_or_resume_model(
    algo: str,
    vec_env: VecMonitor,
    tb_dir: Path,
    seed: int,
    resume_path: Path | None,
) -> tuple[PPO | DQN, float, float, bool]:
    initial_best_core = float("inf")
    initial_best_score_all = float("inf")
    if resume_path is not None:
        resolved = resume_path
        if resolved.is_dir():
            resolved = resolved / "latest_checkpoint.zip"
        state_file = resolved.parent / "train_state.json"
        if not state_file.exists() and resolved.parent.name == "checkpoints":
            state_file = resolved.parent.parent / "train_state.json"
        replay_file: Path | None = None
        if state_file.exists():
            state = json.loads(state_file.read_text(encoding="utf-8"))
            initial_best_core = float(state.get("best_core_delay", float("inf")))
            initial_best_score_all = float(state.get("best_score_all", float("inf")))
            if state.get("replay_buffer_path"):
                candidate = Path(state["replay_buffer_path"])
                if candidate.exists():
                    replay_file = candidate

        if algo == "ppo":
            model = PPO.load(
                str(resolved),
                env=vec_env,
                device="cpu",
                tensorboard_log=str(tb_dir),
            )
        else:
            model = DQN.load(
                str(resolved),
                env=vec_env,
                device="cpu",
                tensorboard_log=str(tb_dir),
            )
            if replay_file is None:
                sibling_rb = resolved.with_name(resolved.stem + "_replay.pkl")
                if sibling_rb.exists():
                    replay_file = sibling_rb
            if replay_file is not None and replay_file.exists():
                model.load_replay_buffer(str(replay_file))
                print(f"Loaded DQN replay buffer from {replay_file}")

        print(f"Resumed {algo.upper()} from {resolved} at {model.num_timesteps:,} steps")
        return model, initial_best_core, initial_best_score_all, False

    if algo == "ppo":
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=linear_schedule(3e-4),
            n_steps=256,
            batch_size=64,
            ent_coef=0.01,
            device="cpu",
            tensorboard_log=str(tb_dir),
            seed=seed,
            verbose=0,
        )
    else:
        model = DQN(
            "MlpPolicy",
            vec_env,
            learning_rate=1e-3,
            buffer_size=50_000,
            learning_starts=1_000,
            train_freq=4,
            target_update_interval=250,
            exploration_fraction=0.3,
            device="cpu",
            tensorboard_log=str(tb_dir),
            seed=seed,
            verbose=0,
        )
    return model, initial_best_core, initial_best_score_all, True


# CLI entrypoint setting up SubprocVecEnv (spawn), single-threaded CPU PyTorch, validation/checkpoints, and learning loop.
# Runs PPO or DQN on randomized SUMO demand with optional --resume continuation.
def main() -> None:
    torch.set_num_threads(1)

    parser = argparse.ArgumentParser(description="Train PPO or DQN traffic signal controller in SUMO.")
    parser.add_argument("--algo", type=str, required=True, choices=["ppo", "dqn"])
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--n-envs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--val-freq", type=int, default=50_000)
    parser.add_argument("--full-val-freq", type=int, default=250_000)
    parser.add_argument("--checkpoint-freq", type=int, default=100_000)
    parser.add_argument("--val-seeds-count", type=int, default=5)
    parser.add_argument("--val-workers", type=int, default=3)
    parser.add_argument("--min-avail-mb", type=float, default=800.0)
    parser.add_argument("--episode-seconds", type=float, default=3600.0)
    parser.add_argument("--reward-scale", type=float, default=DEFAULT_REWARD_SCALE)
    parser.add_argument("--wait-penalty-weight", type=float, default=0.1)
    parser.add_argument("--obs-version", type=int, default=1, choices=[1, 2])
    parser.add_argument("--use-traci", action="store_true")
    args = parser.parse_args()

    total_t0 = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pid_path = args.output_dir / "train.pid"
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    tb_dir = args.output_dir / "tb_logs"
    tb_dir.mkdir(parents=True, exist_ok=True)

    setup_t0 = time.monotonic()
    use_libsumo = not args.use_traci
    env_fns = [
        make_train_env_fn(
            rank=i,
            base_seed=args.seed,
            reward_scale=args.reward_scale,
            wait_penalty_weight=args.wait_penalty_weight,
            episode_seconds=args.episode_seconds,
            use_libsumo=use_libsumo,
            obs_version=args.obs_version,
        )
        for i in range(args.n_envs)
    ]
    # Use "spawn" so each worker process initializes an isolated libsumo C++ singleton safely.
    vec_env = VecMonitor(SubprocVecEnv(env_fns, start_method="spawn"))
    try:
        model, initial_best_core, initial_best_score_all, reset_steps = build_or_resume_model(
            algo=args.algo,
            vec_env=vec_env,
            tb_dir=tb_dir,
            seed=args.seed,
            resume_path=args.resume,
        )
        record_stage_timing(
            "train.py",
            f"env_and_model_init_{args.algo}",
            time.monotonic() - setup_t0,
            notes=f"n_envs={args.n_envs}",
        )
        remaining_steps = (
            args.total_steps
            if reset_steps
            else max(0, args.total_steps - int(model.num_timesteps))
        )
        if remaining_steps <= 0:
            print(
                f"Model already at {model.num_timesteps:,} >= target {args.total_steps:,}; nothing to train."
            )
            return

        callback = SumoValidationCallback(
            output_dir=args.output_dir,
            algo=args.algo,
            val_freq=args.val_freq,
            full_val_freq=args.full_val_freq,
            checkpoint_freq=args.checkpoint_freq,
            val_seeds_count=args.val_seeds_count,
            val_workers=args.val_workers,
            min_avail_mb=args.min_avail_mb,
            episode_seconds=args.episode_seconds,
            reward_scale=args.reward_scale,
            wait_penalty_weight=args.wait_penalty_weight,
            use_libsumo=use_libsumo,
            obs_version=args.obs_version,
            initial_best_core_delay=initial_best_core,
            initial_best_score_all=initial_best_score_all,
        )

        avail_mb = measure_system_available_mb()
        print(
            f"Starting {args.algo.upper()} training (PID={os.getpid()} -> {pid_path}): "
            f"target={args.total_steps:,} steps (remaining={remaining_steps:,}), obs_v={args.obs_version}, "
            f"n_envs={args.n_envs}, val_workers={args.val_workers}, val_freq={args.val_freq:,}, "
            f"full_val_freq={args.full_val_freq:,}, val_seeds={args.val_seeds_count}, "
            f"min_avail_mb={args.min_avail_mb:.0f} (avail={avail_mb:.1f} MB), "
            f"libsumo={use_libsumo}, seed={args.seed}, output={args.output_dir}"
        )
        learn_t0 = time.monotonic()
        model.learn(
            total_timesteps=remaining_steps,
            callback=callback,
            reset_num_timesteps=reset_steps,
            tb_log_name=f"{args.algo.upper()}_SUMO",
        )
        record_stage_timing(
            "train.py",
            f"learn_total_{args.algo}",
            time.monotonic() - learn_t0,
            notes=f"steps={model.num_timesteps - (args.total_steps - remaining_steps)}",
        )
        if callback.low_mem_triggered:
            print(
                f"Stopped cleanly at {model.num_timesteps:,} steps due to low memory guard. "
                f"Resume with --resume {args.output_dir / 'latest_checkpoint.zip'}"
            )
        else:
            final_path = args.output_dir / "final_model.zip"
            model.save(str(final_path))
            print(f"Training complete ({model.num_timesteps:,} steps). Saved final model to {final_path}")
        record_stage_timing(
            "train.py",
            f"total_{args.algo}",
            time.monotonic() - total_t0,
            notes=f"target={args.total_steps}",
        )
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
