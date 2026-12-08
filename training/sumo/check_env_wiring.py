# Sanity check evaluating Obs Heuristic, Fixed-Through-Actions, Constant Keep, and Random across named scenarios on seeds 100000+.
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines_sumo import SCENARIOS, TEST_SEEDS, record_stage_timing
from junction_env import KaladyJunctionEnv

# Per-worker cached SUMO env for fast parallel execution of all 4 x 4 x 20 sanity episodes.
_WORKER_ENV: KaladyJunctionEnv | None = None
_WORKER_SCENARIO: str | None = None


# Selects keep (0) or switch (1) solely from the normalized 19-dim observation vector.
# Uses per-arm queues [0:4], near-stop vehicles [4:8], backlog [12:16], and one-hot phase [16:18].
def obs_heuristic_action(obs: np.ndarray, arm_phases: list[int], threshold: float = 0.08) -> int:
    active_phase = 0 if obs[16] >= 0.5 else 1
    current_pressure = 0.0
    other_pressure = 0.0
    for arm_idx, phase_id in enumerate(arm_phases):
        pressure = float(obs[arm_idx] + 0.5 * obs[4 + arm_idx] + obs[12 + arm_idx])
        if phase_id == active_phase:
            current_pressure += pressure
        else:
            other_pressure += pressure
    return 1 if (other_pressure - current_pressure) >= threshold else 0


# Reads tuned fixed (g_a, g_b) pairs from results/sumo_baselines.csv (falling back to (20, 20) for balanced).
# Lets fixed-through-actions match each named scenario's tuned fixed baseline via discrete 5 s steps.
def load_tuned_fixed_targets(baselines_csv: Path) -> dict[str, tuple[float, float]]:
    targets: dict[str, tuple[float, float]] = {
        "balanced": (20.0, 20.0),
        "asymmetric": (60.0, 20.0),
        "shifting": (130.0, 110.0),
        "overload": (200.0, 80.0),
    }
    if not baselines_csv.exists():
        return targets
    with baselines_csv.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["policy"] == "fixed":
                targets[row["scenario"]] = (float(row["param_a"]), float(row["param_b"]))
    return targets


# Runs one 3,600 s episode under the specified policy through KaladyJunctionEnv.step(action) in true delay units.
# Verifies that the Gymnasium keep/switch interface matches tick-level fixed-time control.
def _run_wiring_task(
    task: tuple[str, str, float, float, int]
) -> tuple[str, str, int, float, float, float, float, int, int]:
    global _WORKER_ENV, _WORKER_SCENARIO
    scenario, policy_name, target_ga, target_gb, seed = task

    if _WORKER_ENV is None or _WORKER_SCENARIO != scenario:
        if _WORKER_ENV is not None:
            _WORKER_ENV.close()
        _WORKER_ENV = KaladyJunctionEnv(
            scenario=scenario, reward_scale=1.0, use_libsumo=True
        )
        _WORKER_SCENARIO = scenario

    obs, _ = _WORKER_ENV.reset(seed=seed, options={"scenario": scenario})
    rng = np.random.default_rng(777 + seed)
    done = False
    raw_return = 0.0
    total_delay_veh_s = 0.0
    step_count = 0
    switch_actions = 0
    metrics_summary = None

    # State for fixed_actions (switch every N/5 agent steps based solely on observed phase flips).
    steps_req = (
        max(1, int(round(target_ga / 5.0))),
        max(1, int(round(target_gb / 5.0))),
    )
    prev_phase = 0 if obs[16] >= 0.5 else 1
    green_steps = 0

    while not done:
        cur_phase = 0 if obs[16] >= 0.5 else 1
        if cur_phase != prev_phase:
            prev_phase = cur_phase
            green_steps = 0

        if policy_name == "obs_heuristic":
            action = obs_heuristic_action(obs, _WORKER_ENV.arm_phases)
        elif policy_name == "fixed_actions":
            if green_steps >= steps_req[cur_phase]:
                action = 1
            else:
                action = 0
                green_steps += 1
        elif policy_name == "constant_keep":
            action = 0
        elif policy_name == "random":
            action = int(rng.integers(0, 2))
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        step_count += 1
        if action == 1:
            switch_actions += 1
        obs, reward, terminated, truncated, info = _WORKER_ENV.step(action)
        raw_return += float(reward)
        total_delay_veh_s += float(info["delay_veh_s"])
        done = terminated or truncated
        if truncated:
            metrics_summary = info["metrics"]

    assert metrics_summary is not None
    return (
        scenario,
        policy_name,
        seed,
        float(metrics_summary.avg_delay),
        raw_return,
        float(switch_actions) / max(1, step_count),
        float(_WORKER_ENV.longest_green_s),
        int(_WORKER_ENV.phase_changes),
        int(metrics_summary.end_backlog),
    )


# Evaluates all 4 policies across the 4 named scenarios on test seeds 100,000..100,019.
# Checks fixed-through-actions vs tuned 20/20 balanced baseline (~20.8 s) and warns if gap > 15%.
def main() -> None:
    total_t0 = time.monotonic()
    repo_root = Path(__file__).resolve().parent.parent.parent
    baselines_csv = repo_root / "results" / "sumo_baselines.csv"
    fixed_targets = load_tuned_fixed_targets(baselines_csv)

    policies = ("obs_heuristic", "fixed_actions", "constant_keep", "random")
    tasks = [
        (sc, pol, fixed_targets[sc][0], fixed_targets[sc][1], seed)
        for sc in SCENARIOS
        for pol in policies
        for seed in TEST_SEEDS
    ]

    workers = min(os.cpu_count() or 4, 8)
    print(
        f"Running {len(tasks)} env-wiring episodes (4 policies x 4 named scenarios x {len(TEST_SEEDS)} test seeds 100000+) "
        f"across {workers} workers..."
    )
    eval_t0 = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for idx, row in enumerate(pool.map(_run_wiring_task, tasks, chunksize=4), start=1):
            rows.append(row)
            if idx % 80 == 0 or idx == len(tasks):
                print(f"  Progress: {idx}/{len(tasks)}")
    record_stage_timing(
        "check_env_wiring.py",
        "parallel_wiring_eval",
        time.monotonic() - eval_t0,
        notes=f"{len(tasks)}_episodes_{workers}_workers",
    )

    print("\n=== Named-Scenario Wiring Check (Seeds 100,000..100,019, reward_scale=1.0 true delay units) ===")
    hdr = (
        f"{'Scenario':<10} | {'Policy':<15} | {'Avg Delay (s)':>17} | "
        f"{'Raw Return':>12} | {'Switch%':>7} | {'Chg/ep':>6} | {'MaxG(s)':>7} | {'Backlog':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for sc in SCENARIOS:
        for pol in policies:
            sub = [r for r in rows if r[0] == sc and r[1] == pol]
            delays = [r[3] for r in sub]
            rets = [r[4] for r in sub]
            sw = 100.0 * float(np.mean([r[5] for r in sub]))
            max_g = float(np.mean([r[6] for r in sub]))
            chg = float(np.mean([r[7] for r in sub]))
            bkl = float(np.mean([r[8] for r in sub]))
            print(
                f"{sc:<10} | {pol:<15} | {np.mean(delays):7.2f} ± {np.std(delays):6.2f} | "
                f"{np.mean(rets):12.1f} | {sw:6.1f}% | {chg:6.1f} | {max_g:7.1f} | {bkl:7.2f}"
            )
        print("-" * len(hdr))

    # Compare balanced fixed-through-actions (N=20, 4 agent steps/green) vs tuned 20/20 reference.
    bal_fixed_action_delays = [r[3] for r in rows if r[0] == "balanced" and r[1] == "fixed_actions"]
    bal_fa_mean = float(np.mean(bal_fixed_action_delays))

    ref_delay = 20.84
    if baselines_csv.exists():
        with baselines_csv.open(newline="", encoding="utf-8") as fh:
            ref_rows = [
                float(r["avg_delay"])
                for r in csv.DictReader(fh)
                if r["scenario"] == "balanced" and r["policy"] == "fixed"
            ]
        if ref_rows:
            ref_delay = float(np.mean(ref_rows))

    gap_pct = ((bal_fa_mean - ref_delay) / ref_delay) * 100.0
    print(
        f"\nBalanced Fixed-Through-Actions (N=20, N/5=4 steps): {bal_fa_mean:.2f} s vs. "
        f"Tuned 20/20 Baseline: {ref_delay:.2f} s (gap = {gap_pct:+.2f}%)"
    )
    if abs(gap_pct) > 15.0:
        print(f"[WARNING] Fixed-through-actions balanced delay differs by {gap_pct:+.2f}% (> 15%)!")
    else:
        print("[OK] Fixed-through-actions matches tuned 20/20 baseline within +/-15%.")
    record_stage_timing("check_env_wiring.py", "total", time.monotonic() - total_t0)


if __name__ == "__main__":
    main()
