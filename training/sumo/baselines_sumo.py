# Shared SUMO traffic-engineering helpers (flow ratios, Webster signal timing) and baseline runner/sweep executor.
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any

from junction_env import SUMO_SATURATION_FLOW_VPH, KaladyJunctionEnv

SCENARIOS = ("balanced", "asymmetric", "shifting", "overload")
GREEN_GRID_120 = tuple(range(10, 121, 10))
GREEN_GRID_200 = tuple(range(10, 201, 10))
GREEN_GRID_320 = tuple(range(10, 321, 10))
SCENARIO_GREEN_GRIDS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "balanced": (GREEN_GRID_120, GREEN_GRID_120),
    "asymmetric": (GREEN_GRID_120, GREEN_GRID_120),
    "shifting": (GREEN_GRID_200, GREEN_GRID_120),
    "overload": (GREEN_GRID_320, GREEN_GRID_120),
}
TUNING_SEEDS = tuple(200_000 + i for i in range(3))
TEST_SEEDS = tuple(100_000 + i for i in range(20))
# Reserved strictly for final report evaluation; no existing script may use these seeds.
FINAL_TEST_SEEDS = range(300_000, 300_040)
HEURISTIC_KS = (2, 4, 6, 8, 10, 12, 16, 20, 30)
HEURISTIC_5S_KS = (2, 4, 6, 8, 10, 12, 16, 20, 30, 40)

YELLOW_SECONDS = 3.0
ALL_RED_SECONDS = 2.0
MIN_GREEN_SECONDS = 7.0
# Total lost time per two-phase cycle: yellow + all-red per switch x 2 switches.
LOST_TIME_SECONDS = 2.0 * (YELLOW_SECONDS + ALL_RED_SECONDS)

# Cycle-representative phase demand rates [phase_0_vph, phase_1_vph] per scenario matching scenario.rs.
# For shifting (750/250 first half, 250/750 second half), instantaneous Y equals average Y = 1000/S with equal split.
SCENARIO_PHASE_RATES_VPH: dict[str, tuple[float, float]] = {
    "balanced": (450.0, 450.0),
    "asymmetric": (750.0, 250.0),
    "shifting": (500.0, 500.0),
    "overload": (950.0, 400.0),
}

# Per-worker cached environment so each process reuses a single SUMO/Libsumo session across tasks.
_WORKER_ENV: KaladyJunctionEnv | None = None
_WORKER_SCENARIO: str | None = None


# Computes flow ratios (y0, y1), critical sum Y, capacity utilization Xc, and Webster cycle/greens.
# Uses lost time L derived from yellow + all-red durations and enforces 7 s minimum green.
def compute_webster_timing(
    scenario: str,
    sat_flow_vph: float,
    lost_time_s: float = LOST_TIME_SECONDS,
    min_green_s: float = MIN_GREEN_SECONDS,
) -> dict[str, float | bool]:
    r0, r1 = SCENARIO_PHASE_RATES_VPH[scenario]
    y0 = r0 / sat_flow_vph
    y1 = r1 / sat_flow_vph
    y_sum = y0 + y1
    over_90 = y_sum > 0.90

    denom = max(0.01, 1.0 - y_sum)
    c0 = (1.5 * lost_time_s + 5.0) / denom
    avail_green = max(2.0 * min_green_s, c0 - lost_time_s)
    g0 = max(min_green_s, avail_green * (y0 / y_sum))
    g1 = max(min_green_s, avail_green * (y1 / y_sum))
    actual_cycle = g0 + g1 + lost_time_s
    effective_green_ratio = max(1e-6, (actual_cycle - lost_time_s) / actual_cycle)
    capacity_util = y_sum / effective_green_ratio

    return {
        "r0": r0,
        "r1": r1,
        "y0": y0,
        "y1": y1,
        "Y": y_sum,
        "over_90": over_90,
        "C0": actual_cycle,
        "g0": g0,
        "g1": g1,
        "capacity_util": capacity_util,
    }


# Prints a wall-clock stage timing line and appends it to results/timings.csv.
# Keeps timing benchmarks uniform across train.py, evaluate.py, compare_sims.py, and check_env_wiring.py.
def record_stage_timing(
    script: str,
    stage: str,
    seconds: float,
    notes: str = "",
    timings_path: Path | None = None,
) -> None:
    if timings_path is None:
        timings_path = Path(__file__).resolve().parent.parent.parent / "results" / "timings.csv"
    timings_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = f" [{notes}]" if notes else ""
    print(f"[Timing] {script} | {stage}: {seconds:.2f} s ({seconds / 60.0:.2f} min){suffix}")

    write_header = not timings_path.exists()
    with timings_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(["timestamp", "script", "stage", "seconds", "notes"])
        writer.writerow(
            [
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                script,
                stage,
                f"{seconds:.3f}",
                notes,
            ]
        )


# Returns True when the non-active phase's halting queue exceeds the active phase's by >= k_thresh cars.
# Shared rule between the 0.1 s tick heuristic and the 5 s step queue_heuristic_5s baseline.
def _heuristic_exceeds_threshold(
    queues: list[int], arm_phases: list[int], active_phase: int, k_thresh: int
) -> bool:
    current_q = sum(q for idx, q in enumerate(queues) if arm_phases[idx] == active_phase)
    other_q = sum(q for idx, q in enumerate(queues) if arm_phases[idx] != active_phase)
    return (other_q - current_q) >= k_thresh


# Evaluates one 3,600 s SUMO episode (fixed pair, tick heuristic, or 5 s queue_heuristic_5s) in a worker process.
# Uses per-worker env caching over libsumo and returns metrics, conservation, switching, and max_wait stats.
def _run_task(
    task: tuple[str, str, float, float, int]
) -> tuple[
    str, str, float, float, int, float, float, int, int, int, int, int, int, float, int, float, float
]:
    global _WORKER_ENV, _WORKER_SCENARIO
    scenario, policy_name, param_a, param_b, seed = task

    if _WORKER_ENV is None or _WORKER_SCENARIO != scenario:
        if _WORKER_ENV is not None:
            _WORKER_ENV.close()
        _WORKER_ENV = KaladyJunctionEnv(scenario=scenario, use_libsumo=True)
        _WORKER_SCENARIO = scenario

    if policy_name in ("fixed", "webster", "capped60", "foreign"):
        targets = (float(param_a), float(param_b))

        def decide_fixed(
            _queues: list[int], active_phase: int, time_in_phase: float, _sim_time: float
        ) -> int:
            if time_in_phase + 1e-6 >= targets[active_phase]:
                return 1 - active_phase
            return active_phase

        summary = _WORKER_ENV.run_tick_controller(decide_fixed, seed=seed)
        switch_frac = _WORKER_ENV.tick_switch_frac()
    elif policy_name == "heuristic":
        k_thresh = int(round(param_a))

        def decide_heuristic(
            queues: list[int], active_phase: int, _time_in_phase: float, _sim_time: float
        ) -> int:
            if _heuristic_exceeds_threshold(queues, _WORKER_ENV.arm_phases, active_phase, k_thresh):
                return 1 - active_phase
            return active_phase

        summary = _WORKER_ENV.run_tick_controller(decide_heuristic, seed=seed)
        switch_frac = _WORKER_ENV.tick_switch_frac()
    elif policy_name == "queue_heuristic_5s":
        k_thresh = int(round(param_a))
        _WORKER_ENV.reset(seed=seed)
        done = False
        step_count = 0
        switch_actions = 0
        summary = None
        while not done:
            action = 0
            if (
                _WORKER_ENV.signal_mode == "green"
                and (_WORKER_ENV.time_in_state + 1e-6) >= _WORKER_ENV.min_green_duration
                and _heuristic_exceeds_threshold(
                    _WORKER_ENV.metrics.last_halting_per_arm,
                    _WORKER_ENV.arm_phases,
                    _WORKER_ENV.active_phase,
                    k_thresh,
                )
            ):
                action = 1
            step_count += 1
            if action == 1:
                switch_actions += 1
            _obs, _rew, terminated, truncated, info = _WORKER_ENV.step(action)
            done = bool(terminated or truncated)
            if done:
                summary = info["metrics"]
        assert summary is not None
        switch_frac = float(switch_actions) / max(1, step_count)
    else:
        raise ValueError(f"Unknown policy_name: {policy_name}")

    return (
        scenario,
        policy_name,
        float(param_a),
        float(param_b),
        seed,
        summary.avg_delay,
        summary.avg_queue,
        summary.max_queue,
        summary.vehicles_served,
        summary.end_backlog,
        _WORKER_ENV.total_generated,
        _WORKER_ENV.total_inserted,
        _WORKER_ENV.metrics.total_discharged,
        switch_frac,
        _WORKER_ENV.phase_changes,
        _WORKER_ENV.longest_green_s,
        summary.max_wait,
    )


# Executes a batch of SUMO evaluation tasks across parallel CPU workers and prints progress updates.
# Reuses worker processes so SUMO XML network parsing occurs once per scenario switch per worker.
def run_sumo_batch(
    tasks: list[tuple[str, str, float, float, int]],
    label: str = "SUMO batch",
) -> list[
    tuple[str, str, float, float, int, float, float, int, int, int, int, int, int, float, int, float, float]
]:
    workers = min(os.cpu_count() or 4, 8)
    print(f"Running {len(tasks)} {label} episodes (3600 s each) across {workers} workers...")
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for idx, row in enumerate(pool.map(_run_task, tasks, chunksize=4), start=1):
            rows.append(row)
            if idx % 200 == 0 or idx == len(tasks):
                print(f"  {label} progress: {idx}/{len(tasks)}")
    return rows


# Writes SUMO baseline or sweep rows to CSV using standardized schema matching sim-core output.
# Stores vehicles_served and end_backlog separately alongside conservation totals.
def write_sumo_csv(
    rows: list[tuple[Any, ...]],
    out_path: Path,
) -> None:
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
            ]
        )
        for row in rows:
            sc, pol, pa, pb, seed, avg_d, avg_q, max_q, served, bkl, gen, ins, dis = row[:13]
            writer.writerow(
                [
                    sc,
                    pol,
                    f"{pa:.2f}",
                    f"{pb:.2f}",
                    seed,
                    f"{avg_d:.4f}",
                    f"{avg_q:.4f}",
                    max_q,
                    served,
                    bkl,
                    gen,
                    ins,
                    dis,
                ]
            )


# Sweeps queue_heuristic_5s over HEURISTIC_5S_KS on tuning seeds, warns on grid edges, and evaluates best k on 20 test seeds.
# Runs entirely through KaladyJunctionEnv.step() at 5 s boundaries to match the RL agent decision cadence.
def sweep_and_eval_queue_heuristic_5s(
    tuning_seeds: tuple[int, ...] = TUNING_SEEDS,
    test_seeds: tuple[int, ...] = TEST_SEEDS,
) -> tuple[dict[str, int], list[tuple[Any, ...]]]:
    tune_tasks = [
        (sc, "queue_heuristic_5s", float(k), 0.0, seed)
        for sc in SCENARIOS
        for k in HEURISTIC_5S_KS
        for seed in tuning_seeds
    ]
    tune_rows = run_sumo_batch(tune_tasks, label="SUMO queue_heuristic_5s k tuning")
    best_k: dict[str, int] = {}
    k_str = f"[{', '.join(str(k) for k in HEURISTIC_5S_KS)}]"
    print(f"\n=== Queue Heuristic 5s k Tuning (swept k in {k_str} on tuning seeds) ===")
    for sc in SCENARIOS:
        k_delays: dict[int, float] = {}
        for k in HEURISTIC_5S_KS:
            vals = [row[5] for row in tune_rows if row[0] == sc and int(round(row[2])) == k]
            k_delays[k] = sum(vals) / len(vals)
        k_star = min(k_delays, key=k_delays.get)  # type: ignore[arg-type]
        best_k[sc] = k_star
        edge_warn = " [WARNING: k AT EDGE!]" if k_star in (HEURISTIC_5S_KS[0], HEURISTIC_5S_KS[-1]) else ""
        sweep_summary = ", ".join(f"k={k}:{k_delays[k]:.1f}s" for k in HEURISTIC_5S_KS)
        print(f"  {sc:<11}: best_k={k_star:2d} (delay={k_delays[k_star]:6.2f}s){edge_warn} [{sweep_summary}]")

    test_tasks = [
        (sc, "queue_heuristic_5s", float(best_k[sc]), 0.0, seed)
        for sc in SCENARIOS
        for seed in test_seeds
    ]
    test_rows = run_sumo_batch(test_tasks, label="SUMO queue_heuristic_5s test eval")
    print("\n=== Queue Heuristic 5s Test Diagnostics (20 Unseen Test Seeds) ===")
    for sc in SCENARIOS:
        sc_rows = [r for r in test_rows if r[0] == sc]
        avg_d = sum(r[5] for r in sc_rows) / len(sc_rows)
        sw_pct = 100.0 * sum(r[13] for r in sc_rows) / len(sc_rows)
        chg = sum(r[14] for r in sc_rows) / len(sc_rows)
        maxg = sum(r[15] for r in sc_rows) / len(sc_rows)
        print(
            f"  {sc:<11}: best_k={best_k[sc]:2d} | delay={avg_d:6.2f}s | "
            f"5sSw={sw_pct:5.1f}% | Chg/ep={chg:5.1f} | MaxG={maxg:5.1f}s"
        )
    return best_k, test_rows


# Computes and saves the mean deterministic fixed-time reference delay per scenario on seeds 200,000..200,004.
# Uses each scenario's tuned best fixed pair from results/sumo_baselines.csv so train.py normalizes val/score_all cleanly.
def compute_and_save_validation_reference_delays(
    baselines_csv: Path | None = None,
    out_json: Path | None = None,
    val_seeds: tuple[int, ...] = tuple(200_000 + i for i in range(5)),
) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent.parent
    if baselines_csv is None:
        baselines_csv = repo_root / "results" / "sumo_baselines.csv"
    if out_json is None:
        out_json = repo_root / "results" / "validation_reference_delays.json"

    best_fixed: dict[str, tuple[float, float]] = {}
    with baselines_csv.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["policy"] == "fixed":
                best_fixed[r["scenario"]] = (float(r["param_a"]), float(r["param_b"]))

    tasks = [
        (sc, "fixed", best_fixed[sc][0], best_fixed[sc][1], seed)
        for sc in SCENARIOS
        for seed in val_seeds
    ]
    rows = run_sumo_batch(tasks, label="SUMO validation reference fixed")
    ref_delays: dict[str, float] = {}
    for sc in SCENARIOS:
        sc_rows = [r for r in rows if r[0] == sc]
        ref_delays[sc] = sum(float(r[5]) for r in sc_rows) / len(sc_rows)

    payload = {
        "seeds": list(val_seeds),
        "fixed_pairs": {sc: list(best_fixed[sc]) for sc in SCENARIOS},
        "reference_delays": ref_delays,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


# Replaces any prior rows for `policy_name` inside `csv_path` with `new_rows` and preserves all other baselines.
# Enables appending queue_heuristic_5s into results/sumo_baselines.csv without re-running the full 2D grid sweep.
def merge_policy_into_sumo_csv(
    csv_path: Path, policy_name: str, new_rows: list[tuple[Any, ...]]
) -> None:
    preserved: list[tuple[Any, ...]] = []
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["policy"] == policy_name:
                    continue
                preserved.append(
                    (
                        r["scenario"],
                        r["policy"],
                        float(r["param_a"]),
                        float(r["param_b"]),
                        int(r["seed"]),
                        float(r["avg_delay"]),
                        float(r["avg_queue"]),
                        int(float(r["max_queue"])),
                        int(float(r["vehicles_served"])),
                        int(float(r["end_backlog"])),
                        int(float(r["generated"])),
                        int(float(r["inserted"])),
                        int(float(r["discharged"])),
                    )
                )
    write_sumo_csv(preserved + new_rows, csv_path)


# Tunes 2D fixed-green pairs (g_a up to 200 s for shifting, 320 s for overload, g_b 10..120 s) and both heuristic cadences on tuning seeds, then evaluates on 20 test seeds.
# Ensures baseline hyperparameters are never selected on the same seeds used to score test performance.
def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    parser = argparse.ArgumentParser(description="Tune and evaluate SUMO non-AI baselines.")
    parser.add_argument(
        "--heuristic-5s-only",
        action="store_true",
        help="Only sweep/evaluate queue_heuristic_5s and merge into results/sumo_baselines.csv.",
    )
    parser.add_argument(
        "--val-ref-only",
        action="store_true",
        help="Only compute and save results/validation_reference_delays.json on seeds 200,000..200,004.",
    )
    args = parser.parse_args()

    out_path = repo_root / "results" / "sumo_baselines.csv"
    if args.val_ref_only:
        payload = compute_and_save_validation_reference_delays(baselines_csv=out_path)
        print("Saved results/validation_reference_delays.json:", json.dumps(payload, indent=2))
        return
    if args.heuristic_5s_only:
        _best_k5, h5_test_rows = sweep_and_eval_queue_heuristic_5s()
        merge_policy_into_sumo_csv(out_path, "queue_heuristic_5s", h5_test_rows)
        print(f"Merged {len(h5_test_rows)} queue_heuristic_5s test rows into {out_path}")
        return

    # Step 1: 2D (green_a, green_b) sweep and heuristic k sweep on tuning seeds (200,000+).
    sweep_tasks = [
        (sc, "fixed", float(ga), float(gb), seed)
        for sc in SCENARIOS
        for ga in SCENARIO_GREEN_GRIDS[sc][0]
        for gb in SCENARIO_GREEN_GRIDS[sc][1]
        for seed in TUNING_SEEDS
    ]
    heur_tune_tasks = [
        (sc, "heuristic", float(k), 0.0, seed)
        for sc in SCENARIOS
        for k in HEURISTIC_KS
        for seed in TUNING_SEEDS
    ]
    sweep_rows = run_sumo_batch(sweep_tasks, label="SUMO 2D tuning sweep")
    heur_tune_rows = run_sumo_batch(heur_tune_tasks, label="SUMO heuristic k tuning")
    write_sumo_csv(sweep_rows, repo_root / "results" / "sumo_sweep2d_tuning.csv")
    _best_k5, h5_test_rows = sweep_and_eval_queue_heuristic_5s()

    # Select lowest mean avg_delay pair, <=60s capped pair, and heuristic k per scenario on tuning seeds.
    best_pair: dict[str, tuple[int, int]] = {}
    capped60_pair: dict[str, tuple[int, int]] = {}
    best_k: dict[str, int] = {}
    for sc in SCENARIOS:
        pair_delays: dict[tuple[int, int], list[float]] = {}
        for row in sweep_rows:
            if row[0] == sc:
                pair_delays.setdefault((int(row[2]), int(row[3])), []).append(row[5])
        best_pair[sc] = min(pair_delays, key=lambda p: sum(pair_delays[p]) / len(pair_delays[p]))
        capped_candidates = {p: v for p, v in pair_delays.items() if p[0] <= 60 and p[1] <= 60}
        capped60_pair[sc] = min(
            capped_candidates,
            key=lambda p: sum(capped_candidates[p]) / len(capped_candidates[p]),
        )

        k_delays: dict[int, list[float]] = {}
        for row in heur_tune_rows:
            if row[0] == sc:
                k_delays.setdefault(int(row[2]), []).append(row[5])
        best_k[sc] = min(k_delays, key=lambda k: sum(k_delays[k]) / len(k_delays[k]))

    # Step 2: Evaluate best 2D fixed pair, capped-60s pair, Webster, and best heuristic k on 20 unseen TEST seeds (100,000+).
    test_tasks: list[tuple[str, str, float, float, int]] = []
    for sc in SCENARIOS:
        ga, gb = best_pair[sc]
        c_ga, c_gb = capped60_pair[sc]
        web = compute_webster_timing(sc, SUMO_SATURATION_FLOW_VPH)
        k_star = best_k[sc]
        for seed in TEST_SEEDS:
            test_tasks.append((sc, "fixed", float(ga), float(gb), seed))
            test_tasks.append((sc, "capped60", float(c_ga), float(c_gb), seed))
            test_tasks.append((sc, "webster", float(web["g0"]), float(web["g1"]), seed))
            test_tasks.append((sc, "heuristic", float(k_star), 0.0, seed))

    test_rows = run_sumo_batch(test_tasks, label="SUMO test evaluation") + h5_test_rows
    write_sumo_csv(test_rows, out_path)
    print(f"Saved {len(test_rows)} test rows to {out_path}")


if __name__ == "__main__":
    main()
