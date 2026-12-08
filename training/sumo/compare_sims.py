# Runs cross-simulator baseline alignment (saturation flows, Webster timing, extended 2D sweeps g_a<=200 for shifting/overload, capped-60s, heuristic k, regret, and charts).
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import subprocess
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines_sumo import (
    HEURISTIC_KS,
    LOST_TIME_SECONDS,
    MIN_GREEN_SECONDS,
    SCENARIO_GREEN_GRIDS,
    SCENARIOS,
    TEST_SEEDS,
    TUNING_SEEDS as SUMO_TUNING_SEEDS,
    compute_webster_timing,
    record_stage_timing,
    run_sumo_batch,
    sweep_and_eval_queue_heuristic_5s,
    write_sumo_csv,
)
from junction_env import measure_sumo_saturation_flow

RUST_TUNING_SEEDS_START = 200_000
RUST_TUNING_SEEDS_COUNT = 20
TEST_SEEDS_START = TEST_SEEDS[0]
TEST_SEEDS_COUNT = len(TEST_SEEDS)


# Computes average fractional ranks for a 1D array so Spearman correlation handles ties properly.
# Avoids extra dependencies while matching scipy.stats.spearmanr rank tie handling.
def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_vals = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


# Computes Spearman's rank correlation rho between two equal-length curves.
# Measures whether Rust and SUMO rank (green_a, green_b) controller settings in the same order.
def spearman_rho(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    rx = _rankdata(np.asarray(x, dtype=np.float64))
    ry = _rankdata(np.asarray(y, dtype=np.float64))
    rx_c = rx - np.mean(rx)
    ry_c = ry - np.mean(ry)
    denom = float(np.sqrt(np.sum(rx_c * rx_c) * np.sum(ry_c * ry_c)))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(rx_c * ry_c) / denom)


# Builds a uniform float-valued metric dictionary from raw scalar fields for cross-simulator aggregation.
# Keeps Rust CSV rows and SUMO tuple rows in an identical shape.
def _make_metric_dict(
    seed: int,
    avg_delay: float,
    avg_queue: float,
    max_queue: float,
    vehicles_served: float,
    end_backlog: float,
    generated: float,
    inserted: float,
    discharged: float,
    switch_frac: float = 0.0,
    phase_changes: float = 0.0,
    longest_green_s: float = 0.0,
) -> dict[str, float]:
    return {
        "seed": float(seed),
        "avg_delay": float(avg_delay),
        "avg_queue": float(avg_queue),
        "max_queue": float(max_queue),
        "vehicles_served": float(vehicles_served),
        "end_backlog": float(end_backlog),
        "generated": float(generated),
        "inserted": float(inserted),
        "discharged": float(discharged),
        "switch_frac": float(switch_frac),
        "phase_changes": float(phase_changes),
        "longest_green_s": float(longest_green_s),
    }


# Builds the native release `experiment` binary and measures single-arm saturation flow in Rust.
# Ensures all Rust calls in this run reflect the latest compiled sim-core code.
def build_and_measure_rust_sat_flow(repo_root: Path) -> tuple[Path, float]:
    sim_core_dir = repo_root / "sim-core"
    subprocess.run(
        ["cargo", "build", "--release", "--bin", "experiment"],
        cwd=sim_core_dir,
        check=True,
    )
    bin_path = sim_core_dir / "target" / "release" / "experiment"
    res = subprocess.run(
        [str(bin_path), "--sat-flow"],
        check=True,
        capture_output=True,
        text=True,
    )
    return bin_path, float(res.stdout.strip().splitlines()[-1])


# Runs Rust --sweep-2d across all scenarios (parallelized in Rust) and saves results/rust_sweep2d_tuning.csv.
# Returns nested lookup rust_data[scenario][(green_a, green_b)] -> list of per-seed metric dicts.
def run_rust_sweep_2d(
    bin_path: Path, out_csv: Path
) -> dict[str, dict[tuple[int, int], list[dict[str, float]]]]:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(bin_path),
            "--sweep-2d",
            str(RUST_TUNING_SEEDS_START),
            str(RUST_TUNING_SEEDS_COUNT),
            "1",
            str(out_csv),
        ],
        check=True,
    )
    data: dict[str, dict[tuple[int, int], list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    with out_csv.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pair = (int(row["green_a"]), int(row["green_b"]))
            data[row["scenario"]][pair].append(
                _make_metric_dict(
                    int(row["seed"]),
                    float(row["avg_delay"]),
                    float(row["avg_queue"]),
                    float(row["max_queue"]),
                    float(row["vehicles_served"]),
                    float(row["end_backlog"]),
                    float(row["generated"]),
                    float(row["inserted"]),
                    float(row["discharged"]),
                )
            )
    return data


# Runs Rust --eval-batch for a single scenario/mode/parameters over [start_seed, start_seed + num_seeds).
# Returns list of per-seed metric dicts for test evaluation, capped-60s, foreign-regret, or heuristic tuning.
def run_rust_eval_batch(
    bin_path: Path,
    scenario: str,
    mode: str,
    param_a: float,
    param_b: float,
    start_seed: int,
    num_seeds: int,
) -> list[dict[str, float]]:
    res = subprocess.run(
        [
            str(bin_path),
            "--eval-batch",
            scenario,
            mode,
            f"{param_a}",
            f"{param_b}",
            str(start_seed),
            str(num_seeds),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows: list[dict[str, float]] = []
    for row in csv.DictReader(res.stdout.splitlines()):
        rows.append(
            _make_metric_dict(
                int(row["seed"]),
                float(row["avg_delay"]),
                float(row["avg_queue"]),
                float(row["max_queue"]),
                float(row["vehicles_served"]),
                float(row["end_backlog"]),
                float(row["generated"]),
                float(row["inserted"]),
                float(row["discharged"]),
                float(row.get("switch_frac", 0.0)),
                float(row.get("phase_changes", 0.0)),
                float(row.get("longest_green_s", 0.0)),
            )
        )
    return rows


# Runs SUMO 2D tuning sweep (g_a<=200 for shifting, g_a<=320 for overload, g_b<=120) and saves results/sumo_sweep2d_tuning.csv.
# When reuse_existing is True, loads cached rows matching (scenario, ga, gb, seed) and only computes missing grid points.
def run_sumo_sweep_2d(
    out_csv: Path, reuse_existing: bool = False
) -> dict[str, dict[tuple[int, int], list[dict[str, float]]]]:
    cached: dict[tuple[str, int, int, int], tuple[object, ...]] = {}
    if reuse_existing and out_csv.exists():
        with out_csv.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                sc = row["scenario"]
                ga = int(round(float(row["param_a"])))
                gb = int(round(float(row["param_b"])))
                seed = int(row["seed"])
                cached[(sc, ga, gb, seed)] = (
                    sc,
                    "fixed",
                    float(ga),
                    float(gb),
                    seed,
                    float(row["avg_delay"]),
                    float(row["avg_queue"]),
                    int(float(row["max_queue"])),
                    int(float(row["vehicles_served"])),
                    int(float(row["end_backlog"])),
                    int(float(row["generated"])),
                    int(float(row["inserted"])),
                    int(float(row["discharged"])),
                )

    wanted_keys = [
        (sc, ga, gb, seed)
        for sc in SCENARIOS
        for ga in SCENARIO_GREEN_GRIDS[sc][0]
        for gb in SCENARIO_GREEN_GRIDS[sc][1]
        for seed in SUMO_TUNING_SEEDS
    ]
    missing_tasks = [
        (sc, "fixed", float(ga), float(gb), seed)
        for (sc, ga, gb, seed) in wanted_keys
        if (sc, ga, gb, seed) not in cached
    ]
    if cached:
        print(
            f"SUMO 2D tuning cache hit: {len(wanted_keys) - len(missing_tasks)}/{len(wanted_keys)} rows; "
            f"running {len(missing_tasks)} new rows."
        )
    if missing_tasks:
        new_rows = run_sumo_batch(missing_tasks, label="SUMO 2D tuning sweep")
        for r in new_rows:
            cached[(r[0], int(round(r[2])), int(round(r[3])), r[4])] = r

    ordered_rows = [cached[k] for k in wanted_keys]
    write_sumo_csv(ordered_rows, out_csv)

    data: dict[str, dict[tuple[int, int], list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in ordered_rows:
        sc, _pol, pa, pb, seed, avg_d, avg_q, max_q, served, bkl, gen, ins, dis = row[:13]
        data[str(sc)][(int(round(float(pa))), int(round(float(pb))))].append(
            _make_metric_dict(
                int(seed),
                float(avg_d),
                float(avg_q),
                float(max_q),
                float(served),
                float(bkl),
                float(gen),
                float(ins),
                float(dis),
            )
        )
    return data


# Finds uncapped and <=60s-capped best (green_a, green_b) pairs, flags scenario grid-edge hits, and computes grid delay spread.
# Checks edge hits against each scenario's exact grid bounds (e.g. 200 s upper g_a for shifting/overload).
def summarize_grid_scenario(
    scenario: str,
    grid_runs: dict[tuple[int, int], list[dict[str, float]]],
) -> dict[str, object]:
    ga_grid, gb_grid = SCENARIO_GREEN_GRIDS[scenario]
    pair_means = {
        pair: float(np.mean([r["avg_delay"] for r in runs]))
        for pair, runs in grid_runs.items()
    }
    pair_stds = {
        pair: float(np.std([r["avg_delay"] for r in runs]))
        for pair, runs in grid_runs.items()
    }
    best_pair = min(pair_means, key=pair_means.get)  # type: ignore[arg-type]
    worst_pair = max(pair_means, key=pair_means.get)  # type: ignore[arg-type]
    capped_means = {p: m for p, m in pair_means.items() if p[0] <= 60 and p[1] <= 60}
    capped_best = min(capped_means, key=capped_means.get)  # type: ignore[arg-type]

    on_edge = best_pair[0] in (ga_grid[0], ga_grid[-1]) or best_pair[1] in (gb_grid[0], gb_grid[-1])
    return {
        "best_pair": best_pair,
        "capped_best": capped_best,
        "worst_pair": worst_pair,
        "best_delay": pair_means[best_pair],
        "capped_delay": capped_means[capped_best],
        "worst_delay": pair_means[worst_pair],
        "spread": pair_means[worst_pair] - pair_means[best_pair],
        "mean_seed_std": float(np.mean(list(pair_stds.values()))),
        "on_edge": on_edge,
        "pair_means": pair_means,
    }


# Computes signed percentage gap (sumo - rust) / rust * 100 across paired seeds (mean and std).
# Returns (nan, nan) if Rust baseline is zero while SUMO is non-zero (e.g. end_backlog near 0).
def paired_pct_gap(
    rust_runs: list[dict[str, float]], sumo_runs: list[dict[str, float]], key: str
) -> tuple[float, float]:
    rust_by_seed = {int(r["seed"]): r[key] for r in rust_runs}
    sumo_by_seed = {int(s["seed"]): s[key] for s in sumo_runs}
    gaps: list[float] = []
    for seed in TEST_SEEDS:
        r_val = rust_by_seed[seed]
        s_val = sumo_by_seed[seed]
        if abs(r_val) > 1e-9:
            gaps.append(((s_val - r_val) / r_val) * 100.0)
        elif abs(s_val) <= 1e-9:
            gaps.append(0.0)
        else:
            return float("nan"), float("nan")
    return float(np.mean(gaps)), float(np.std(gaps))


# Prints single-arm saturation flows, flow ratios y0/y1/Y, capacity utilization, Y > 0.9 warnings, and Webster params.
# Establishes traffic-engineering capacity headroom before comparing controllers across simulators.
def print_traffic_engineering_summary(
    rust_sat: float, sumo_sat: float
) -> tuple[dict[str, dict[str, float | bool]], dict[str, dict[str, float | bool]]]:
    sat_gap = ((sumo_sat - rust_sat) / rust_sat) * 100.0
    print("\n=== Single-Arm Saturation Flow (Standing Queue, t=10..130 s) ===")
    print(f"  Rust sim-core : {rust_sat:7.2f} veh/h (headway = {3600.0 / rust_sat:.3f} s/veh)")
    print(f"  SUMO (IDM)    : {sumo_sat:7.2f} veh/h (headway = {3600.0 / sumo_sat:.3f} s/veh)")
    print(f"  Gap (SUMO vs Rust): {sat_gap:+.2f}%")

    print(
        f"\n=== Flow Ratios, Critical Sum Y, Capacity Utilization & Webster Timing (L={LOST_TIME_SECONDS:.1f} s) ==="
    )
    hdr = (
        f"{'Scenario':<11} | {'Sim':<5} | {'y0':>6} | {'y1':>6} | {'Y=y0+y1':>7} | "
        f"{'CapUtil':>7} | {'C0 (s)':>7} | {'g0 (s)':>6} | {'g1 (s)':>6} | Status"
    )
    print(hdr)
    print("-" * len(hdr))

    rust_web: dict[str, dict[str, float | bool]] = {}
    sumo_web: dict[str, dict[str, float | bool]] = {}
    for sc in SCENARIOS:
        rust_web[sc] = compute_webster_timing(sc, rust_sat)
        sumo_web[sc] = compute_webster_timing(sc, sumo_sat)
        for sim_name, info in [("Rust", rust_web[sc]), ("SUMO", sumo_web[sc])]:
            flag = "WARNING: Y > 0.9!" if info["over_90"] else "OK"
            print(
                f"{sc:<11} | {sim_name:<5} | {info['y0']:6.3f} | {info['y1']:6.3f} | "
                f"{info['Y']:7.3f} | {info['capacity_util']:7.3f} | {info['C0']:7.2f} | "
                f"{info['g0']:6.2f} | {info['g1']:6.2f} | {flag}"
            )
    return rust_web, sumo_web


# Plots 4-panel bars comparing Rust vs. SUMO on 20 unseen TEST seeds at each scenario's tuned best fixed pair.
# Saves docs/sim_agreement.png with +/-1 std error bars.
def save_best_agreement_chart(
    test_results: dict[str, dict[str, dict[str, list[dict[str, float]]]]],
    best_pairs: dict[str, tuple[tuple[int, int], tuple[int, int]]],
    plot_path: Path,
) -> None:
    metrics_meta = [
        ("avg_delay", "Average Delay (s, incl. unfinished & backlog)"),
        ("avg_queue", "Average Queue (cars)"),
        ("max_queue", "Max Queue (cars)"),
        ("vehicles_served", "Vehicles Served"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.0))
    x = np.arange(len(SCENARIOS))
    width = 0.35

    for ax, (key, title) in zip(axes.flat, metrics_meta):
        r_means = [float(np.mean([r[key] for r in test_results[s]["fixed"]["rust"]])) for s in SCENARIOS]
        r_stds = [float(np.std([r[key] for r in test_results[s]["fixed"]["rust"]])) for s in SCENARIOS]
        s_means = [float(np.mean([r[key] for r in test_results[s]["fixed"]["sumo"]])) for s in SCENARIOS]
        s_stds = [float(np.std([r[key] for r in test_results[s]["fixed"]["sumo"]])) for s in SCENARIOS]

        bars_r = ax.bar(
            x - width / 2, r_means, width, yerr=r_stds, capsize=4, label="Rust (sim-core)", color="#2563eb"
        )
        bars_s = ax.bar(
            x + width / 2, s_means, width, yerr=s_stds, capsize=4, label="SUMO (1.29)", color="#ea580c"
        )

        for bar, std_val in list(zip(bars_r, r_stds)) + list(zip(bars_s, s_stds)):
            h = bar.get_height()
            fmt = f"{h:.1f}" if key in ("avg_delay", "avg_queue") else f"{h:.0f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + std_val,
                fmt,
                ha="center",
                va="bottom",
                fontsize=8,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(
            [
                f"{s.capitalize()}\nR:{best_pairs[s][0][0]}/{best_pairs[s][0][1]}s\nS:{best_pairs[s][1][0]}/{best_pairs[s][1][1]}s"
                for s in SCENARIOS
            ],
            fontsize=8.5,
        )
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.margins(y=0.20)

    axes[0, 0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle(
        f"Rust sim-core vs. SUMO at Extended Tuned Best Pair (20 Unseen Test Seeds, Mean ± 1 Std)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# Plots 1D green_a delay slices (holding green_b = g_b*) across the full scenario g_a grid (up to 200 s for shifting/overload).
# Marks Webster g0 and annotates the full 2D Spearman rank correlation rho in docs/green_sweep_agreement.png.
def save_green_sweep_slice_chart(
    rust_grid: dict[str, dict[tuple[int, int], list[dict[str, float]]]],
    sumo_grid: dict[str, dict[tuple[int, int], list[dict[str, float]]]],
    best_pairs: dict[str, tuple[tuple[int, int], tuple[int, int]]],
    rust_web: dict[str, dict[str, float | bool]],
    rhos_2d: dict[str, float],
    plot_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(17.2, 4.7), sharey=False)

    for ax, sc in zip(axes, SCENARIOS):
        ga_grid = SCENARIO_GREEN_GRIDS[sc][0]
        greens = np.array(ga_grid)
        (_r_ga_star, r_gb_star), (_s_ga_star, s_gb_star) = best_pairs[sc]
        r_means = np.array(
            [np.mean([r["avg_delay"] for r in rust_grid[sc][(ga, r_gb_star)]]) for ga in ga_grid]
        )
        r_stds = np.array(
            [np.std([r["avg_delay"] for r in rust_grid[sc][(ga, r_gb_star)]]) for ga in ga_grid]
        )
        s_means = np.array(
            [np.mean([s["avg_delay"] for s in sumo_grid[sc][(ga, s_gb_star)]]) for ga in ga_grid]
        )
        s_stds = np.array(
            [np.std([s["avg_delay"] for s in sumo_grid[sc][(ga, s_gb_star)]]) for ga in ga_grid]
        )

        ax.plot(greens, r_means, marker="o", markersize=4, color="#2563eb", linewidth=2.0, label=f"Rust (g_b*={r_gb_star}s)")
        ax.fill_between(greens, r_means - r_stds, r_means + r_stds, color="#2563eb", alpha=0.14)
        ax.plot(greens, s_means, marker="s", markersize=4, color="#ea580c", linewidth=2.0, label=f"SUMO (g_b*={s_gb_star}s)")
        ax.fill_between(greens, s_means - s_stds, s_means + s_stds, color="#ea580c", alpha=0.14)

        r_web_g0 = float(rust_web[sc]["g0"])
        if r_web_g0 <= float(ga_grid[-1]):
            ax.axvline(r_web_g0, color="#16a34a", linestyle="--", linewidth=1.4, label=f"Webster g0={r_web_g0:.0f}s")

        ax.set_title(f"{sc.capitalize()}\n(2D {len(ga_grid)*12}-pair ρ = {rhos_2d[sc]:+.3f})", fontsize=10.5)
        ax.set_xlabel("Phase 0 Green Duration g_a (s)")
        tick_step = 2 if len(greens) <= 12 else (3 if len(greens) <= 20 else 5)
        ax.set_xticks(greens[::tick_step])
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=7.5)

    axes[0].set_ylabel("Average Delay (s, ±1 std across tuning seeds)")
    fig.suptitle(
        "Delay vs. Phase 0 Green (Slice at Best g_b*, g_a<=200s shifting, <=320s overload): Rust vs. SUMO",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# Executes full calibration, extended 2D sweeps, capped-60s, heuristic k, cross-simulator regret, test evals, and plots.
# Saves baseline CSVs and comparison charts in results/ and docs/.
def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Rust sim-core and SUMO baselines.")
    parser.add_argument(
        "--reuse-sumo-grid",
        action="store_true",
        help="Reuse matching rows already saved in results/sumo_sweep2d_tuning.csv and compute only new grid points.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent
    docs_dir = repo_root / "docs"
    results_dir = repo_root / "results"
    docs_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    total_t0 = time.monotonic()

    # 1. Measure single-arm saturation flow in both simulators.
    stage_t0 = time.monotonic()
    rust_bin, rust_sat = build_and_measure_rust_sat_flow(repo_root)
    sumo_sat = measure_sumo_saturation_flow(use_libsumo=True)
    rust_web, sumo_web = print_traffic_engineering_summary(rust_sat, sumo_sat)
    record_stage_timing("compare_sims.py", "sat_flow_and_webster", time.monotonic() - stage_t0)

    # 2. Run extended 2D (green_a, green_b) sweep on TUNING seeds (200,000+).
    stage_t0 = time.monotonic()
    rust_grid = run_rust_sweep_2d(rust_bin, results_dir / "rust_sweep2d_tuning.csv")
    record_stage_timing("compare_sims.py", "rust_2d_sweep", time.monotonic() - stage_t0)

    stage_t0 = time.monotonic()
    sumo_grid = run_sumo_sweep_2d(
        results_dir / "sumo_sweep2d_tuning.csv", reuse_existing=args.reuse_sumo_grid
    )
    record_stage_timing(
        "compare_sims.py",
        "sumo_2d_sweep",
        time.monotonic() - stage_t0,
        notes="cached_reuse" if args.reuse_sumo_grid else "full",
    )

    print(
        f"\n=== Extended 2D Grid Tuning Results (g_a<=120 balanced/asym, g_a<=200 shifting, g_a<=320 overload; "
        f"Rust={RUST_TUNING_SEEDS_COUNT} seeds, SUMO={len(SUMO_TUNING_SEEDS)} seeds) ==="
    )
    best_pairs: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {}
    capped_pairs: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {}
    rhos_2d: dict[str, float] = {}
    rust_grid_stats: dict[str, dict[str, object]] = {}
    sumo_grid_stats: dict[str, dict[str, object]] = {}

    for sc in SCENARIOS:
        r_stat = summarize_grid_scenario(sc, rust_grid[sc])
        s_stat = summarize_grid_scenario(sc, sumo_grid[sc])
        rust_grid_stats[sc] = r_stat
        sumo_grid_stats[sc] = s_stat

        pairs_sorted = sorted(r_stat["pair_means"].keys())  # type: ignore[union-attr]
        r_curve = [r_stat["pair_means"][p] for p in pairs_sorted]  # type: ignore[index]
        s_curve = [s_stat["pair_means"][p] for p in pairs_sorted]  # type: ignore[index]
        rho = spearman_rho(r_curve, s_curve)
        rhos_2d[sc] = rho

        r_best = r_stat["best_pair"]  # type: ignore[assignment]
        s_best = s_stat["best_pair"]  # type: ignore[assignment]
        r_cap = r_stat["capped_best"]  # type: ignore[assignment]
        s_cap = s_stat["capped_best"]  # type: ignore[assignment]
        best_pairs[sc] = (r_best, s_best)
        capped_pairs[sc] = (r_cap, s_cap)

        r_edge = " [WARNING: GRID EDGE!]" if r_stat["on_edge"] else ""
        s_edge = " [WARNING: GRID EDGE!]" if s_stat["on_edge"] else ""
        print(
            f"  {sc:<11}: Rust best=({r_best[0]:3d},{r_best[1]:3d}) delay={r_stat['best_delay']:6.2f}s "
            f"| cap<=60=({r_cap[0]:2d},{r_cap[1]:2d}) delay={r_stat['capped_delay']:6.2f}s "
            f"[spread {r_stat['spread']:6.1f}s vs std {r_stat['mean_seed_std']:5.2f}s]{r_edge}\n"
            f"               SUMO best=({s_best[0]:3d},{s_best[1]:3d}) delay={s_stat['best_delay']:6.2f}s "
            f"| cap<=60=({s_cap[0]:2d},{s_cap[1]:2d}) delay={s_stat['capped_delay']:6.2f}s "
            f"[spread {s_stat['spread']:6.1f}s vs std {s_stat['mean_seed_std']:5.2f}s]{s_edge} | 2D rho={rho:+.3f}"
        )

    # 3. Tune queue-heuristic threshold k on tuning seeds (200,000+).
    stage_t0 = time.monotonic()
    heur_sumo_tasks = [
        (sc, "heuristic", float(k), 0.0, seed)
        for sc in SCENARIOS
        for k in HEURISTIC_KS
        for seed in SUMO_TUNING_SEEDS
    ]
    heur_sumo_raw = run_sumo_batch(heur_sumo_tasks, label="SUMO heuristic k tuning")
    best_k: dict[str, tuple[int, int]] = {}
    k_range_str = f"[{', '.join(str(k) for k in HEURISTIC_KS)}]"
    print(f"\n=== Queue Heuristic k Tuning (swept k in {k_range_str} on tuning seeds) ===")
    print(
        f"  Heuristic fallback rules: min_green = {MIN_GREEN_SECONDS:.1f} s (enforced by signal safety layer); "
        f"max_green = None (unbounded, no forced maximum-green fallback)"
    )
    for sc in SCENARIOS:
        r_k_scores = {
            k: float(
                np.mean(
                    [
                        r["avg_delay"]
                        for r in run_rust_eval_batch(
                            rust_bin,
                            sc,
                            "heuristic",
                            float(k),
                            0.0,
                            RUST_TUNING_SEEDS_START,
                            RUST_TUNING_SEEDS_COUNT,
                        )
                    ]
                )
            )
            for k in HEURISTIC_KS
        }
        s_k_scores = {
            k: float(np.mean([row[5] for row in heur_sumo_raw if row[0] == sc and int(round(row[2])) == k]))
            for k in HEURISTIC_KS
        }
        r_k_star = min(r_k_scores, key=r_k_scores.get)  # type: ignore[arg-type]
        s_k_star = min(s_k_scores, key=s_k_scores.get)  # type: ignore[arg-type]
        best_k[sc] = (r_k_star, s_k_star)
        r_edge_k = " [WARNING: k AT EDGE!]" if r_k_star in (HEURISTIC_KS[0], HEURISTIC_KS[-1]) else ""
        s_edge_k = " [WARNING: k AT EDGE!]" if s_k_star in (HEURISTIC_KS[0], HEURISTIC_KS[-1]) else ""
        r_sweep_str = ", ".join(f"k={k}:{r_k_scores[k]:.1f}s" for k in HEURISTIC_KS)
        s_sweep_str = ", ".join(f"k={k}:{s_k_scores[k]:.1f}s" for k in HEURISTIC_KS)
        print(
            f"  {sc:<11}: Rust best_k={r_k_star:2d} (delay={r_k_scores[r_k_star]:6.2f}s){r_edge_k} [{r_sweep_str}]\n"
            f"               SUMO best_k={s_k_star:2d} (delay={s_k_scores[s_k_star]:6.2f}s){s_edge_k} [{s_sweep_str}]"
        )
    record_stage_timing("compare_sims.py", "heuristic_k_tuning", time.monotonic() - stage_t0)

    # 4. Evaluate best, capped-60s, Webster, best heuristic k, AND foreign best pair (for regret) on 20 TEST seeds (100,000..100,019).
    # Deduplicate fixed-pair SUMO evaluations when capped60 or foreign best matches SUMO's own best.
    stage_t0 = time.monotonic()
    unique_sumo_tasks: list[tuple[str, str, float, float, int]] = []
    seen_sumo_keys: set[tuple[str, str, float, float, int]] = set()
    for sc in SCENARIOS:
        (r_best, s_best) = best_pairs[sc]
        (_r_cap, s_cap) = capped_pairs[sc]
        s_web = sumo_web[sc]
        (_r_k, s_k) = best_k[sc]
        specs = [
            ("fixed", float(s_best[0]), float(s_best[1])),
            ("fixed", float(s_cap[0]), float(s_cap[1])),
            ("fixed", float(r_best[0]), float(r_best[1])),
            ("webster", float(s_web["g0"]), float(s_web["g1"])),
            ("heuristic", float(s_k), 0.0),
        ]
        for pol, pa, pb in specs:
            for seed in TEST_SEEDS:
                key = (sc, pol, round(pa, 2), round(pb, 2), seed)
                if key not in seen_sumo_keys:
                    seen_sumo_keys.add(key)
                    unique_sumo_tasks.append((sc, pol, pa, pb, seed))

    sumo_raw_rows = run_sumo_batch(unique_sumo_tasks, label="SUMO 20-seed test eval (incl. capped60 & regret)")
    sumo_lookup: dict[tuple[str, str, float, float, int], tuple[object, ...]] = {
        (str(r[0]), str(r[1]), round(float(r[2]), 2), round(float(r[3]), 2), int(r[4])): r
        for r in sumo_raw_rows
    }

    test_results: dict[str, dict[str, dict[str, list[dict[str, float]]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    rust_csv_rows: list[list[object]] = []
    sumo_csv_rows: list[tuple[object, ...]] = []

    for sc in SCENARIOS:
        (r_best, s_best) = best_pairs[sc]
        (r_cap, s_cap) = capped_pairs[sc]
        r_web = rust_web[sc]
        s_web = sumo_web[sc]
        (r_k, s_k) = best_k[sc]

        rust_specs = [
            ("fixed", "fixed", float(r_best[0]), float(r_best[1]), True),
            ("capped60", "fixed", float(r_cap[0]), float(r_cap[1]), True),
            ("webster", "fixed", float(r_web["g0"]), float(r_web["g1"]), True),
            ("heuristic", "heuristic", float(r_k), 0.0, True),
            ("foreign", "fixed", float(s_best[0]), float(s_best[1]), False),
        ]
        for ctrl_label, mode, pa, pb, save_to_csv in rust_specs:
            r_runs = run_rust_eval_batch(
                rust_bin, sc, mode, pa, pb, TEST_SEEDS_START, TEST_SEEDS_COUNT
            )
            test_results[sc][ctrl_label]["rust"] = r_runs
            if save_to_csv:
                for r in r_runs:
                    rust_csv_rows.append(
                        [
                            sc,
                            ctrl_label,
                            f"{pa:.2f}",
                            f"{pb:.2f}",
                            int(r["seed"]),
                            f"{r['avg_delay']:.4f}",
                            f"{r['avg_queue']:.4f}",
                            int(r["max_queue"]),
                            int(r["vehicles_served"]),
                            int(r["end_backlog"]),
                            int(r["generated"]),
                            int(r["inserted"]),
                            int(r["discharged"]),
                        ]
                    )

        sumo_specs = [
            ("fixed", "fixed", float(s_best[0]), float(s_best[1]), True),
            ("capped60", "fixed", float(s_cap[0]), float(s_cap[1]), True),
            ("webster", "webster", float(s_web["g0"]), float(s_web["g1"]), True),
            ("heuristic", "heuristic", float(s_k), 0.0, True),
            ("foreign", "fixed", float(r_best[0]), float(r_best[1]), False),
        ]
        for ctrl_label, lookup_pol, pa, pb, save_to_csv in sumo_specs:
            s_dicts: list[dict[str, float]] = []
            for seed in TEST_SEEDS:
                row = sumo_lookup[(sc, lookup_pol, round(pa, 2), round(pb, 2), seed)]
                s_dicts.append(
                    _make_metric_dict(
                        int(row[4]),
                        float(row[5]),
                        float(row[6]),
                        float(row[7]),
                        float(row[8]),
                        float(row[9]),
                        float(row[10]),
                        float(row[11]),
                        float(row[12]),
                        float(row[13]),
                        float(row[14]),
                        float(row[15]),
                    )
                )
                if save_to_csv:
                    sumo_csv_rows.append(
                        (sc, ctrl_label, row[2], row[3], row[4], row[5], row[6], row[7], row[8], row[9], row[10], row[11], row[12])
                    )
            test_results[sc][ctrl_label]["sumo"] = s_dicts

    _best_k5, h5_test_rows = sweep_and_eval_queue_heuristic_5s()
    sumo_csv_rows.extend(
        (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12])
        for r in h5_test_rows
    )
    write_sumo_csv(sumo_csv_rows, results_dir / "sumo_baselines.csv")
    with (results_dir / "rust_baselines.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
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
        w.writerows(rust_csv_rows)

    # 5. Print comprehensive TEST comparison across fixed, capped60, Webster, and heuristic best k.
    print(f"\n=== Unseen Test Evaluation ({TEST_SEEDS_COUNT} Seeds: 100,000..100,019) ===")
    hdr = (
        f"{'Scenario':<10} | {'Policy':<19} | {'Metric':<15} | {'Rust (Mean ± Std)':>19} | "
        f"{'SUMO (Mean ± Std)':>19} | {'Gap % (Mean ± Std)':>20}"
    )
    print(hdr)
    print("-" * len(hdr))
    metric_keys = ("avg_delay", "avg_queue", "max_queue", "vehicles_served", "end_backlog")

    for sc in SCENARIOS:
        r_best, s_best = best_pairs[sc]
        r_cap, s_cap = capped_pairs[sc]
        r_k, s_k = best_k[sc]
        ctrl_labels = [
            ("fixed", f"best({r_best[0]}/{r_best[1]}|{s_best[0]}/{s_best[1]})"),
            ("capped60", f"cap60({r_cap[0]}/{r_cap[1]}|{s_cap[0]}/{s_cap[1]})"),
            ("webster", "webster"),
            ("heuristic", f"heur(k={r_k}|{s_k})"),
        ]
        for ctrl_key, label in ctrl_labels:
            r_runs = test_results[sc][ctrl_key]["rust"]
            s_runs = test_results[sc][ctrl_key]["sumo"]
            for mk in metric_keys:
                r_m, r_sd = float(np.mean([r[mk] for r in r_runs])), float(np.std([r[mk] for r in r_runs]))
                s_m, s_sd = float(np.mean([s[mk] for s in s_runs])), float(np.std([s[mk] for s in s_runs]))
                g_m, g_sd = paired_pct_gap(r_runs, s_runs, mk)
                gap_str = f"{g_m:+7.1f}% ± {g_sd:6.1f}%" if not np.isnan(g_m) else "         N/A (R=0)  "
                print(
                    f"{sc:<10} | {label:<19} | {mk:<15} | "
                    f"{r_m:8.2f} ± {r_sd:7.2f} | {s_m:8.2f} ± {s_sd:7.2f} | {gap_str}"
                )

    # 6. Print Cross-Simulator Regret Table on 20 unseen TEST seeds.
    print(f"\n=== Cross-Simulator Foreign-Best Regret (20 Test Seeds: 100,000..100,019) ===")
    r_hdr = (
        f"{'Scenario':<10} | {'Eval Sim':<8} | {'Own Best':<10} | {'Foreign':<10} | "
        f"{'Own Delay':>10} | {'Foreign Delay':>13} | {'Regret (s)':>10} | {'Regret (%)':>10}"
    )
    print(r_hdr)
    print("-" * len(r_hdr))
    for sc in SCENARIOS:
        r_best, s_best = best_pairs[sc]
        r_own = float(np.mean([r["avg_delay"] for r in test_results[sc]["fixed"]["rust"]]))
        r_for = float(np.mean([r["avg_delay"] for r in test_results[sc]["foreign"]["rust"]]))
        r_reg_s = r_for - r_own
        r_reg_p = (r_reg_s / max(1e-9, r_own)) * 100.0
        print(
            f"{sc:<10} | {'Rust':<8} | {f'({r_best[0]},{r_best[1]})':<10} | {f'({s_best[0]},{s_best[1]})':<10} | "
            f"{r_own:9.2f}s | {r_for:12.2f}s | {r_reg_s:+9.2f}s | {r_reg_p:+9.1f}%"
        )

        s_own = float(np.mean([s["avg_delay"] for s in test_results[sc]["fixed"]["sumo"]]))
        s_for = float(np.mean([s["avg_delay"] for s in test_results[sc]["foreign"]["sumo"]]))
        s_reg_s = s_for - s_own
        s_reg_p = (s_reg_s / max(1e-9, s_own)) * 100.0
        print(
            f"{sc:<10} | {'SUMO':<8} | {f'({s_best[0]},{s_best[1]})':<10} | {f'({r_best[0]},{r_best[1]})':<10} | "
            f"{s_own:9.2f}s | {s_for:12.2f}s | {s_reg_s:+9.2f}s | {s_reg_p:+9.1f}%"
        )

    save_best_agreement_chart(test_results, best_pairs, docs_dir / "sim_agreement.png")
    save_green_sweep_slice_chart(
        rust_grid,
        sumo_grid,
        best_pairs,
        rust_web,
        rhos_2d,
        docs_dir / "green_sweep_agreement.png",
    )

    # 7. Print Best-k Queue Heuristic Switching Diagnostics (min_green=7s safety layer, max_green=None).
    print("\n=== Queue Heuristic Best-k Switching Diagnostics (20 Test Seeds: 100,000..100,019) ===")
    print(f"  Fallbacks: min_green = {MIN_GREEN_SECONDS:.1f} s (safety layer); max_green = None (unbounded)")
    h_hdr = (
        f"{'Scenario':<10} | {'Sim':<5} | {'Best k':>6} | {'Delay (s)':>9} | "
        f"{'TickSwReq%':>10} | {'5sEqSw%':>7} | {'Chg/ep':>6} | {'MaxGreen(s)':>11}"
    )
    print(h_hdr)
    print("-" * len(h_hdr))
    for sc in SCENARIOS:
        r_k, s_k = best_k[sc]
        for sim_name, k_val, runs in [
            ("Rust", r_k, test_results[sc]["heuristic"]["rust"]),
            ("SUMO", s_k, test_results[sc]["heuristic"]["sumo"]),
        ]:
            mean_d = float(np.mean([r["avg_delay"] for r in runs]))
            tick_sw = 100.0 * float(np.mean([r["switch_frac"] for r in runs]))
            mean_chg = float(np.mean([r["phase_changes"] for r in runs]))
            eq5_sw = 100.0 * (mean_chg / 720.0)
            mean_maxg = float(np.mean([r["longest_green_s"] for r in runs]))
            print(
                f"{sc:<10} | {sim_name:<5} | {k_val:6d} | {mean_d:8.2f}s | "
                f"{tick_sw:9.2f}% | {eq5_sw:6.1f}% | {mean_chg:6.1f} | {mean_maxg:10.1f}s"
            )

    record_stage_timing("compare_sims.py", "test_and_regret_eval", time.monotonic() - stage_t0)
    record_stage_timing("compare_sims.py", "total", time.monotonic() - total_t0)
    print(f"\nSaved {docs_dir / 'sim_agreement.png'}")
    print(f"Saved {docs_dir / 'green_sweep_agreement.png'}")
    print(f"Saved {results_dir / 'rust_baselines.csv'} and {results_dir / 'sumo_baselines.csv'}")


if __name__ == "__main__":
    main()
