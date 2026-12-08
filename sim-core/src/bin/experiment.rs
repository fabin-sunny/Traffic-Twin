// Native experiment binary supporting 1D/2D sweeps, Webster/heuristic evaluation, saturation flow measurement, and baseline CSV output.

use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use sim_core::metrics::{MetricsSummary, DEFAULT_WARMUP_SECONDS};
use sim_core::scenario::Scenario;
use sim_core::signal::{Controller, FixedTimeController, QueueHeuristicController, SignalTiming};
use sim_core::sim::{Simulation, FIXED_DT};
use sim_core::world::{World, KALADY_ARM_LENGTHS, KALADY_ARM_PHASES};

const TOTAL_SIM_SECONDS: f64 = 3600.0;
const NUM_SEEDS: u64 = 20;

/// Full per-run output including summary metrics, conservation counts, and signal-switching diagnostics.
struct EpisodeResult {
    summary: MetricsSummary,
    generated: usize,
    inserted: usize,
    discharged: usize,
    switch_frac: f64,
    phase_changes: usize,
    longest_green_s: f64,
}

// Runs one full 3,600 s simulation with any plug-in Controller for a given scenario and seed.
// Returns final summary metrics (including unfinished vehicles) plus conservation and switching stats.
fn run_with_controller(
    scenario: Scenario,
    controller: Box<dyn Controller>,
    seed: u64,
) -> EpisodeResult {
    let mut world = World::with_options(
        seed,
        KALADY_ARM_LENGTHS,
        KALADY_ARM_PHASES,
        controller,
        scenario,
        SignalTiming::default(),
        DEFAULT_WARMUP_SECONDS,
    );

    let total_steps = (TOTAL_SIM_SECONDS / FIXED_DT).round() as usize;
    for _ in 0..total_steps {
        world.step();
    }
    EpisodeResult {
        summary: world.final_summary(),
        generated: world.total_generated(),
        inserted: world.total_inserted(),
        discharged: world.total_discharged(),
        switch_frac: world.switch_frac(),
        phase_changes: world.phase_changes(),
        longest_green_s: world.longest_green_s(),
    }
}

// Parses a scenario name string ("balanced", "asymmetric", "shifting", or "overload") into Scenario.
// Used across CLI subcommands when compare_sims.py invokes this binary.
fn parse_scenario(name: &str) -> Scenario {
    match name.trim().to_lowercase().as_str() {
        "balanced" => Scenario::Balanced,
        "asymmetric" => Scenario::Asymmetric,
        "shifting" => Scenario::Shifting,
        "overload" => Scenario::Overload,
        other => panic!(
            "Unknown scenario '{other}' (expected balanced, asymmetric, shifting, or overload)"
        ),
    }
}

// Writes a symmetric 15-60 s fixed-green baseline sweep across all scenarios to `out_path`.
// Keeps results/baseline.csv up to date with vehicles_served, end_backlog, and full-delay metrics.
fn write_1d_sweep_csv(start_seed: u64, num_seeds: u64, out_path: &Path) {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("Failed to create results directory");
    }

    let file = File::create(out_path).expect("Failed to create output CSV");
    let mut writer = BufWriter::new(file);
    writeln!(
        writer,
        "scenario,green_seconds,seed,avg_delay,avg_queue,max_queue,vehicles_served,end_backlog,generated,inserted,discharged"
    )
    .expect("Failed to write CSV header");

    let mut run_count = 0usize;
    for scenario in Scenario::all() {
        for green_sec in (15..=60).step_by(5) {
            for seed_offset in 0..num_seeds {
                let seed = start_seed + seed_offset;
                let res = run_with_controller(
                    scenario,
                    Box::new(FixedTimeController::new(green_sec as f64, 2)),
                    seed,
                );
                writeln!(
                    writer,
                    "{},{},{},{:.4},{:.4},{},{},{},{},{},{}",
                    scenario.as_str(),
                    green_sec,
                    seed,
                    res.summary.avg_delay,
                    res.summary.avg_queue,
                    res.summary.max_queue,
                    res.summary.vehicles_served,
                    res.summary.end_backlog,
                    res.generated,
                    res.inserted,
                    res.discharged
                )
                .expect("Failed to write CSV row");
                run_count += 1;
            }
        }
    }

    writer.flush().expect("Failed to flush CSV writer");
    println!(
        "Completed {run_count} baseline runs ({TOTAL_SIM_SECONDS:.0} s each, warmup {DEFAULT_WARMUP_SECONDS:.0} s) -> {}",
        out_path.display()
    );
}

// Runs the two-parameter (green_A, green_B) sweep in parallel across CPU threads and writes CSV.
// Uses g_a up to 320 s for overload, 200 s for shifting, 120 s for balanced/asymmetric; g_b in 10..=120 s.
fn write_2d_sweep_csv(start_seed: u64, num_seeds: u64, include_overload: bool, out_path: &Path) {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("Failed to create output directory");
    }

    let scenarios: Vec<Scenario> = if include_overload {
        Scenario::all().to_vec()
    } else {
        Scenario::primary_all().to_vec()
    };

    let mut tasks: Vec<(Scenario, u32, u32, u64)> = Vec::new();
    for scenario in scenarios {
        let max_ga = match scenario {
            Scenario::Overload => 320,
            Scenario::Shifting => 200,
            Scenario::Balanced | Scenario::Asymmetric => 120,
        };
        for green_a in (10..=max_ga).step_by(10) {
            for green_b in (10..=120).step_by(10) {
                for seed_offset in 0..num_seeds {
                    tasks.push((scenario, green_a, green_b, start_seed + seed_offset));
                }
            }
        }
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .max(1);
    let chunk_size = tasks.len().div_ceil(workers);
    let chunk_results: Vec<Vec<(Scenario, u32, u32, u64, EpisodeResult)>> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = tasks
                .chunks(chunk_size)
                .map(|chunk| {
                    scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|&(scenario, green_a, green_b, seed)| {
                                let res = run_with_controller(
                                    scenario,
                                    Box::new(FixedTimeController::with_greens(
                                        green_a as f64,
                                        green_b as f64,
                                    )),
                                    seed,
                                );
                                (scenario, green_a, green_b, seed, res)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("Sweep worker thread panicked"))
                .collect()
        });

    let file = File::create(out_path).expect("Failed to create 2D sweep CSV");
    let mut writer = BufWriter::new(file);
    writeln!(
        writer,
        "scenario,green_a,green_b,seed,avg_delay,avg_queue,max_queue,vehicles_served,end_backlog,generated,inserted,discharged"
    )
    .expect("Failed to write CSV header");

    let mut run_count = 0usize;
    for chunk in chunk_results {
        for (scenario, green_a, green_b, seed, res) in chunk {
            writeln!(
                writer,
                "{},{},{},{},{:.4},{:.4},{},{},{},{},{},{}",
                scenario.as_str(),
                green_a,
                green_b,
                seed,
                res.summary.avg_delay,
                res.summary.avg_queue,
                res.summary.max_queue,
                res.summary.vehicles_served,
                res.summary.end_backlog,
                res.generated,
                res.inserted,
                res.discharged
            )
            .expect("Failed to write CSV row");
            run_count += 1;
        }
    }

    writer.flush().expect("Failed to flush CSV writer");
    println!(
        "Completed {run_count} 2D sweep runs ({TOTAL_SIM_SECONDS:.0} s each) -> {}",
        out_path.display()
    );
}

// Evaluates a fixed (green_a, green_b) pair or queue heuristic (k) across `num_seeds` and prints CSV lines.
// Called by compare_sims.py for fast test-seed and heuristic evaluation in Rust.
fn eval_batch(
    scenario: Scenario,
    mode: &str,
    param_a: f64,
    param_b: f64,
    start_seed: u64,
    num_seeds: u64,
) {
    println!("scenario,mode,param_a,param_b,seed,avg_delay,avg_queue,max_queue,vehicles_served,end_backlog,generated,inserted,discharged,switch_frac,phase_changes,longest_green_s");
    for offset in 0..num_seeds {
        let seed = start_seed + offset;
        let controller: Box<dyn Controller> = match mode {
            "fixed" => Box::new(FixedTimeController::with_greens(param_a, param_b)),
            "heuristic" => Box::new(QueueHeuristicController::new(
                param_a.round() as isize,
                KALADY_ARM_PHASES,
            )),
            other => panic!("Unknown mode '{other}' (expected fixed or heuristic)"),
        };
        let res = run_with_controller(scenario, controller, seed);
        println!(
            "{},{},{:.2},{:.2},{},{:.4},{:.4},{},{},{},{},{},{},{:.4},{},{:.2}",
            scenario.as_str(),
            mode,
            param_a,
            param_b,
            seed,
            res.summary.avg_delay,
            res.summary.avg_queue,
            res.summary.max_queue,
            res.summary.vehicles_served,
            res.summary.end_backlog,
            res.generated,
            res.inserted,
            res.discharged,
            res.switch_frac,
            res.phase_changes,
            res.longest_green_s
        );
    }
}

// Dispatches --sat-flow, --sweep-2d, --eval-batch, --single, or the default baseline.csv sweep.
// Runs natively in Rust without WASM so thousands of full-hour simulations finish in seconds.
fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("--sat-flow") => {
            let sat = Simulation::measure_saturation_flow(250.0);
            println!("{sat:.4}");
        }
        Some("--sweep-2d") => {
            let start_seed: u64 = args[2].parse().expect("Invalid start_seed");
            let num_seeds: u64 = args[3].parse().expect("Invalid num_seeds");
            let include_overload: bool = args
                .get(4)
                .map(|s| s == "true" || s == "1")
                .unwrap_or(false);
            let out_csv = Path::new(&args[5]);
            write_2d_sweep_csv(start_seed, num_seeds, include_overload, out_csv);
        }
        Some("--eval-batch") => {
            let scenario = parse_scenario(&args[2]);
            let mode = &args[3];
            let param_a: f64 = args[4].parse().expect("Invalid param_a");
            let param_b: f64 = args[5].parse().expect("Invalid param_b");
            let start_seed: u64 = args[6].parse().expect("Invalid start_seed");
            let num_seeds: u64 = args[7].parse().expect("Invalid num_seeds");
            eval_batch(scenario, mode, param_a, param_b, start_seed, num_seeds);
        }
        Some("--single") => {
            let scenario = parse_scenario(&args[2]);
            let green_a: f64 = args[3].parse().expect("Invalid green_a");
            let green_b: f64 = args[4].parse().expect("Invalid green_b");
            let seed: u64 = args[5].parse().expect("Invalid seed");
            let res = run_with_controller(
                scenario,
                Box::new(FixedTimeController::with_greens(green_a, green_b)),
                seed,
            );
            println!(
                "{},{:.2},{:.2},{},{:.4},{:.4},{},{},{},{},{},{}",
                scenario.as_str(),
                green_a,
                green_b,
                seed,
                res.summary.avg_delay,
                res.summary.avg_queue,
                res.summary.max_queue,
                res.summary.vehicles_served,
                res.summary.end_backlog,
                res.generated,
                res.inserted,
                res.discharged
            );
        }
        _ => {
            let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .expect("sim-core must sit inside the repository root");
            let out_path = repo_root.join("results").join("baseline.csv");
            write_1d_sweep_csv(1, NUM_SEEDS, &out_path);
        }
    }
}
