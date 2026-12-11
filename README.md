# Kochi Twin · Kalady Junction

**Release 1.0** compares a learned traffic signal with tuned fixed timers at a four-arm junction in the Kochi region of Kerala, India. A controller trained in Eclipse SUMO runs in a Rust/WebAssembly simulator entirely in the browser. The junction geometry comes from OpenStreetMap. All arrivals are synthetic. The experiments ask whether a policy can reduce average delay, how long the worst-served driver waits, and whether the result carries over to a second simulator.

[Open the live simulator](https://traffic-twin.fabinsunny.workers.dev/) · [Quick start](#quick-start) · [About and methodology](web/about.html) · [Full results](docs/RESULTS.md) · [Learning log](docs/LEARNING_LOG.md) · [Changelog](CHANGELOG.md)

![Kochi Twin in dark mode showing left-hand traffic at Kalady Junction, the approach signals and the controller comparison](docs/junction-view.png)

*Browser capture from a single run. The tables below summarize independent runs on reserved traffic seeds.*

**TODO** — Add a walkthrough video.

## Contents

- [Key results](#key-results)
- [Features](#features) and [architecture](#architecture)
- [Technology and repository layout](#technology-and-repository-layout)
- [Quick start](#quick-start) and [Cloudflare Pages](#cloudflare-pages)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Methodology](#methodology) and [limitations](#limitations)
- [Release 2.0](#release-20)
- [License](#license), [credits](#credits), [acknowledgements](#acknowledgements) and [author](#author)

## Key results

Each table reports **mean delay in seconds per vehicle**. Lower is better. Each policy ran on 40 traffic seeds per scenario. The PPO column averages training seeds s0, s100 and s200. A win means the paired 95% confidence interval for policy delay minus the simulator’s tuned fixed delay lies entirely below zero.

### SUMO · reserved seeds 300000–300039

| Demand | PPO | Tuned fixed | 5 s heuristic | Wins vs fixed |
| --- | ---: | ---: | ---: | ---: |
| Balanced | 16.78 | 20.58 | 23.10 | 3/3 |
| Asymmetric | 17.53 | 22.37 | 24.50 | 3/3 |
| Shifting | 17.74 | 123.26 | 24.58 | 3/3 |
| Overload | 161.56 | 110.21 | 157.57 | 0/3 |

[SUMO report](results/final_report_final_stage2.txt) · [Individual runs](results/final_report_final_stage2.csv) · [Chart](docs/final_final_stage2.png)

### Rust transfer · reserved seeds 500000–500039

| Demand | PPO | Rust-tuned fixed | 5 s heuristic | Wins vs fixed |
| --- | ---: | ---: | ---: | ---: |
| Balanced | 12.66 | 17.59 | 19.16 | 3/3 |
| Asymmetric | 13.71 | 18.04 | 18.44 | 3/3 |
| Shifting | 13.95 | 97.16 | 18.71 | 3/3 |
| Overload | 87.43 | 69.77 | 74.40 | 1/3 |

[Rust report](results/transfer_report_final.txt) · [Individual runs](results/transfer_report_final.csv) · [Chart](docs/transfer_final.png)

**Changing demand.** All three policies beat all five baselines in balanced, asymmetric and shifting demand in both simulators. Under shifting demand in SUMO, the gap narrows substantially when comparing PPO with the adaptive queue heuristic instead of the fixed timer.

**Overload.** SUMO delays for s0, s100 and s200 were **118.50, 253.96 and 112.21 s**. All exceeded the tuned fixed timer. In Rust they were **78.32, 117.52 and 66.46 s**. Only s200 beat the Rust-tuned timer. The s100 run failed under heavy demand.

**Waiting-time trade-off.** In SUMO, PPO raised mean episode maximum wait from **21.5 to 50.7 s** in balanced traffic and from **60.5 to 90.0 s** in asymmetric traffic. A lower average can conceal a longer wait on a quieter approach.

## Features

- Switch between the AI policy, fixed timer and synchronized split view. Both controllers receive identical arrivals for the same scenario and traffic seed.
- Change demand and training seed independently. Pause, replay or speed up the run and inspect the approach lights, queues, served vehicles, entry backlog and delay history.
- Explore left-hand traffic from street level, overhead, orbit or flyaround. The viewer supports light and dark themes and a 2D fallback.

![Street-level view in light mode, with the bilingual Kalady sign, a zebra crossing, signal heads and cars on MC Road](docs/street-view.png)

*The Rust model serves cars at the stop line. The viewer animates their onward crossing. Buildings and roadside details are illustrative.*

## Architecture

```mermaid
flowchart LR
  OSM[OpenStreetMap] --> Arms[Approach geometry]
  Arms --> SUMO[SUMO + Gymnasium]
  SUMO --> PPO[CPU training with PPO]
  PPO --> Select[Validation and checkpoint selection]
  Select --> Export[Exported actor weights]
  Export --> Rust[Rust and WebAssembly]
  Arms --> Rust
  Rust --> UI[Browser comparison]
  Select --> Eval[Reserved SUMO tests]
  Export --> Transfer[Reserved Rust transfer tests]
```

Proximal policy optimization (PPO) learns whether to hold the current phase or request a switch every 5 seconds. A separate signal state machine enforces a 7 s minimum green, 3 s yellow and 2 s all-red. The exported actor has two 64-unit hidden layers, 5,698 parameters and a 22.8 KB binary. The CPU runs used 1.5 million training steps per seed and took roughly two hours each.

The labels **v1 and v2** refer to observation design. The 21 inputs in v2 describe queues, nearby vehicles, lead-car waits, entry backlogs, the active phase, elapsed time and clearance progress. Training penalizes accumulated vehicle delay with an additional penalty for the longest wait. [Observation study](docs/RESULTS.md#observation-study)

## Technology and repository layout

| Directory | Role |
| --- | --- |
| [data](data/) | OpenStreetMap extract for Kalady Junction |
| [training](training/) | Python, OSMnx, road extraction and early experiments |
| [training/sumo](training/sumo/) | Eclipse SUMO, Gymnasium, Stable-Baselines3, PyTorch, selection and reporting |
| [models](models/) | Policy archives and checkpoint metadata |
| [sim-core](sim-core/) | Rust traffic model, native experiments and wasm-bindgen interface |
| [web](web/) | Vite, TypeScript, Three.js, static About page and browser assets |
| [results](results/) | Episode CSVs, paired comparisons, timing logs and manifests |
| [docs](docs/) | Figures, detailed result tables and project history |

## Quick start

Use the Node.js version in [`web/.node-version`](web/.node-version). The viewer builds from the policy-enabled WebAssembly package in [`web/vendor/sim-core`](web/vendor/sim-core/). This package is the browser build used in the simulator screenshots.

Run from the repository root.

```sh
cd web
npm ci
npm run build
npm run dev
```

Open the local URL printed by Vite. Choose **Split**, then switch demand to **Shifting**. Compare the two queues as the heavier flow moves between approaches. **About & methodology** opens the study description and original charts at `/about.html`. Both pages build into `web/dist`. Static hosting suffices.

To check the current Rust sources separately, use a different output directory. Those sources currently lack the policy API required by the viewer.

```sh
cd sim-core
rustup target add wasm32-unknown-unknown
cargo install wasm-pack
wasm-pack build --target web --out-dir /tmp/kochi-docs-wasm-check
cargo test --locked
```

The parity tests currently require missing Rust APIs and a missing test dependency. Once the matching source is available, `wasm-pack build --target web` from `sim-core` generates the normal `pkg` directory.

## Cloudflare Pages

Connect the repository in Cloudflare Pages and select the branch that contains these files. Use the following build settings.

| Setting | Value |
| --- | --- |
| Framework preset | None |
| Root directory (advanced) | `web` |
| Build command | `npm run build` |
| Build output directory | `dist` |

Pages installs the npm dependencies from the lockfile and reads the Node.js version from `web/.node-version`. The build includes the simulator, the About page and the bundled WASM runtime. Both pages are served from the same origin.

## Reproducing the experiments

The commands below describe the research workflow. Use an isolated research checkout for new runs because the scripts write models, tables and timing logs. The [published results](docs/RESULTS.md) can be inspected directly without running experiments.

### SUMO environment

Start at the repository root in a POSIX shell. Activating the environment puts SUMO and netconvert on the path.

```sh
python3 -m venv training/.venv
. training/.venv/bin/activate
python -m pip install -r training/requirements.txt
python training/sumo/build_network.py
python training/sumo/test_sumo.py
```

### Training and checkpoint selection

The training loop creates the intermediate checkpoints used by selection. The repository includes selected models. Full intermediate checkpoints are ignored by Git.

```sh
for seed in 0 100 200
do
  run_dir="training/sumo/runs/ppo_v2_1p5m_s${seed}"
  python training/sumo/train.py --algo ppo --obs-version 2 \
    --total-steps 1500000 --n-envs 3 --seed "$seed" \
    --val-freq 50000 --output-dir "$run_dir"
  python training/sumo/reselect_checkpoint.py --run-dir "$run_dir" \
    --out-name "v2_s${seed}_selected"
  python training/sumo/reselect_checkpoint.py --run-dir "$run_dir" \
    --stage2 --out-name "v2_s${seed}_stage2"
done
```

### Development evaluation and transfer

```sh
python training/sumo/final_report.py --model-set stage2 --seeds dev
```

The transfer study exported each selected actor and applied its weights in Rust without further training. Where the export script is present, the following command regenerates the policy binaries and parity fixtures.

```sh
for seed in 0 100 200
do
  python training/sumo/export_policy.py "models/v2_s${seed}_stage2.zip" "v2_s${seed}"
done
```

**Reproducibility gap.** This checkout has a local, untracked exporter and lacks the original Rust transfer runner. The available report script exposes SUMO evaluation only. **TODO** — Recover the matching policy-enabled source, exporter and transfer runner, then verify and publish the Rust transfer command. The [transfer manifest](results/transfer_manifest.json) records the policy checksums, frozen baselines and seed sets.

### Reserved evaluations

Both final evaluations were single-use. The historical SUMO invocation was `python training/sumo/final_report.py --model-set stage2 --seeds final --confirm-final`. Preserve the existing `final_eval.lock` and `transfer_eval.lock` files. The manifests are tracked in Git. The lock files are local to this checkout, so their absence in another clone does not make the final seeds fresh.

## Methodology

| Purpose | Seeds |
| --- | --- |
| Randomized training | Below 100000 |
| Development | 100000–100019 |
| Baseline tuning | SUMO 200000–200002 and Rust 200000–200019 for the fixed-time sweep |
| Checkpoint validation | 200000–200004, then 200100–200119 |
| Reserved SUMO evaluation | 300000–300039 |
| Reserved Rust evaluation | 500000–500039 |

Baselines were tuned separately and frozen before final testing. Within a simulator, paired comparisons use the same scenario and traffic seed. The two simulators use different reserved seeds. [SUMO manifest](results/final_manifest.json) · [Rust manifest](results/transfer_manifest.json)

- **Average delay** counts time below 5 m/s and time blocked at entry. It includes unfinished trips and pending arrivals. Published experiments ignore the first 300 seconds. The viewer starts counting immediately.
- **Maximum wait** records the longest continuous halt or pending entry in each episode. The results tables average these maxima.
- **Served** counts vehicles clearing their approach. **Backlog** counts arrivals still waiting to enter the network at the end.

## Limitations

- Synthetic demand has no calibration to measured Kochi traffic counts. Real-world performance remains unknown.
- Each approach has one straight-through lane. Free left turns are assumed to bypass the signal and are excluded from demand. Permissive right turns can block traffic while yielding to opposing vehicles. Excluding them likely overestimates capacity. Only two phases are modeled.
- SUMO and Rust both use the Intelligent Driver Model with matched parameters. This limits the diversity of behavior covered by the transfer study.
- Only three training seeds were tested. One failed under overload. Steady traffic exposed a trade-off between average delay and worst-case waiting.
- The second selection stage was added after viewing development results. It used validation seeds and chose the same checkpoints.

## Release 2.0

**Planned, not implemented**

- Model permissive right turns with a turn split and coordinate adjacent junctions.
- Test a wait-cap shield and alternative wait penalties.
- Train under heavier loads with more seeds and randomize driver-model parameters.
- Calibrate demand from observed traffic counts.
- Extend the existing 3D flyaround with a scripted cinematic camera tour.

## License

The project code is available under the [MIT License](LICENSE). Map data © OpenStreetMap contributors, licensed under the Open Database License (ODbL). Third-party components retain their respective licenses.

## Credits

OpenStreetMap contributors supplied the road data. Eclipse SUMO, Gymnasium, Stable-Baselines3 and PyTorch support the research workflow. Rust, wasm-bindgen, Three.js, TypeScript and Vite support the browser viewer.

## Acknowledgements

The project was developed with AI coding assistance. The [learning log](docs/LEARNING_LOG.md) preserves the original development narrative. The [results appendix](docs/RESULTS.md) links the source reports and individual runs for independent verification.

## Author

Developed and maintained by [fabin-sunny](https://github.com/fabin-sunny).

Contact [fabinsunny@gmail.com](mailto:fabinsunny@gmail.com).
