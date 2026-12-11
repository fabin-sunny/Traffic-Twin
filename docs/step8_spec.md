# Step 8 Specification: SUMO v2 Observation, Policy & Rust Alignment

## 1. Version-2 Observation Vector (21 Values)

All 21 values are `float32` in `[0.0, 1.0]` (`KaladyJunctionEnv._get_obs`, `training/sumo/junction_env.py:362-434`). Arm order `i = 0..3` is `kalady_malayattoor_road_ne` (183.772 m, phase 1), `mc_road_se` (250.0 m, phase 0), `aluva_kalady_road_sw` (236.947 m, phase 1), `mc_road_nw` (250.0 m, phase 0) (`junction_meta.json:18-47`).

| Idx | Feature | Formula | Norm Constant (Source) | Clip / Units | SUMO Quantity |
|---|---|---|---|---|---|
| 0..3 | `norm_queues[i]` | `queues[i] / arm_capacities[i]` | `lane_len[i] / (4.5 + 2.0)` (`junction_env.py:185-189`) | `min(1.0, x)`, ratio | Count on `edge_id` with `speed < 0.5 m/s` (`metrics_sumo.py:100`, `junction_meta.json:14`) |
| 4..7 | `norm_near_100m[i]` | `near_100m[i] / arm_100m_caps[i]` | `min(100.0, lane_len[i]) / 6.5` (`junction_env.py:22,190-192`) | `min(1.0, x)`, ratio | Count on `edge_id_0` with `(lane_len - getLanePosition) <= 100.0 m` (`junction_env.py:368-375`) |
| 8..11 | `norm_first_wait[i]` | `lead_waits[i] / 120.0` | `FIRST_CAR_WAIT_SCALE_S = 120.0` (`junction_env.py:23,389`) | `min(1.0, x)`, 120 s | `halted_waits[lead_vid]` for max-`getLanePosition` car; `+0.1 s` while `speed < 0.1 m/s`, reset if `>= 0.1` (`metrics_sumo.py:104-110`) |
| 12..15 | `norm_backlog[i]` | `log1p(len(pending_queue[i])) / log1p(300.0)` | `BACKLOG_OBS_SCALE_V2 = 300.0` (`junction_env.py:26,408-411`) | `min(1.0, x)`, log-count | Length of Python FIFO `pending_queue[i]` blocked at entry (`junction_env.py:239-258`) |
| 16..17 | `phase_one_hot` | `[1, 0]` if `active_phase == 0` else `[0, 1]` | None (`junction_env.py:391`) | `{0.0, 1.0}` | Active phase (`0` or `1`); stays on outgoing phase throughout yellow & all-red |
| 18 | `norm_time` | `time_in_state / 300.0` | `TIME_IN_PHASE_SCALE_V2_S = 300.0` (`junction_env.py:27,412`) | `min(1.0, x)`, 300 s | `time_in_state` (resets to `0.0` on Green->Yellow, Yellow->AllRed, AllRed->Green) |
| 19 | `in_clearance` | `1.0` if `signal_mode in ("yellow", "all_red")` else `0.0` | None (`junction_env.py:413`) | `{0.0, 1.0}` | Binary flag: `1.0` during yellow and all-red, `0.0` during green |
| 20 | `clearance_progress` | `elapsed_clearance / (yellow_dur + all_red_dur)` if `in_clearance` else `0.0` | `3.0 + 2.0 = 5.0 s` (`junction_meta.json:11-12`, `junction_env.py:414-425`) | `[0.0, 1.0]`, ratio | `time_in_state / 5.0` in yellow; `(3.0 + time_in_state) / 5.0` in all-red; `0.0` in green |

## 2. Agent-Step Semantics

- **Decision cadence & action space**: Agent acts once every `agent_step_seconds = 5.0 s` (`50` substeps of `dt = 0.1 s`, `junction_env.py:81,488`). `action_space = Discrete(2)`: `0 = keep` active phase, `1 = switch` request (`junction_env.py:92,484`).
- **Switch holding within 5 s**: `switch_pending = (action == 1)` is passed to `step_substep(switch_pending)` across the 50 substeps (`junction_env.py:484-491`). Once `_maybe_start_yellow` accepts it (`accepted == True`), `switch_pending` is cleared to `False` so at most one transition starts per 5 s step.
- **Safety gating (min green, yellow, all-red)**: `_maybe_start_yellow` (`junction_env.py:286-297`) accepts only when `signal_mode == "green"` and `time_in_state + 1e-6 >= 7.0 s` (`min_green_duration`).
  - If `action == 1` arrives before 7.0 s of green, `switch_pending` stays `True` and triggers Yellow on the exact substep `time_in_state` reaches `7.0 s`.
  - If `action == 1` arrives during `yellow` or `all_red`, it is ignored while in clearance; when `all_red` expires (`_finish_expired_clearance`, `junction_env.py:301-311`), `active_phase` flips and `time_in_state` resets to `0.0`, so `min_green_duration` blocks switching for any remaining substeps.

## 3. Policy Network Architecture & Deterministic Rule

Loaded from `models/v2_s0_stage2.zip` (`ActorCriticPolicy`, SB3 PPO):
- **Spaces**: `observation_space = Box(0.0, 1.0, (21,), float32)`, `action_space = Discrete(2)`.
- **Features extractor**: `FlattenExtractor(Flatten(start_dim=1, end_dim=-1))`, `share_features_extractor=True`, `ortho_init=True`.
- **Policy network (`mlp_extractor.policy_net`)**: `Linear(21, 64, bias=True) -> Tanh() -> Linear(64, 64, bias=True) -> Tanh()`.
- **Value network (`mlp_extractor.value_net`)**: `Linear(21, 64, bias=True) -> Tanh() -> Linear(64, 64, bias=True) -> Tanh()`.
- **Heads**: `action_net = Linear(64, 2, bias=True)` (2 logits); `value_net = Linear(64, 1, bias=True)`.
- **Normalization**: None stored (`VecNormalize` is not used; archive contains only `data`, `policy.pth`, `policy.optimizer.pth`, `pytorch_variables.pth`, `_stable_baselines3_version`, `system_info.txt`).
- **Deterministic rule (`evaluate.py:115`)**: `model.predict(sub_obs, deterministic=True)`, taking `argmax` over the 2 `action_net` logits.

## 4. Rust `World` Feature Coverage (`sim-core/src/*.rs`)

- **`norm_queues[0..3]`**: **Partially exposed** — `World::step` computes `self.sims[i].halting_count(HALTING_SPEED_MPS)` (`0.5 m/s`, `world.rs:252`, `metrics.rs:4`), and `stop_lines` stores arm lengths (`world.rs:71`), but no public getter exposes per-arm counts/capacities outside `Controller::decide`.
- **`norm_near_100m[0..3]`**: **Missing** — must add per-arm count of `car` in `sim.cars` with `(road_length - car.position) <= 100.0` and divide by `min(100.0, road_length) / 6.5`.
- **`norm_first_wait[0..3]`**: **Missing** — `Car` (`car.rs:9-17`) tracks `delay` (`speed < 5.0 m/s` post-warmup), not continuous halted wait (`speed < 0.1 m/s`, resetting when moving). Must add `halted_wait: f64` to `Car`, update in `Simulation::step`, and read `cars[0]` (frontmost after descending sort).
- **`norm_backlog[0..3]`**: **Exposed per arm** via `world.sim(i).pending_len()` (`world.rs:149`, `sim.rs:64`).
- **`phase_one_hot`, `norm_time`, `in_clearance`, `clearance_progress`**: **Partially exposed** — `World::phase_state()` (`world.rs:92`) gives `Green(p) | Yellow(p) | AllRed`, and `SignalTiming` defines `3.0 s` yellow / `2.0 s` all-red (`signal.rs:4-6`), but `time_in_state` (`world.rs:25`) is private and needs a getter (plus `active_phase` during `AllRed`, since `Phase::AllRed` does not carry the outgoing phase index).

## 5. SUMO vs. Rust `World` Differences Affecting a Learned Policy

- **Decision & timing interface**: `KaladyJunctionEnv` steps at 5.0 s intervals and holds `switch_pending`; Rust `World::step` queries `Controller::decide` every `0.1 s` during `Green` only (`world.rs:170-177`). A 5 s wrapper in Rust must mimic `switch_pending` over 50 ticks.
- **Yellow & junction physics**: Rust uses an explicit `mark_yellow_committed` rule (`v^2 / (2b) > dist_to_line`, `sim.rs:141-147`) and discharges cars instantaneously at `road_length` (`sim.rs:258`). SUMO simulates internal `:center_*_0` via-lanes inside the intersection box with SUMO's native IDM/junction behavior.
- **Arrival sampling & spawn speed**: Both use the same scenario rates (`scenario.rs:54-83`), but SUMO samples `poisson((rate/3600)*0.1)` (`junction_env.py:239`, allowing `>1` arrival/tick) and inserts at `departSpeed="max"` (`junction_env.py:268`), whereas Rust uses Bernoulli `next_f64() < (rate*dt).clamp(0,1)` (`sim.rs:186-187`, max 1/tick) and spawns at `sqrt(2*b*(clearance - s0))` (`sim.rs:203-205`).
- **Halted-wait & geometry details**: SUMO's `halted_waits` (`speed < 0.1 m/s`) accumulates during the 300 s warmup too (`metrics_sumo.py:104-110`), and SUMO's arm 2 length is `236.947 m` (`junction_meta.json:37`) vs Rust's `236.9 m` (`world.rs:14`).
