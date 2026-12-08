# Gymnasium environment KaladyJunctionEnv wrapping SUMO via TraCI/Libsumo with safety layer, FIFO demand backlog, and metrics.
from __future__ import annotations

from collections import deque
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Callable
import uuid

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from metrics_sumo import SumoMetricsCollector, SumoMetricsSummary

# Single-arm saturation flow measured in SUMO (permanent green, standing queue, t=10..130 s).
SUMO_SATURATION_FLOW_VPH: float = 1410.0
DEFAULT_REWARD_SCALE: float = 100.0
NEAR_STOP_METERS: float = 100.0
FIRST_CAR_WAIT_SCALE_S: float = 120.0
BACKLOG_OBS_SCALE: float = 50.0
TIME_IN_PHASE_SCALE_S: float = 120.0
BACKLOG_OBS_SCALE_V2: float = 300.0
TIME_IN_PHASE_SCALE_V2_S: float = 300.0
SUPPORTED_OBS_VERSIONS: tuple[int, ...] = (1, 2)


class KaladyJunctionEnv(gym.Env):
    """SUMO digital-twin Gymnasium environment for Kalady Junction (5 s agent steps, 0.1 s physics)."""

    metadata = {"render_modes": []}

    # Initializes network paths, signal safety timings, scenario demand mode, obs version (1 or 2), reward scaling, and Gym spaces.
    # Supports both libsumo (in-process C++) and labeled socket TraCI connections for parallel subprocesses.
    def __init__(
        self,
        scenario: str = "balanced",
        wait_penalty_weight: float = 0.1,
        reward_scale: float = DEFAULT_REWARD_SCALE,
        warmup_seconds: float = 300.0,
        episode_length_seconds: float = 3600.0,
        agent_step_seconds: float = 5.0,
        use_libsumo: bool = True,
        traci_label: str | None = None,
        gui: bool = False,
        obs_version: int = 1,
    ) -> None:
        super().__init__()
        if int(obs_version) not in SUPPORTED_OBS_VERSIONS:
            raise ValueError(f"Unsupported obs_version {obs_version}; expected one of {SUPPORTED_OBS_VERSIONS}.")
        self.obs_version = int(obs_version)
        self.sumo_dir = Path(__file__).resolve().parent
        self.net_path = self.sumo_dir / "junction.net.xml"
        self.vtype_path = self.sumo_dir / "car_vtype.rou.xml"
        self.meta = json.loads((self.sumo_dir / "junction_meta.json").read_text(encoding="utf-8"))

        self.params = self.meta["params"]
        self.dt: float = float(self.params["step_length"])
        self.yellow_duration: float = float(self.params["yellow_duration"])
        self.all_red_duration: float = float(self.params["all_red_duration"])
        self.min_green_duration: float = float(self.params["min_green_duration"])
        self.car_length: float = float(self.params["length"])
        self.min_gap: float = float(self.params["min_gap"])

        self.arms: list[dict[str, Any]] = self.meta["arms"]
        self.incoming_edges: list[str] = [arm["id"] for arm in self.arms]
        self.arm_phases: list[int] = [int(arm["phase"]) for arm in self.arms]
        self.phase_strings: dict[str, str] = self.meta["phase_strings"]

        self.scenario = scenario
        self.wait_penalty_weight = wait_penalty_weight
        self.reward_scale = float(reward_scale)
        if self.reward_scale <= 0.0:
            raise ValueError(f"reward_scale must be positive, got {reward_scale}")
        self.warmup_seconds = warmup_seconds
        self.episode_length_seconds = episode_length_seconds
        self.agent_step_seconds = agent_step_seconds
        self.substeps_per_step = int(round(agent_step_seconds / self.dt))
        self.use_libsumo = use_libsumo and not gui
        self.traci_label = traci_label or f"kalady_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self.gui = gui

        # Normalized observation: 19-dim for obs_version=1, 21-dim for obs_version=2 (with clearance flags).
        obs_dim = 19 if self.obs_version == 1 else 21
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        # Action: 0 = keep active phase, 1 = request switch to the other phase.
        self.action_space = spaces.Discrete(2)

        self._conn: Any = None
        self._started = False
        self.arm_lane_lengths: list[float] = [200.0] * 4
        self.arm_capacities: list[float] = [30.0] * 4
        self.arm_100m_caps: list[float] = [15.0] * 4
        self.pending_queue: list[deque[float]] = [deque() for _ in range(4)]
        self.randomized_rates_vph: list[float] = [500.0] * 4
        self.randomized_rates_after_vph: list[float] = [500.0] * 4
        self.randomized_shift_time: float | None = None
        self.total_generated: int = 0
        self.total_inserted: int = 0

        # Signal state machine state: ("green", phase) | ("yellow", phase) | ("all_red", -1).
        self.signal_mode: str = "green"
        self.active_phase: int = 0
        self.target_phase: int = 0
        self.time_in_state: float = 0.0
        self.sim_time: float = 0.0
        self.next_veh_num: int = 1
        self.last_delayed_total: int = 0
        self.last_max_wait_s: float = 0.0
        self.phase_changes: int = 0
        self.longest_green_s: float = 0.0
        self.tick_green_decisions: int = 0
        self.tick_switch_requests: int = 0

        self.metrics = SumoMetricsCollector(
            incoming_edges=self.incoming_edges,
            dt=self.dt,
            halting_speed=float(self.params["halting_speed"]),
            delay_speed=float(self.params["delay_speed"]),
            warmup_seconds=warmup_seconds,
        )

    # Imports and returns either libsumo (in-process C++) or traci (socket) module.
    # Using libsumo avoids TCP overhead; when disabled, labeled socket TraCI allows safe sharing.
    def _traci_module(self) -> Any:
        if self.use_libsumo:
            import libsumo

            return libsumo
        import traci

        return traci

    # Builds the SUMO command-line flags including --step-length 0.1 and IDM vType file.
    # Suppresses verbose step-log output so training and sweep prints remain clean.
    def _build_sumo_cmd(self) -> list[str]:
        bin_name = "sumo-gui" if self.gui else "sumo"
        sumo_bin = Path(sys.executable).parent / bin_name
        if not sumo_bin.exists():
            sumo_bin = Path(bin_name)
        return [
            str(sumo_bin),
            "--net-file",
            str(self.net_path),
            "--route-files",
            str(self.vtype_path),
            "--step-length",
            f"{self.dt}",
            "--no-warnings",
            "true",
            "--no-step-log",
            "true",
            "--time-to-teleport",
            "-1",
        ]

    # Starts or cleanly reloads the SUMO simulation and registers the four straight-through routes.
    # Queries actual lane lengths from SUMO so full-arm and 100 m observation scales stay exact.
    def _start_or_reload_sumo(self) -> None:
        traci_mod = self._traci_module()
        cmd = self._build_sumo_cmd()

        if self._started and self._conn is not None:
            self._conn.close()
            self._started = False

        if self.use_libsumo:
            traci_mod.start(cmd)
            self._conn = traci_mod
        else:
            traci_mod.start(cmd, label=self.traci_label)
            self._conn = traci_mod.getConnection(self.traci_label)
        self._started = True

        # Register the 4 straight-through routes (incoming edge -> outgoing edge).
        for idx, edge_id in enumerate(self.incoming_edges):
            self._conn.route.add(f"route_{idx}", [edge_id, f"out_{edge_id}"])

        # Compute full-lane and 100 m zone capacities from SUMO lane lengths and IDM spacing.
        spacing = self.car_length + self.min_gap
        self.arm_lane_lengths = [
            float(self._conn.lane.getLength(f"{edge_id}_0")) for edge_id in self.incoming_edges
        ]
        self.arm_capacities = [max(1.0, length / spacing) for length in self.arm_lane_lengths]
        self.arm_100m_caps = [
            max(1.0, min(NEAR_STOP_METERS, length) / spacing) for length in self.arm_lane_lengths
        ]

    # Samples random per-arm rates (veh/h) such that the critical flow ratio sum Y lies in [0.30, 1.00].
    # Ensures training episodes cover uncongested, balanced, asymmetric, and near-capacity regimes.
    def _sample_y_bounded_rates(self) -> list[float]:
        y_total = float(self.np_random.uniform(0.30, 1.00))
        frac_phase0 = float(self.np_random.uniform(0.20, 0.80))
        phase_y = [frac_phase0 * y_total, (1.0 - frac_phase0) * y_total]
        rates = [0.0] * 4
        for phase_id in (0, 1):
            phase_arms = [i for i, p in enumerate(self.arm_phases) if p == phase_id]
            crit_pos = int(self.np_random.integers(0, len(phase_arms)))
            crit_rate = phase_y[phase_id] * SUMO_SATURATION_FLOW_VPH
            for pos, arm_idx in enumerate(phase_arms):
                if pos == crit_pos:
                    rates[arm_idx] = crit_rate
                else:
                    rates[arm_idx] = crit_rate * float(self.np_random.uniform(0.4, 1.0))
        return rates

    # Computes per-arm arrival demand in veh/h at `sim_time` for the configured scenario.
    # Supports stationary modes plus randomized episodes with a 50% chance of mid-episode shift.
    def _demand_vph(self, sim_time: float) -> list[float]:
        if self.scenario == "balanced":
            return [450.0, 450.0, 450.0, 450.0]
        if self.scenario == "asymmetric":
            return [750.0 if p == 0 else 250.0 for p in self.arm_phases]
        if self.scenario == "shifting":
            heavy_phase = 0 if sim_time < (self.episode_length_seconds / 2.0) else 1
            return [750.0 if p == heavy_phase else 250.0 for p in self.arm_phases]
        if self.scenario == "overload":
            return [950.0 if p == 0 else 400.0 for p in self.arm_phases]
        if self.scenario == "randomized":
            if self.randomized_shift_time is not None and sim_time >= self.randomized_shift_time:
                return self.randomized_rates_after_vph
            return self.randomized_rates_vph
        raise ValueError(f"Unknown scenario: {self.scenario}")

    # Samples Poisson arrivals into FIFO deques and inserts queued vehicles when entry space is clear.
    # Tracks each arrival's generation timestamp so backlog waiting time is included in vehicle delay.
    def _insert_demand(self) -> None:
        rates_vph = self._demand_vph(self.sim_time)
        min_clearance = self.car_length + self.min_gap

        for arm_idx, edge_id in enumerate(self.incoming_edges):
            lam = (rates_vph[arm_idx] / 3600.0) * self.dt
            if lam > 0.0:
                arrivals = int(self.np_random.poisson(lam))
                for _ in range(arrivals):
                    self.pending_queue[arm_idx].append(self.sim_time)
                self.total_generated += arrivals

            if not self.pending_queue[arm_idx]:
                continue

            # Check entry clearance behind the rearmost vehicle on this incoming lane.
            lane_id = f"{edge_id}_0"
            veh_ids = self._conn.lane.getLastStepVehicleIDs(lane_id)
            if veh_ids:
                min_pos = min(float(self._conn.vehicle.getLanePosition(v)) for v in veh_ids)
                # LanePosition is front bumper from lane start; subtract car_length for rear bumper.
                entry_clear = (min_pos - self.car_length) >= min_clearance
            else:
                entry_clear = True

            if entry_clear:
                generated_at = self.pending_queue[arm_idx].popleft()
                backlog_delay = max(0.0, self.sim_time - max(generated_at, self.warmup_seconds))
                veh_id = f"car_{self.next_veh_num}"
                self.next_veh_num += 1
                self._conn.vehicle.add(
                    vehID=veh_id,
                    routeID=f"route_{arm_idx}",
                    typeID="car",
                    depart="now",
                    departPos="0",
                    departSpeed="max",
                )
                self.metrics.register_inserted(veh_id, backlog_delay)
                self.total_inserted += 1

    # Applies the current signal state string to SUMO's central traffic light via TraCI.
    # Uses the verified getControlledLinks phase strings so the right approaches turn green/yellow/red.
    def _apply_signal_to_sumo(self) -> None:
        if self.signal_mode == "green":
            state_str = self.phase_strings[f"green_{self.active_phase}"]
        elif self.signal_mode == "yellow":
            state_str = self.phase_strings[f"yellow_{self.active_phase}"]
        else:
            state_str = self.phase_strings["all_red"]
        self._conn.trafficlight.setRedYellowGreenState("center", state_str)

    # Accepts a switch request into Yellow if in Green and 7 s minimum green has elapsed.
    # Returns True if the switch was accepted on this tick.
    def _maybe_start_yellow(self, switch_requested: bool) -> bool:
        if (
            self.signal_mode == "green"
            and switch_requested
            and (self.time_in_state + 1e-6) >= self.min_green_duration
        ):
            self.target_phase = 1 - self.active_phase
            self.signal_mode = "yellow"
            self.time_in_state = 0.0
            self._apply_signal_to_sumo()
            return True
        return False

    # Advances expired Yellow -> AllRed or AllRed -> Green transitions right after a 0.1 s tick completes.
    # Completing expired clearances at tick end keeps 5 s agent-step observations truthful on phase flips.
    def _finish_expired_clearance(self) -> None:
        if self.signal_mode == "yellow" and (self.time_in_state + 1e-6) >= self.yellow_duration:
            self.signal_mode = "all_red"
            self.time_in_state = 0.0
            self._apply_signal_to_sumo()
        elif self.signal_mode == "all_red" and (self.time_in_state + 1e-6) >= self.all_red_duration:
            self.active_phase = self.target_phase
            self.signal_mode = "green"
            self.time_in_state = 0.0
            self.phase_changes += 1
            self._apply_signal_to_sumo()

    # Executes a single 0.1 s SUMO sub-step: safety layer update, Poisson arrivals, simulationStep, metrics.
    # Returns (switch_accepted, delayed_cars_lt5_plus_backlog, max_wait_s) for exact 5 s reward accumulation.
    def step_substep(
        self, switch_requested: bool, collect_wait_penalty: bool = True
    ) -> tuple[bool, int, float]:
        accepted = self._maybe_start_yellow(switch_requested)
        self._insert_demand()
        self._conn.simulationStep()

        self.sim_time += self.dt
        self.time_in_state += self.dt
        if self.signal_mode == "green" and self.time_in_state > self.longest_green_s:
            self.longest_green_s = self.time_in_state
        self._finish_expired_clearance()
        backlog_max_wait = 0.0
        for q in self.pending_queue:
            if q:
                wait_q = max(0.0, self.sim_time - q[0])
                if wait_q > backlog_max_wait:
                    backlog_max_wait = wait_q

        _, delayed_lt5, max_wait_s = self.metrics.record_step(
            self._conn,
            self.sim_time,
            collect_wait_penalty=collect_wait_penalty,
            backlog_max_wait=backlog_max_wait,
        )
        delayed_with_backlog = delayed_lt5 + self.backlog_len()
        self.last_delayed_total = delayed_with_backlog
        self.last_max_wait_s = max_wait_s
        return accepted, delayed_with_backlog, max_wait_s

    # Returns the total number of generated vehicles still waiting in entry backlogs across all arms.
    # Used for reporting final backlog size and asserting exact vehicle conservation.
    def backlog_len(self) -> int:
        return sum(len(q) for q in self.pending_queue)

    # Returns the total number of vehicles currently on the four incoming approach edges.
    # Used alongside backlog_len() and metrics.total_discharged for conservation verification.
    def on_road_count(self) -> int:
        return self.metrics.on_road_count()

    # Returns post-warmup summary metrics including unfinished on-road and backlog vehicles.
    # Ensures jammed runs do not under-report delay by omitting stranded vehicles.
    def final_summary(self) -> SumoMetricsSummary:
        return self.metrics.summary_with_unfinished(self.sim_time, self.pending_queue)

    # Builds the normalized observation vector (19-dim for obs_version=1, 21-dim for obs_version=2).
    # Keeps obs_version=1 bit-identical; v2 widens timer/backlog scales and adds in_clearance + clearance_progress.
    def _get_obs(self) -> np.ndarray:
        queues = self.metrics.last_halting_per_arm
        near_100m = [0] * 4
        lead_waits = [0.0] * 4
        for arm_idx, edge_id in enumerate(self.incoming_edges):
            lane_len = self.arm_lane_lengths[arm_idx]
            veh_ids = self._conn.lane.getLastStepVehicleIDs(f"{edge_id}_0")
            if veh_ids:
                best_pos = -1.0
                lead_vid = ""
                for vid in veh_ids:
                    pos = float(self._conn.vehicle.getLanePosition(vid))
                    if (lane_len - pos) <= NEAR_STOP_METERS:
                        near_100m[arm_idx] += 1
                    if pos > best_pos:
                        best_pos = pos
                        lead_vid = vid
                if lead_vid:
                    lead_waits[arm_idx] = self.metrics.halted_waits.get(lead_vid, 0.0)

        norm_queues = [
            min(1.0, float(queues[i]) / self.arm_capacities[i]) for i in range(4)
        ]
        norm_near_100m = [
            min(1.0, float(near_100m[i]) / self.arm_100m_caps[i]) for i in range(4)
        ]
        norm_first_wait = [
            min(1.0, lead_waits[i] / FIRST_CAR_WAIT_SCALE_S) for i in range(4)
        ]
        phase_one_hot = [1.0, 0.0] if self.active_phase == 0 else [0.0, 1.0]

        if self.obs_version == 1:
            norm_backlog = [
                min(1.0, float(len(self.pending_queue[i])) / BACKLOG_OBS_SCALE) for i in range(4)
            ]
            norm_time = min(1.0, self.time_in_state / TIME_IN_PHASE_SCALE_S)
            return np.array(
                norm_queues
                + norm_near_100m
                + norm_first_wait
                + norm_backlog
                + phase_one_hot
                + [norm_time],
                dtype=np.float32,
            )

        log_denom = math.log1p(BACKLOG_OBS_SCALE_V2)
        norm_backlog = [
            min(1.0, math.log1p(float(len(self.pending_queue[i]))) / log_denom) for i in range(4)
        ]
        norm_time = min(1.0, self.time_in_state / TIME_IN_PHASE_SCALE_V2_S)
        in_clearance = 1.0 if self.signal_mode in ("yellow", "all_red") else 0.0
        if self.signal_mode == "yellow":
            elapsed_clearance = self.time_in_state
        elif self.signal_mode == "all_red":
            elapsed_clearance = self.yellow_duration + self.time_in_state
        else:
            elapsed_clearance = 0.0
        total_clearance = max(1e-6, self.yellow_duration + self.all_red_duration)
        clearance_progress = (
            min(1.0, max(0.0, elapsed_clearance / total_clearance))
            if in_clearance > 0.0
            else 0.0
        )
        return np.array(
            norm_queues
            + norm_near_100m
            + norm_first_wait
            + norm_backlog
            + phase_one_hot
            + [norm_time, in_clearance, clearance_progress],
            dtype=np.float32,
        )

    # Resets the SUMO episode, seeds the RNG, initializes phase 0 Green, and returns initial observation.
    # For randomized scenario mode, samples Y in [0.30, 1.00] with a 50% chance of a mid-episode demand shift.
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if options and "scenario" in options:
            self.scenario = str(options["scenario"])
        self._start_or_reload_sumo()

        self.pending_queue = [deque() for _ in range(4)]
        self.total_generated = 0
        self.total_inserted = 0
        self.randomized_shift_time = None
        if self.scenario == "randomized":
            self.randomized_rates_vph = self._sample_y_bounded_rates()
            if float(self.np_random.random()) < 0.5:
                self.randomized_shift_time = float(
                    self.np_random.uniform(0.25, 0.75) * self.episode_length_seconds
                )
                self.randomized_rates_after_vph = self._sample_y_bounded_rates()

        self.signal_mode = "green"
        self.active_phase = 0
        self.target_phase = 0
        self.time_in_state = 0.0
        self.sim_time = 0.0
        self.next_veh_num = 1
        self.last_delayed_total = 0
        self.last_max_wait_s = 0.0
        self.phase_changes = 0
        self.longest_green_s = 0.0
        self.metrics.reset()

        self._apply_signal_to_sumo()
        return self._get_obs(), {}

    # Advances the environment by one 5.0 s agent step (50 x 0.1 s SUMO sub-steps).
    # Reward = -((delayed_lt5 + backlog) * 5 s + wait_penalty_weight * max_wait) / reward_scale.
    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}; expected 0 (keep) or 1 (switch).")

        switch_pending = action == 1
        delay_veh_s = 0.0
        wait_sum = 0.0

        for _ in range(self.substeps_per_step):
            accepted, delayed_with_backlog, max_wait_s = self.step_substep(switch_pending)
            if accepted:
                switch_pending = False
            delay_veh_s += float(delayed_with_backlog) * self.dt
            wait_sum += max_wait_s

        mean_max_wait = wait_sum / float(self.substeps_per_step)
        raw_reward = -(delay_veh_s + self.wait_penalty_weight * mean_max_wait)
        scaled_reward = raw_reward / self.reward_scale
        terminated = False
        truncated = (self.sim_time + 1e-6) >= self.episode_length_seconds
        info: dict[str, Any] = {
            "delay_veh_s": float(delay_veh_s),
            "raw_reward": float(raw_reward),
        }
        if truncated:
            info["metrics"] = self.final_summary()
        return self._get_obs(), float(scaled_reward), terminated, truncated, info

    # Runs an entire 3,600 s episode driven at 0.1 s granularity by a callback returning desired phase.
    # Skips per-tick getWaitingTime queries and records tick_switch_requests/decisions alongside metrics.
    def run_tick_controller(
        self,
        decide_phase_fn: Callable[[list[int], int, float, float], int],
        seed: int,
    ) -> SumoMetricsSummary:
        self.reset(seed=seed)
        self.tick_green_decisions = 0
        self.tick_switch_requests = 0
        total_ticks = int(round(self.episode_length_seconds / self.dt))
        for _ in range(total_ticks):
            switch_requested = False
            if self.signal_mode == "green":
                desired_phase = decide_phase_fn(
                    self.metrics.last_halting_per_arm,
                    self.active_phase,
                    self.time_in_state,
                    self.sim_time,
                )
                switch_requested = desired_phase != self.active_phase
                self.tick_green_decisions += 1
                if switch_requested:
                    self.tick_switch_requests += 1
            self.step_substep(switch_requested, collect_wait_penalty=False)
        return self.final_summary()

    # Returns the fraction of green decision ticks on which the tick controller requested a phase switch.
    # Mirrors sim-core's World::switch_frac() for direct Rust-vs-SUMO switching comparison.
    def tick_switch_frac(self) -> float:
        if self.tick_green_decisions == 0:
            return 0.0
        return float(self.tick_switch_requests) / float(self.tick_green_decisions)

    # Cleanly closes the active TraCI / Libsumo simulation handle.
    # Prevents orphaned SUMO subprocesses or locked global Libsumo state.
    def close(self) -> None:
        if self._started and self._conn is not None:
            self._conn.close()
            self._started = False
            self._conn = None


# Measures single-arm saturation flow (veh/h) in SUMO using permanent green and a standing queue.
# Pre-fills a standing queue during red, turns green, skips the first 10 s, and measures 10..130 s.
def measure_sumo_saturation_flow(
    edge_id: str = "mc_road_se",
    duration_seconds: float = 130.0,
    warmup_seconds: float = 10.0,
    prefill_seconds: float = 45.0,
    use_libsumo: bool = True,
) -> float:
    sumo_dir = Path(__file__).resolve().parent
    meta = json.loads((sumo_dir / "junction_meta.json").read_text(encoding="utf-8"))
    params = meta["params"]
    dt = float(params["step_length"])
    car_length = float(params["length"])
    min_gap = float(params["min_gap"])
    min_clearance = car_length + min_gap

    arms = meta["arms"]
    arm_idx = next(i for i, a in enumerate(arms) if a["id"] == edge_id)
    phase_id = int(arms[arm_idx]["phase"])
    phase_strings = meta["phase_strings"]

    if use_libsumo:
        import libsumo as conn
    else:
        import traci as conn

    bin_name = "sumo"
    sumo_bin = Path(sys.executable).parent / bin_name
    if not sumo_bin.exists():
        sumo_bin = Path(bin_name)

    cmd = [
        str(sumo_bin),
        "--net-file",
        str(sumo_dir / "junction.net.xml"),
        "--route-files",
        str(sumo_dir / "car_vtype.rou.xml"),
        "--step-length",
        f"{dt}",
        "--no-warnings",
        "true",
        "--no-step-log",
        "true",
        "--time-to-teleport",
        "-1",
    ]
    conn.start(cmd)
    try:
        conn.route.add("route_sat", [edge_id, f"out_{edge_id}"])
        lane_id = f"{edge_id}_0"
        next_veh = 1
        active: set[str] = set()
        discharged = 0

        def try_feed_once(tick_idx: int) -> None:
            nonlocal next_veh
            # Feed at up to 3600 veh/h (once per 1.0 s) whenever entry space is clear.
            if tick_idx % 10 != 0:
                return
            veh_ids = conn.lane.getLastStepVehicleIDs(lane_id)
            if veh_ids:
                min_pos = min(float(conn.vehicle.getLanePosition(v)) for v in veh_ids)
                clear = (min_pos - car_length) >= min_clearance
            else:
                clear = True
            if clear:
                conn.vehicle.add(
                    vehID=f"sat_{next_veh}",
                    routeID="route_sat",
                    typeID="car",
                    depart="now",
                    departPos="0",
                    departSpeed="max",
                )
                next_veh += 1

        # Phase A: hold all-red to build a dense standing queue behind the stop line.
        conn.trafficlight.setRedYellowGreenState("center", phase_strings["all_red"])
        prefill_ticks = int(round(prefill_seconds / dt))
        for tick in range(prefill_ticks):
            try_feed_once(tick)
            conn.simulationStep()
            active = set(conn.edge.getLastStepVehicleIDs(edge_id))

        # Phase B: set permanent green for `edge_id` and count departures in [warmup_seconds, duration_seconds).
        conn.trafficlight.setRedYellowGreenState("center", phase_strings[f"green_{phase_id}"])
        green_ticks = int(round(duration_seconds / dt))
        for tick in range(green_ticks):
            try_feed_once(tick)
            conn.simulationStep()
            sim_t = (tick + 1) * dt
            current = set(conn.edge.getLastStepVehicleIDs(edge_id))
            exited = len(active - current)
            active = current
            if sim_t > warmup_seconds + 1e-6:
                discharged += exited

        window = duration_seconds - warmup_seconds
        return float(discharged) * 3600.0 / window
    finally:
        conn.close()


# Builds an isolated env factory closure for SubprocVecEnv without importing PyTorch/SB3 in workers.
# Restricts training worker seeds strictly below 100,000 so tuning and test seeds stay unseen.
def make_train_env_fn(
    rank: int,
    base_seed: int,
    reward_scale: float = DEFAULT_REWARD_SCALE,
    wait_penalty_weight: float = 0.1,
    episode_seconds: float = 3600.0,
    use_libsumo: bool = True,
    obs_version: int = 1,
) -> Callable[[], KaladyJunctionEnv]:
    worker_seed = base_seed + rank
    if worker_seed >= 100_000:
        raise ValueError(
            f"Training seed {worker_seed} reaches >= 100,000; "
            "keep training seeds strictly below 100,000."
        )

    def _init() -> KaladyJunctionEnv:
        env = KaladyJunctionEnv(
            scenario="randomized",
            wait_penalty_weight=wait_penalty_weight,
            reward_scale=reward_scale,
            episode_length_seconds=episode_seconds,
            use_libsumo=use_libsumo,
            traci_label=f"train_{os.getpid()}_{rank}",
            obs_version=obs_version,
        )
        env.reset(seed=worker_seed)
        return env

    return _init


# Worker loop executed inside spawned processes so each process holds at most one libsumo runtime without PyTorch.
# Steps through lock-step (scenario, seed) episodes commanded by the parent process holding the model.
def eval_worker_main(
    conn: Any,
    worker_idx: int,
    episode_length_seconds: float,
    reward_scale: float,
    wait_penalty_weight: float,
    use_libsumo: bool,
    obs_version: int = 1,
) -> None:
    env = KaladyJunctionEnv(
        scenario="balanced",
        wait_penalty_weight=wait_penalty_weight,
        reward_scale=reward_scale,
        episode_length_seconds=episode_length_seconds,
        use_libsumo=use_libsumo,
        traci_label=f"eval_{os.getpid()}_{worker_idx}",
        obs_version=obs_version,
    )
    step_count = 0
    switch_actions = 0
    try:
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "close":
                break
            if cmd == "obs_shape":
                conn.send(tuple(int(d) for d in env.observation_space.shape))
            elif cmd == "reset":
                _cmd, scenario, seed = msg
                step_count = 0
                switch_actions = 0
                obs, _ = env.reset(seed=int(seed), options={"scenario": str(scenario)})
                conn.send(obs)
            elif cmd == "step":
                action = int(msg[1])
                step_count += 1
                if action == 1:
                    switch_actions += 1
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    s = info["metrics"]
                    summary_payload = {
                        "avg_delay": float(s.avg_delay),
                        "avg_queue": float(s.avg_queue),
                        "max_queue": int(s.max_queue),
                        "vehicles_served": int(s.vehicles_served),
                        "end_backlog": int(s.end_backlog),
                        "max_wait": float(s.max_wait),
                        "switch_frac": float(switch_actions) / max(1, step_count),
                        "phase_changes": int(env.phase_changes),
                        "longest_green_s": float(env.longest_green_s),
                        "generated": int(env.total_generated),
                        "inserted": int(env.total_inserted),
                        "discharged": int(env.metrics.total_discharged),
                    }
                    conn.send((obs, float(reward), True, summary_payload))
                else:
                    conn.send((obs, float(reward), False, None))
    finally:
        env.close()
        conn.close()
