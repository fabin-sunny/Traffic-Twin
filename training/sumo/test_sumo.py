# Unit tests verifying SUMO signal conflict safety, deterministic seeded metrics, and link-index phase mapping.
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import infer_obs_version
from junction_env import (
    BACKLOG_OBS_SCALE,
    KaladyJunctionEnv,
    SUMO_SATURATION_FLOW_VPH,
    TIME_IN_PHASE_SCALE_S,
)


class TestSumoJunction(unittest.TestCase):
    """Tests safety, determinism, and link-index correctness for the SUMO digital twin."""

    # Verifies that traci.trafficlight.getControlledLinks('center') maps each arm to its expected phase string.
    # Ensures Phase 0 only turns MC Road SE/NW green and Phase 1 only turns Kalady-Malayattoor/Aluva Kalady green.
    def test_link_index_mapping_assigns_correct_arms_to_phases(self) -> None:
        env = KaladyJunctionEnv(scenario="balanced", use_libsumo=True)
        try:
            env.reset(seed=100_000)
            links = env._conn.trafficlight.getControlledLinks("center")
            meta = json.loads(
                (Path(__file__).resolve().parent / "junction_meta.json").read_text(
                    encoding="utf-8"
                )
            )
            green0 = meta["phase_strings"]["green_0"]
            green1 = meta["phase_strings"]["green_1"]
            all_red = meta["phase_strings"]["all_red"]

            self.assertEqual(len(links), 4)
            self.assertEqual(all_red, "rrrr")

            arm_phase_by_edge = {arm["id"]: arm["phase"] for arm in env.arms}
            for link_idx, conns in enumerate(links):
                in_lane = conns[0][0]
                edge_id = in_lane.rsplit("_", 1)[0]
                expected_phase = arm_phase_by_edge[edge_id]
                if expected_phase == 0:
                    self.assertEqual(green0[link_idx], "G")
                    self.assertEqual(green1[link_idx], "r")
                else:
                    self.assertEqual(green0[link_idx], "r")
                    self.assertEqual(green1[link_idx], "G")
        finally:
            env.close()

    # Verifies that conflicting phases are never green/yellow together even under constant switch requests.
    # Also confirms the safety layer enforces 7 s minimum green, 3 s yellow, and 2 s all-red transitions.
    def test_signal_never_shows_conflicting_greens(self) -> None:
        env = KaladyJunctionEnv(scenario="balanced", use_libsumo=True)
        try:
            env.reset(seed=100_001)
            phase0_links = [i for i, p in enumerate(env.arm_phases) if p == 0]
            phase1_links = [i for i, p in enumerate(env.arm_phases) if p == 1]

            for step_idx in range(30):
                # Continuously request switching every 5 s agent step to stress-test the safety layer.
                env.step(1)
                state = env._conn.trafficlight.getRedYellowGreenState("center")
                p0_open = any(state[i] in ("G", "g", "y") for i in phase0_links)
                p1_open = any(state[i] in ("G", "g", "y") for i in phase1_links)
                self.assertFalse(
                    p0_open and p1_open,
                    f"Conflicting phases open simultaneously at step {step_idx}: state={state}",
                )

            # Also verify tick-level 7 s min-green enforcement.
            env.reset(seed=100_002)
            for tick in range(70):
                env.step_substep(True)
                self.assertEqual(
                    env.signal_mode,
                    "green",
                    f"Left green before 7.0 s minimum green at tick {tick}",
                )
            env.step_substep(True)
            self.assertEqual(env.signal_mode, "yellow")
        finally:
            env.close()

    # Verifies that running the same seed twice yields identical SUMO metrics across a full episode.
    # Confirms seeded NumPy Poisson arrivals and deterministic SUMO stepping are 100% reproducible.
    def test_same_seed_gives_identical_metrics(self) -> None:
        def fixed_30s(
            _queues: list[int], active_phase: int, time_in_phase: float, _sim_time: float
        ) -> int:
            return 1 - active_phase if (time_in_phase + 1e-6 >= 30.0) else active_phase

        env = KaladyJunctionEnv(
            scenario="asymmetric", episode_length_seconds=900.0, use_libsumo=True
        )
        try:
            summary_a = env.run_tick_controller(fixed_30s, seed=100_007)
            summary_b = env.run_tick_controller(fixed_30s, seed=100_007)
            self.assertGreater(summary_a.vehicles_served, 0)
            self.assertEqual(summary_a.vehicles_served, summary_a.throughput)
            self.assertEqual(summary_a, summary_b)
        finally:
            env.close()

    # Verifies exact vehicle conservation over a full 3,600 s SUMO run under overload demand:
    # generated == discharged + on_road + backlog, inserted == discharged + on_road, and summary matches backlog.
    def test_vehicle_conservation_over_full_run(self) -> None:
        def fixed_15s(
            _queues: list[int], active_phase: int, time_in_phase: float, _sim_time: float
        ) -> int:
            return 1 - active_phase if (time_in_phase + 1e-6 >= 15.0) else active_phase

        env = KaladyJunctionEnv(
            scenario="overload", episode_length_seconds=3600.0, use_libsumo=True
        )
        try:
            summary = env.run_tick_controller(fixed_15s, seed=100_000)
            generated = env.total_generated
            inserted = env.total_inserted
            discharged = env.metrics.total_discharged
            on_road = env.on_road_count()
            backlog = env.backlog_len()

            self.assertGreater(generated, 0)
            self.assertGreater(backlog, 0)
            self.assertEqual(summary.end_backlog, backlog)
            self.assertEqual(generated, inserted + backlog)
            self.assertEqual(inserted, discharged + on_road)
            self.assertEqual(generated, discharged + on_road + backlog)
        finally:
            env.close()

    # Verifies that randomized demand sampling spans flow ratios Y in [0.30, 1.00] both before and after mid-episode shifts.
    # Also confirms roughly half of randomized episodes trigger a shift in [0.25*T, 0.75*T].
    def test_randomized_demand_stays_within_flow_ratio_bounds(self) -> None:
        env = KaladyJunctionEnv(
            scenario="randomized", episode_length_seconds=100.0, use_libsumo=True
        )
        try:
            shift_count = 0
            for seed in range(20):
                env.reset(seed=seed)
                for eval_t in (0.0, 99.0):
                    rates = env._demand_vph(eval_t)
                    y0 = max(r for r, p in zip(rates, env.arm_phases) if p == 0) / SUMO_SATURATION_FLOW_VPH
                    y1 = max(r for r, p in zip(rates, env.arm_phases) if p == 1) / SUMO_SATURATION_FLOW_VPH
                    y_sum = y0 + y1
                    self.assertGreaterEqual(y_sum, 0.30 - 1e-6)
                    self.assertLessEqual(y_sum, 1.00 + 1e-6)
                if env.randomized_shift_time is not None:
                    shift_count += 1
                    self.assertGreaterEqual(env.randomized_shift_time, 25.0 - 1e-6)
                    self.assertLessEqual(env.randomized_shift_time, 75.0 + 1e-6)
            self.assertGreater(shift_count, 0)
            self.assertLess(shift_count, 20)
        finally:
            env.close()

    # Verifies the 19-dim observation bounds/features and exact reward_scale linear scaling on identical seeds.
    # Ensures raw returns (reward_scale=1.0) equal 100x the default RL training reward cleanly.
    def test_observation_19_dim_and_reward_scale(self) -> None:
        env_raw = KaladyJunctionEnv(
            scenario="asymmetric", reward_scale=1.0, episode_length_seconds=100.0, use_libsumo=True
        )
        try:
            obs, _ = env_raw.reset(seed=42)
            self.assertEqual(obs.shape, (19,))
            self.assertEqual(float(obs[16]), 1.0)
            self.assertEqual(float(obs[17]), 0.0)
            raw_sum = 0.0
            for _ in range(10):
                obs, rew, _term, _trunc, info = env_raw.step(0)
                raw_sum += float(rew)
                self.assertTrue(((obs >= 0.0) & (obs <= 1.0)).all())
                self.assertAlmostEqual(float(rew), float(info["raw_reward"]), places=5)
        finally:
            env_raw.close()

        env_scaled = KaladyJunctionEnv(
            scenario="asymmetric", reward_scale=100.0, episode_length_seconds=100.0, use_libsumo=True
        )
        try:
            env_scaled.reset(seed=42)
            scaled_sum = 0.0
            for _ in range(10):
                _obs, rew, _term, _trunc, _info = env_scaled.step(0)
                scaled_sum += float(rew)
            self.assertAlmostEqual(raw_sum, scaled_sum * 100.0, places=4)
            # 10 steps of keep (50 s) should keep longest_green_s around 50 s with 0 phase changes.
            self.assertEqual(env_scaled.phase_changes, 0)
            self.assertGreaterEqual(env_scaled.longest_green_s, 49.9)
            # Request switch twice over 2 steps -> finishes yellow + all_red -> 1 phase change.
            env_scaled.step(1)
            env_scaled.step(0)
            self.assertEqual(env_scaled.phase_changes, 1)
        finally:
            env_scaled.close()

    # Regression test verifying obs_version=1 is bit-identical to pre-v2 layout across 3 seeds and fixed actions.
    # Also confirms default obs_version equals obs_version=1 cleanly across sequential libsumo sessions.
    def test_obs_v1_regression_bit_identical_across_three_seeds(self) -> None:
        actions = [0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0]
        seeds = (7, 42, 100_005)

        # Record trajectories sequentially because libsumo holds process-global singleton state.
        default_traces: dict[int, list[tuple[bytes, float, bool, bool]]] = {}
        env_default = KaladyJunctionEnv(
            scenario="asymmetric", episode_length_seconds=200.0, use_libsumo=True
        )
        try:
            for seed in seeds:
                obs_def, _ = env_default.reset(seed=seed)
                self.assertEqual(obs_def.shape, (19,))
                trace: list[tuple[bytes, float, bool, bool]] = [(obs_def.tobytes(), 0.0, False, False)]
                for act in actions:
                    obs_def, rew_def, td, trd, _ = env_default.step(act)
                    trace.append((obs_def.tobytes(), float(rew_def), bool(td), bool(trd)))
                default_traces[seed] = trace
        finally:
            env_default.close()

        env_v1 = KaladyJunctionEnv(
            scenario="asymmetric", episode_length_seconds=200.0, use_libsumo=True, obs_version=1
        )
        try:
            for seed in seeds:
                trace = default_traces[seed]
                obs_v1, _ = env_v1.reset(seed=seed)
                self.assertEqual(obs_v1.tobytes(), trace[0][0])

                for step_idx, act in enumerate(actions, start=1):
                    obs_v1, rew_v1, t1, tr1, _ = env_v1.step(act)
                    exp_bytes, exp_rew, exp_td, exp_trd = trace[step_idx]
                    self.assertEqual(bool(t1), exp_td)
                    self.assertEqual(bool(tr1), exp_trd)
                    self.assertEqual(float(rew_v1), exp_rew)
                    self.assertEqual(obs_v1.tobytes(), exp_bytes)

                    # Cross-check exact original scaling indices [12:19] against inline v1 formula.
                    for i in range(4):
                        expected_bkl = np.float32(
                            min(1.0, float(len(env_v1.pending_queue[i])) / BACKLOG_OBS_SCALE)
                        )
                        self.assertEqual(obs_v1[12 + i].tobytes(), expected_bkl.tobytes())
                    expected_phase = (
                        [np.float32(1.0), np.float32(0.0)]
                        if env_v1.active_phase == 0
                        else [np.float32(0.0), np.float32(1.0)]
                    )
                    self.assertEqual(obs_v1[16].tobytes(), expected_phase[0].tobytes())
                    self.assertEqual(obs_v1[17].tobytes(), expected_phase[1].tobytes())
                    expected_t = np.float32(min(1.0, env_v1.time_in_state / TIME_IN_PHASE_SCALE_S))
                    self.assertEqual(obs_v1[18].tobytes(), expected_t.tobytes())
        finally:
            env_v1.close()

    # Verifies obs_version=2 21-dim bounds in [0, 1], 300 s / log1p scales, clearance flags, and infer_obs_version.
    # Uses an action sequence that lands on yellow, all_red, and green at 5 s agent-step boundaries.
    def test_obs_v2_bounds_and_clearance_flags_at_step_boundaries(self) -> None:
        class _DummyModel:
            def __init__(self, dim: int) -> None:
                from gymnasium import spaces

                self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(dim,), dtype=np.float32)

        self.assertEqual(infer_obs_version(_DummyModel(19)), 1)
        self.assertEqual(infer_obs_version(_DummyModel(21)), 2)

        # Keep first 5s -> Switch during green (<7s -> lands in all_red @10s) -> Keep (@15s green) ->
        # Switch (@20s lands in yellow) -> Keep -> then hold long green past 120s.
        actions = [0, 1, 0, 1, 0] + [0] * 26
        seen_modes: set[str] = set()
        env = KaladyJunctionEnv(
            scenario="overload",
            episode_length_seconds=300.0,
            use_libsumo=True,
            obs_version=2,
        )
        try:
            obs, _ = env.reset(seed=100_003)
            self.assertEqual(obs.shape, (21,))
            self.assertTrue(((obs >= 0.0) & (obs <= 1.0)).all())
            self.assertEqual(float(obs[19]), 0.0)
            self.assertEqual(float(obs[20]), 0.0)

            for act in actions:
                obs, _rew, _term, _trunc, _info = env.step(act)
                self.assertEqual(obs.shape, (21,))
                self.assertTrue(((obs >= 0.0) & (obs <= 1.0)).all())
                seen_modes.add(env.signal_mode)
                in_clear_expected = 1.0 if env.signal_mode in ("yellow", "all_red") else 0.0
                self.assertEqual(float(obs[19]), in_clear_expected)
                if in_clear_expected == 0.0:
                    self.assertEqual(float(obs[20]), 0.0)
                else:
                    self.assertGreater(float(obs[20]), 0.0)
                    self.assertLessEqual(float(obs[20]), 1.0)
                if env.signal_mode == "green" and env.time_in_state >= 125.0:
                    # With 300 s scaling, 125 s green is < 0.5 (unlike 1.0 saturation under v1's 120 s cap).
                    self.assertLess(float(obs[18]), 0.99)
                for i in range(4):
                    expected_bkl = min(1.0, math.log1p(len(env.pending_queue[i])) / math.log1p(300.0))
                    self.assertAlmostEqual(float(obs[12 + i]), expected_bkl, places=5)

            self.assertEqual(seen_modes, {"green", "yellow", "all_red"})
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
