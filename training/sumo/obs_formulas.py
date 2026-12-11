# Pure-math v2 observation formula verification and golden binary exporter for Rust parity tests.
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

SUMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUMO_DIR.parents[1]
if str(SUMO_DIR) not in sys.path:
    sys.path.insert(0, str(SUMO_DIR))

from junction_env import (  # noqa: E402
    BACKLOG_OBS_SCALE_V2,
    FIRST_CAR_WAIT_SCALE_S,
    NEAR_STOP_METERS,
    TIME_IN_PHASE_SCALE_V2_S,
    KaladyJunctionEnv,
)


# Computes the 21-dim v2 observation vector purely from raw intersection quantities.
def compute_obs_v2(
    queues: Sequence[float],
    near_100m: Sequence[float],
    lead_waits: Sequence[float],
    backlog: Sequence[float],
    arm_lengths: Sequence[float],
    active_phase: int,
    time_in_state: float,
    signal_mode: str,
    yellow_duration: float = 3.0,
    all_red_duration: float = 2.0,
    car_length: float = 4.5,
    min_gap: float = 2.0,
) -> np.ndarray:
    spacing = car_length + min_gap
    log_denom = math.log1p(BACKLOG_OBS_SCALE_V2)

    norm_queues = [
        min(1.0, max(0.0, float(queues[i]) / max(1.0, float(arm_lengths[i]) / spacing)))
        for i in range(4)
    ]
    norm_near_100m = [
        min(
            1.0,
            max(0.0, float(near_100m[i]) / max(1.0, min(NEAR_STOP_METERS, float(arm_lengths[i])) / spacing)),
        )
        for i in range(4)
    ]
    norm_first_wait = [
        min(1.0, max(0.0, float(lead_waits[i]) / FIRST_CAR_WAIT_SCALE_S))
        for i in range(4)
    ]
    norm_backlog = [
        min(1.0, max(0.0, math.log1p(float(backlog[i])) / log_denom))
        for i in range(4)
    ]
    phase_one_hot = [1.0, 0.0] if int(active_phase) == 0 else [0.0, 1.0]
    norm_time = min(1.0, max(0.0, float(time_in_state) / TIME_IN_PHASE_SCALE_V2_S))

    in_clearance = 1.0 if signal_mode in ("yellow", "all_red") else 0.0
    if signal_mode == "yellow":
        elapsed_clearance = float(time_in_state)
    elif signal_mode == "all_red":
        elapsed_clearance = float(yellow_duration) + float(time_in_state)
    else:
        elapsed_clearance = 0.0
    total_clearance = max(1e-6, float(yellow_duration) + float(all_red_duration))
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


def _extract_raw_from_env(env: KaladyJunctionEnv) -> dict[str, object]:
    queues = list(env.metrics.last_halting_per_arm)
    near_100m = [0] * 4
    lead_waits = [0.0] * 4
    for arm_idx, edge_id in enumerate(env.incoming_edges):
        lane_len = env.arm_lane_lengths[arm_idx]
        veh_ids = env._conn.lane.getLastStepVehicleIDs(f"{edge_id}_0")
        if veh_ids:
            best_pos = -1.0
            lead_vid = ""
            for vid in veh_ids:
                pos = float(env._conn.vehicle.getLanePosition(vid))
                if (lane_len - pos) <= NEAR_STOP_METERS:
                    near_100m[arm_idx] += 1
                if pos > best_pos:
                    best_pos = pos
                    lead_vid = vid
            if lead_vid:
                lead_waits[arm_idx] = env.metrics.halted_waits.get(lead_vid, 0.0)

    return {
        "queues": queues,
        "near_100m": near_100m,
        "lead_waits": lead_waits,
        "backlog": [len(q) for q in env.pending_queue],
        "arm_lengths": list(env.arm_lane_lengths),
        "active_phase": int(env.active_phase),
        "time_in_state": float(env.time_in_state),
        "signal_mode": str(env.signal_mode),
        "yellow_duration": float(env.yellow_duration),
        "all_red_duration": float(env.all_red_duration),
    }


def _pack_obs_record(raw: dict[str, object], obs: np.ndarray) -> np.ndarray:
    mode_map = {"green": 0.0, "yellow": 1.0, "all_red": 2.0}
    meta = np.array(
        list(raw["queues"])
        + list(raw["near_100m"])
        + list(raw["lead_waits"])
        + list(raw["backlog"])
        + list(raw["arm_lengths"])
        + [
            float(raw["active_phase"]),
            float(raw["time_in_state"]),
            mode_map[str(raw["signal_mode"])],
            float(raw["yellow_duration"]),
            float(raw["all_red_duration"]),
        ],
        dtype="<f4",
    )
    return np.concatenate([meta, obs.astype("<f4")])


def main() -> None:
    env = KaladyJunctionEnv(scenario="balanced", obs_version=2, use_libsumo=True)
    rng = np.random.default_rng(5)

    # 1) Assert 200 steps on seed 5 match compute_obs_v2 to 1e-6, and collect 500 real pairs.
    obs, _ = env.reset(seed=5)
    raw = _extract_raw_from_env(env)
    records: list[np.ndarray] = []
    max_err_200 = 0.0

    for step_idx in range(500):
        action = int(rng.integers(0, 2))
        obs, _, _, truncated, _ = env.step(action)
        raw = _extract_raw_from_env(env)
        pure_obs = compute_obs_v2(**raw)
        err = float(np.max(np.abs(pure_obs - obs)))
        if step_idx < 200:
            max_err_200 = max(max_err_200, err)
            assert err < 1e-6, f"Step {step_idx} pure vs env obs mismatch: {err}"
        records.append(_pack_obs_record(raw, obs))
        if truncated:
            obs, _ = env.reset(seed=6)

    print(f"Python pure-formula vs KaladyJunctionEnv (200 steps, seed 5) max_err = {max_err_200:.3e}")

    # 2) Add 200 hand-made edge cases (zeros, saturated values, each signal mode).
    edge_rng = np.random.default_rng(123)
    arm_lens = [183.772, 250.0, 236.947, 250.0]
    modes = ["green", "yellow", "all_red"]
    for idx in range(200):
        mode = modes[idx % 3]
        if idx == 0:
            raw_edge = {
                "queues": [0.0] * 4,
                "near_100m": [0.0] * 4,
                "lead_waits": [0.0] * 4,
                "backlog": [0.0] * 4,
                "arm_lengths": arm_lens,
                "active_phase": 0,
                "time_in_state": 0.0,
                "signal_mode": "green",
                "yellow_duration": 3.0,
                "all_red_duration": 2.0,
            }
        elif idx == 1:
            raw_edge = {
                "queues": [100.0] * 4,
                "near_100m": [50.0] * 4,
                "lead_waits": [500.0] * 4,
                "backlog": [1000.0] * 4,
                "arm_lengths": arm_lens,
                "active_phase": 1,
                "time_in_state": 600.0,
                "signal_mode": "all_red",
                "yellow_duration": 3.0,
                "all_red_duration": 2.0,
            }
        else:
            raw_edge = {
                "queues": edge_rng.uniform(0.0, 60.0, size=4).tolist(),
                "near_100m": edge_rng.uniform(0.0, 25.0, size=4).tolist(),
                "lead_waits": edge_rng.uniform(0.0, 200.0, size=4).tolist(),
                "backlog": edge_rng.uniform(0.0, 500.0, size=4).tolist(),
                "arm_lengths": arm_lens,
                "active_phase": int(idx % 2),
                "time_in_state": float(edge_rng.uniform(0.0, 350.0 if mode == "green" else 4.0)),
                "signal_mode": mode,
                "yellow_duration": 3.0,
                "all_red_duration": 2.0,
            }
        edge_obs = compute_obs_v2(**raw_edge)
        records.append(_pack_obs_record(raw_edge, edge_obs))

    data_dir = REPO_ROOT / "sim-core" / "tests" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    obs_golden_path = data_dir / "obs_golden.bin"
    obs_arr = np.vstack(records).astype("<f4")
    obs_golden_path.write_bytes(np.ascontiguousarray(obs_arr).tobytes())
    print(f"Wrote {obs_golden_path} ({obs_arr.shape[0]} records, {obs_golden_path.stat().st_size} bytes)")

    # 3) Export 720-step signal-machine golden trace (including consecutive switch & clearance requests).
    sig_rng = np.random.default_rng(77)
    env.reset(seed=77)
    sig_records: list[list[float]] = []
    for _ in range(720):
        action = int(sig_rng.random() < 0.45)
        obs, _, _, _, _ = env.step(action)
        sig_records.append([float(action), float(obs[16]), float(obs[17]), float(obs[18]), float(obs[19]), float(obs[20])])

    env.close()

    sig_golden_path = data_dir / "signal_golden.bin"
    sig_arr = np.array(sig_records, dtype="<f4")
    sig_golden_path.write_bytes(np.ascontiguousarray(sig_arr).tobytes())
    print(f"Wrote {sig_golden_path} ({sig_arr.shape[0]} steps, {sig_golden_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
