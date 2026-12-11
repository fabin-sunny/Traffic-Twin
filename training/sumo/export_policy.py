# Exports a trained SB3 PPO v2 policy to a compact little-endian binary (.bin) and a 1,000-sample golden test file.
from __future__ import annotations

import argparse
from pathlib import Path
import struct

from gymnasium import spaces
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import FlattenExtractor
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
MAGIC = b"KPOL"
FORMAT_VERSION = 1
EXPECTED_OBS_DIM = 21
EXPECTED_HIDDEN = 64
EXPECTED_N_ACTIONS = 2


# Validates that the loaded SB3 PPO policy matches the exact architecture documented in docs/step8_spec.md.
def verify_architecture(model: PPO) -> tuple[nn.Linear, nn.Linear, nn.Linear]:
    if not isinstance(model.observation_space, spaces.Box) or model.observation_space.shape != (EXPECTED_OBS_DIM,):
        raise ValueError(f"Expected Box({EXPECTED_OBS_DIM},) observation space, got {model.observation_space!r}")
    if not isinstance(model.action_space, spaces.Discrete) or model.action_space.n != EXPECTED_N_ACTIONS:
        raise ValueError(f"Expected Discrete({EXPECTED_N_ACTIONS}) action space, got {model.action_space!r}")

    policy = model.policy
    if not isinstance(policy.features_extractor, FlattenExtractor):
        raise ValueError(f"Expected FlattenExtractor, got {type(policy.features_extractor)!r}")

    net = policy.mlp_extractor.policy_net
    if not isinstance(net, nn.Sequential) or len(net) != 4:
        raise ValueError(f"Expected 4-layer Sequential policy_net, got {net!r}")

    l1, act1, l2, act2 = net[0], net[1], net[2], net[3]
    if not (isinstance(l1, nn.Linear) and l1.in_features == EXPECTED_OBS_DIM and l1.out_features == EXPECTED_HIDDEN and l1.bias is not None):
        raise ValueError(f"Expected Linear({EXPECTED_OBS_DIM}, {EXPECTED_HIDDEN}, bias=True) as layer 0, got {l1!r}")
    if not isinstance(act1, nn.Tanh):
        raise ValueError(f"Expected Tanh() as layer 1, got {act1!r}")
    if not (isinstance(l2, nn.Linear) and l2.in_features == EXPECTED_HIDDEN and l2.out_features == EXPECTED_HIDDEN and l2.bias is not None):
        raise ValueError(f"Expected Linear({EXPECTED_HIDDEN}, {EXPECTED_HIDDEN}, bias=True) as layer 2, got {l2!r}")
    if not isinstance(act2, nn.Tanh):
        raise ValueError(f"Expected Tanh() as layer 3, got {act2!r}")

    head = policy.action_net
    if not (isinstance(head, nn.Linear) and head.in_features == EXPECTED_HIDDEN and head.out_features == EXPECTED_N_ACTIONS and head.bias is not None):
        raise ValueError(f"Expected Linear({EXPECTED_HIDDEN}, {EXPECTED_N_ACTIONS}, bias=True) as action_net, got {head!r}")

    return l1, l2, head


# Converts a PyTorch parameter tensor to contiguous little-endian float32 bytes in row-major order.
def _to_le_f32_bytes(tensor: torch.Tensor) -> bytes:
    arr = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype="<f4")
    return arr.tobytes()


# Generates 1,000 test observations (500 uniform in [0,1]^21, 500 sparse with P(0)=0.7) and computes exact model logits.
def generate_golden_records(model: PPO, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    uniform_obs = rng.uniform(0.0, 1.0, size=(500, EXPECTED_OBS_DIM)).astype(np.float32)

    sparse_vals = rng.uniform(0.0, 1.0, size=(500, EXPECTED_OBS_DIM)).astype(np.float32)
    zero_mask = rng.random(size=(500, EXPECTED_OBS_DIM)) < 0.7
    sparse_obs = np.where(zero_mask, np.float32(0.0), sparse_vals).astype(np.float32)

    obs = np.vstack([uniform_obs, sparse_obs]).astype("<f4")
    model.policy.set_training_mode(False)
    with torch.no_grad():
        obs_t = torch.as_tensor(obs, dtype=torch.float32)
        features = model.policy.extract_features(obs_t, model.policy.pi_features_extractor)
        latent_pi = model.policy.mlp_extractor.forward_actor(features)
        logits_t = model.policy.action_net(latent_pi)
        logits = logits_t.cpu().numpy().astype("<f4")

    return np.hstack([obs, logits]).astype("<f4")


def export_policy(model_path: Path, name: str) -> tuple[Path, Path]:
    model = PPO.load(str(model_path), device="cpu")
    l1, l2, head = verify_architecture(model)

    policy_out = REPO_ROOT / "web" / "public" / "policies" / f"{name}.bin"
    policy_out.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<4sIIII",
        MAGIC,
        FORMAT_VERSION,
        EXPECTED_OBS_DIM,
        EXPECTED_HIDDEN,
        EXPECTED_N_ACTIONS,
    )
    payload = b"".join(
        [
            header,
            _to_le_f32_bytes(l1.weight),
            _to_le_f32_bytes(l1.bias),
            _to_le_f32_bytes(l2.weight),
            _to_le_f32_bytes(l2.bias),
            _to_le_f32_bytes(head.weight),
            _to_le_f32_bytes(head.bias),
        ]
    )
    policy_out.write_bytes(payload)

    golden_out = REPO_ROOT / "sim-core" / "tests" / "data" / f"{name}_golden.bin"
    golden_out.parent.mkdir(parents=True, exist_ok=True)
    records = generate_golden_records(model)
    golden_out.write_bytes(np.ascontiguousarray(records, dtype="<f4").tobytes())

    return policy_out, golden_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SB3 PPO v2 policy weights and golden logits.")
    parser.add_argument("model_zip", type=Path, help="Path to SB3 PPO .zip model")
    parser.add_argument("name", type=str, help="Output base name (e.g. v2_s0)")
    args = parser.parse_args()

    policy_out, golden_out = export_policy(args.model_zip, args.name)
    print(f"Exported policy: {policy_out} ({policy_out.stat().st_size} bytes)")
    print(f"Exported golden: {golden_out} ({golden_out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
