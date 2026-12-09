# Two-stage checkpoint selection on disjoint validation seeds (stage 1: 200000..200004; stage 2: 200100..200119) using val/score_all.
# Evaluates periodic model_*_steps.zip, best_model.zip, and final_model.zip, shortlists top-4 + final for stage 2, and saves winner ZIP + JSON.
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines_sumo import SCENARIOS, compute_and_save_validation_reference_delays
from evaluate import ParallelPolicyEvaluator, infer_obs_version, load_sb3_model

STAGE1_VAL_SEEDS = tuple(200_000 + i for i in range(5))
STAGE2_VAL_SEEDS = tuple(200_100 + i for i in range(20))


# Extracts the numeric training step from filenames like model_500001_steps.zip for natural ordering.
# Non-periodic checkpoints sort after numbered ones using their loaded model.num_timesteps.
def _parse_step_from_name(path: Path) -> int:
    m = re.search(r"(\d+)_steps", path.stem)
    return int(m.group(1)) if m else -1


# Collects periodic checkpoints plus best_model.zip and final_model.zip cleanly without duplicating paths.
# Preserves numeric step progression before appending best_model.zip and final_model.zip.
def collect_checkpoints(run_dir: Path) -> list[tuple[str, Path]]:
    ckpt_dir = run_dir / "checkpoints"
    periodic = sorted(
        ckpt_dir.glob("model_*_steps.zip"),
        key=_parse_step_from_name,
    )
    items: list[tuple[str, Path]] = [(p.name, p) for p in periodic]
    for extra in ("best_model.zip", "final_model.zip"):
        extra_path = run_dir / extra
        if extra_path.exists():
            items.append((extra, extra_path))
    return items


# Evaluates candidate checkpoints deterministically on the requested validation seeds across all 4 scenarios.
# Reuses worker pools keyed by inferred obs_version and returns per-candidate delay and score_all records.
def evaluate_candidates(
    candidates: list[tuple[str, Path]],
    val_seeds: tuple[int, ...],
    ref_delays: dict[str, float],
    n_workers: int,
    stage1_scores_by_step: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    tasks = [(sc, seed) for sc in SCENARIOS for seed in val_seeds]
    evaluators: dict[int, ParallelPolicyEvaluator] = {}
    records: list[dict[str, Any]] = []

    try:
        for label, ckpt_path in candidates:
            model, _algo = load_sb3_model(ckpt_path)
            obs_ver = infer_obs_version(model)
            model_step = int(getattr(model, "num_timesteps", _parse_step_from_name(ckpt_path)))
            if obs_ver not in evaluators:
                evaluators[obs_ver] = ParallelPolicyEvaluator(
                    n_workers=n_workers,
                    episode_length_seconds=3600.0,
                    obs_version=obs_ver,
                    use_libsumo=True,
                )
            rows = evaluators[obs_ver].evaluate(model, label, tasks, deterministic=True)
            sc_delays = {
                sc: float(np.mean([float(r["avg_delay"]) for r in rows if r["scenario"] == sc]))
                for sc in SCENARIOS
            }
            score_all = float(np.mean([sc_delays[sc] / ref_delays[sc] for sc in SCENARIOS]))
            rec: dict[str, Any] = {
                "label": label,
                "path": str(ckpt_path),
                "step": model_step,
                "obs_version": obs_ver,
                "delays": sc_delays,
                "score_all": score_all,
            }
            if stage1_scores_by_step is not None:
                s1 = stage1_scores_by_step.get(model_step)
                rec["stage1_score_all"] = s1
                s1_str = f"s1={s1:.4f} | " if s1 is not None else ""
                print(
                    f"{label:<24} (step={model_step:>9,}) | {s1_str}"
                    f"bal={sc_delays['balanced']:6.2f}s | asym={sc_delays['asymmetric']:6.2f}s | "
                    f"shift={sc_delays['shifting']:6.2f}s | ovl={sc_delays['overload']:6.2f}s | "
                    f"s2_score={score_all:.4f}"
                )
            else:
                print(
                    f"{label:<24} (step={model_step:>9,}) | "
                    f"bal={sc_delays['balanced']:6.2f}s | asym={sc_delays['asymmetric']:6.2f}s | "
                    f"shift={sc_delays['shifting']:6.2f}s | ovl={sc_delays['overload']:6.2f}s | "
                    f"score_all={score_all:.4f}"
                )
            records.append(rec)
    finally:
        for ev in evaluators.values():
            ev.close()
    return records


# Persists stage-1 or stage-2 candidate evaluation summaries to CSV so stage 1 never needs recomputing.
# Stores checkpoint label, path, step, obs_version, per-scenario delays, and score_all columns.
def write_stage_csv(records: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    has_s1 = any("stage1_score_all" in r for r in records)
    cols = [
        "label",
        "path",
        "step",
        "obs_version",
        "balanced",
        "asymmetric",
        "shifting",
        "overload",
        "score_all",
    ]
    if has_s1:
        cols.append("stage1_score_all")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in records:
            row = [
                r["label"],
                r["path"],
                int(r["step"]),
                int(r["obs_version"]),
                f"{float(r['delays']['balanced']):.4f}",
                f"{float(r['delays']['asymmetric']):.4f}",
                f"{float(r['delays']['shifting']):.4f}",
                f"{float(r['delays']['overload']):.4f}",
                f"{float(r['score_all']):.6f}",
            ]
            if has_s1:
                row.append(
                    "" if r.get("stage1_score_all") is None else f"{float(r['stage1_score_all']):.6f}"
                )
            w.writerow(row)


# Loads previously computed stage-1 candidate records from results/reselect_stage1_<run>.csv.
# Reconstructs exact schema produced by evaluate_candidates so stage 2 skips redundant simulation.
def load_stage1_csv(csv_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            records.append(
                {
                    "label": r["label"],
                    "path": r["path"],
                    "step": int(r["step"]),
                    "obs_version": int(r["obs_version"]),
                    "delays": {sc: float(r[sc]) for sc in SCENARIOS},
                    "score_all": float(r["score_all"]),
                }
            )
    return records


# Shortlists top-4 unique-step candidates by lowest stage-1 score_all plus final_model.zip if omitted.
# Deduplicating identical training steps prevents e.g. final_model.zip and model_1500672_steps.zip occupying two slots.
def select_stage2_candidates(stage1_records: list[dict[str, Any]]) -> tuple[list[tuple[str, Path]], dict[int, float]]:
    def _pref_rank(rec: dict[str, Any]) -> int:
        if rec["label"] == "final_model.zip":
            return 0
        if rec["label"] == "best_model.zip":
            return 1
        return 2

    unique_by_step: dict[int, dict[str, Any]] = {}
    scores_by_step: dict[int, float] = {}
    for rec in sorted(stage1_records, key=_pref_rank):
        step = int(rec["step"])
        if step not in unique_by_step:
            unique_by_step[step] = rec
            scores_by_step[step] = float(rec["score_all"])

    sorted_unique = sorted(unique_by_step.values(), key=lambda r: float(r["score_all"]))
    shortlist = list(sorted_unique[:4])
    final_rec = next((r for r in stage1_records if r["label"] == "final_model.zip"), None)
    if final_rec is not None and all(int(r["step"]) != int(final_rec["step"]) for r in shortlist):
        shortlist.append(final_rec)

    return [(str(r["label"]), Path(str(r["path"]))) for r in shortlist], scores_by_step


# CLI entrypoint for stage-1 or two-stage checkpoint selection strictly on validation seeds 200000..200119.
# Saves stage-1/stage-2 candidate CSVs, copies winning model to models/<out-name>.zip, and writes JSON provenance.
def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    parser = argparse.ArgumentParser(description="Stage-1 / Stage-2 checkpoint selection on validation seeds.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=repo_root / "training" / "sumo" / "runs" / "ppo_v2_1p5m_s0",
    )
    parser.add_argument(
        "--ref-json",
        type=Path,
        default=repo_root / "results" / "validation_reference_delays.json",
    )
    parser.add_argument(
        "--out-name",
        type=str,
        default=None,
        help="Base output name under models/ (e.g. v2_s0_stage2 -> models/v2_s0_stage2.zip + .json).",
    )
    parser.add_argument(
        "--out-zip",
        type=Path,
        default=repo_root / "models" / "v2_s0_selected.zip",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=repo_root / "models" / "v2_s0_selected.json",
    )
    parser.add_argument(
        "--stage2",
        action="store_true",
        help="Shortlist top-4 stage-1 checkpoints (+ final_model.zip) onto 20 seeds 200100..200119.",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=min(os.cpu_count() or 4, 8),
    )
    args = parser.parse_args()

    # Strictly enforce validation-only seeds; never touch dev (100000+) or reserved final (300000+) seeds.
    assert all(200_000 <= s <= 200_004 for s in STAGE1_VAL_SEEDS)
    assert all(200_100 <= s <= 200_119 for s in STAGE2_VAL_SEEDS)

    out_zip = (repo_root / "models" / f"{args.out_name}.zip") if args.out_name else args.out_zip
    out_json = (repo_root / "models" / f"{args.out_name}.json") if args.out_name else args.out_json

    if not args.ref_json.exists():
        ref_payload = compute_and_save_validation_reference_delays(out_json=args.ref_json, val_seeds=STAGE1_VAL_SEEDS)
    else:
        ref_payload = json.loads(args.ref_json.read_text(encoding="utf-8"))
    ref_delays = {sc: float(ref_payload["reference_delays"][sc]) for sc in SCENARIOS}

    t0 = time.monotonic()
    run_name = args.run_dir.name
    stage1_csv = repo_root / "results" / f"reselect_stage1_{run_name}.csv"

    if stage1_csv.exists() and args.stage2:
        stage1_records = load_stage1_csv(stage1_csv)
        print(f"Loaded existing Stage-1 scores ({len(stage1_records)} rows) from {stage1_csv}")
    else:
        candidates = collect_checkpoints(args.run_dir)
        if not candidates:
            raise FileNotFoundError(f"No checkpoints found in {args.run_dir}")
        print(
            f"Stage 1: evaluating {len(candidates)} checkpoints in {args.run_dir} "
            f"on seeds {STAGE1_VAL_SEEDS[0]}..{STAGE1_VAL_SEEDS[-1]} ({len(SCENARIOS)*len(STAGE1_VAL_SEEDS)} ep/ckpt)..."
        )
        stage1_records = evaluate_candidates(candidates, STAGE1_VAL_SEEDS, ref_delays, args.n_workers)
        write_stage_csv(stage1_records, stage1_csv)
        print(f"Saved Stage-1 scores to {stage1_csv}")

    if not args.stage2:
        winner = min(stage1_records, key=lambda r: float(r["score_all"]))
        out_zip.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(winner["path"], out_zip)
        out_meta = {
            "criterion": "val/score_all",
            "stage": 1,
            "selected_label": winner["label"],
            "source_checkpoint": winner["path"],
            "num_timesteps": int(winner["step"]),
            "obs_version": int(winner["obs_version"]),
            "score_all": float(winner["score_all"]),
            "scenario_delays": winner["delays"],
            "reference_delays": ref_delays,
            "val_seeds": list(STAGE1_VAL_SEEDS),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }
        out_json.write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
        print(
            f"\nStage-1 winner: {winner['label']} (step={winner['step']:,}, score_all={winner['score_all']:.4f}) "
            f"-> copied to {out_zip} + {out_json}"
        )
        return

    stage2_cands, s1_scores_by_step = select_stage2_candidates(stage1_records)
    print(
        f"\nStage 2: evaluating {len(stage2_cands)} candidates for {run_name} "
        f"on fresh validation seeds {STAGE2_VAL_SEEDS[0]}..{STAGE2_VAL_SEEDS[-1]} ({len(SCENARIOS)*len(STAGE2_VAL_SEEDS)} ep/cand)..."
    )
    stage2_records = evaluate_candidates(
        stage2_cands,
        STAGE2_VAL_SEEDS,
        ref_delays,
        args.n_workers,
        stage1_scores_by_step=s1_scores_by_step,
    )
    stage2_csv = repo_root / "results" / f"reselect_stage2_{run_name}.csv"
    write_stage_csv(stage2_records, stage2_csv)

    winner = min(stage2_records, key=lambda r: float(r["score_all"]))
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(winner["path"], out_zip)
    out_meta = {
        "criterion": "val/score_all_stage2",
        "stage": 2,
        "selected_label": winner["label"],
        "source_checkpoint": winner["path"],
        "num_timesteps": int(winner["step"]),
        "obs_version": int(winner["obs_version"]),
        "stage1_score_all": float(winner["stage1_score_all"]) if winner.get("stage1_score_all") is not None else None,
        "stage2_score_all": float(winner["score_all"]),
        "scenario_delays": winner["delays"],
        "reference_delays": ref_delays,
        "stage1_seeds": list(STAGE1_VAL_SEEDS),
        "stage2_seeds": list(STAGE2_VAL_SEEDS),
        "stage2_candidates": [
            {
                "label": r["label"],
                "step": int(r["step"]),
                "stage1_score_all": r.get("stage1_score_all"),
                "stage2_score_all": float(r["score_all"]),
                "scenario_delays": r["delays"],
            }
            for r in stage2_records
        ],
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    out_json.write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    print(
        f"\nStage-2 winner ({run_name}): {winner['label']} (step={winner['step']:,}, "
        f"stage1={out_meta['stage1_score_all']:.4f}, stage2={out_meta['stage2_score_all']:.4f}) "
        f"-> copied to {out_zip} + {out_json}"
    )


if __name__ == "__main__":
    main()
