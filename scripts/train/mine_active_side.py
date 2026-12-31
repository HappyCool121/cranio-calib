"""Active-Learning Epistemic Uncertainty & Demographic Diversity Miner for Run 2 Hard Lateral Profiles."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

from huggingface_hub import HfFileSystem
import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train"))

os.environ["CRANIO_CALIB_LANDMARK_BACKEND"] = "heuristic"

from audit_workbench import load_manifest  # noqa: E402
from cranio_calib.vision.neural_refine import predict_profile_onnx_raw  # noqa: E402
from stream_curate import (  # noqa: E402
    DATA_ROOT,
    FAIRFACE_GENDERS,
    FAIRFACE_RACES,
    _decode_parquet_image,
    _fast_mp_pose_check,
    _is_clean_genuine_side_profile,
    _resize_max_side,
    _save_sample,
    _sha256_bgr,
)


def _existing_shas() -> set[str]:
    shas: set[str] = set()
    for split in ("gold_side", "gold_front", "pilot_side"):
        mf = DATA_ROOT / split / "manifest.jsonl"
        if mf.exists():
            for r in load_manifest(mf):
                if r.get("sha256"):
                    shas.add(r["sha256"])
    return shas


def _score_active_candidate(
    bgr: np.ndarray,
    heur_lm: Any,
    s_meta: dict[str, Any],
    ethnicity: str,
) -> float:
    """
    Score epistemic uncertainty & hard-slice priority using v1 ONNX vs Heuristic disagreement,
    occlusion boundary entropy, TTA jitter, and target demographic enrichment.
    """
    facing_right = heur_lm.facing != "left"
    pred = predict_profile_onnx_raw(bgr, facing_right=facing_right, heuristic_lm=heur_lm)
    na_me = max(28.0, float(s_meta.get("na_me_px", 100.0)))

    gon_disagree = 0.0
    mean_disagree = 0.0
    occ_entropy = 0.0
    low_conf_score = 0.0

    if pred is not None:
        xy_v1, conf_v1, occ_v1 = pred
        h_gon = heur_lm.points["gonion_side"]
        gon_disagree = math.hypot(float(xy_v1[13, 0]) - h_gon.x, float(xy_v1[13, 1]) - h_gon.y) / na_me
        all_d = []
        for idx, pid in enumerate(
            ("forehead_sup", "glabella_side", "nasion_side", "subnasale_side", "pogonion_side", "menton_side", "gonion_side", "porion_side")
        ):
            k_map = [0, 1, 2, 6, 11, 12, 13, 15][idx]
            hp = heur_lm.points[pid]
            all_d.append(math.hypot(float(xy_v1[k_map, 0]) - hp.x, float(xy_v1[k_map, 1]) - hp.y) / na_me)
        mean_disagree = float(np.mean(all_d))
        # Binary entropy / ambiguity on ear & ramus occlusion probabilities (13:gonion, 14:articulare, 15:porion)
        for k_occ in (13, 14, 15):
            p = float(np.clip(occ_v1[k_occ], 0.02, 0.98))
            occ_entropy += -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))
        low_conf_score = float(1.0 - np.mean(conf_v1))

    has_pre_occ = 1.0 if any(pt.occluded for pt in heur_lm.points.values()) else 0.0
    low_ear = 1.0 if int(s_meta.get("ear_px", 50)) < 25 else 0.0
    zoomed_out = 1.0 if float(s_meta.get("skin_area_frac", 0.25)) < 0.16 else 0.0
    eth_boost = (
        1.45
        if ethnicity in ("Southeast Asian", "East Asian", "Middle Eastern", "Black", "Latino_Hispanic", "Indian")
        else 0.85
    )

    score = (
        2.2 * min(0.45, gon_disagree)
        + 1.8 * min(0.30, mean_disagree)
        + 0.45 * occ_entropy
        + 0.8 * low_conf_score
        + 0.65 * (has_pre_occ + 0.5 * low_ear)
        + 0.45 * zoomed_out
        + 0.08 * float(s_meta.get("tta_disp_pct", 0.0))
    ) * eth_boost
    return round(float(score), 4)


def mine_run2_hard_side(target_count: int = 160) -> None:
    fs = HfFileSystem()
    seen = _existing_shas()
    print(f"[Active Miner] Loaded {len(seen)} existing SHA-256 hashes (strictly excluded)")

    out_dir = DATA_ROOT / "run2_hard_side"
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[float, Any, Any, str, dict[str, Any], dict[str, Any], str]] = []
    eth_counts: dict[str, int] = {r: 0 for r in FAIRFACE_RACES.values()}

    # Stream FairFace 1.25/train shard 0001 (completely untouched in Run 0/1!) + shard 0000 deeper rows
    shards = [
        ("FairFace_1.25_train1", "datasets/HuggingFaceM4/FairFace@refs/convert/parquet/1.25/train/0001.parquet", 150),
    ]

    for src_tag, pq_url, pool_cap in shards:
        if len(candidates) >= pool_cap:
            break
        print(f"[Active Miner] Scanning {src_tag} for high-uncertainty lateral profiles...")
        with fs.open(pq_url, "rb") as fh:
            pf = pq.ParquetFile(fh)
            for rg_idx in range(pf.num_row_groups):
                if len(candidates) >= pool_cap:
                    break
                tbl = pf.read_row_group(rg_idx, columns=["image", "race", "gender", "age"])
                for row in tbl.to_pylist():
                    if len(candidates) >= pool_cap:
                        break
                    race = FAIRFACE_RACES.get(int(row["race"]), "Unknown")
                    # Keep demographic pool balanced (cap any single race at 46 in pool)
                    if eth_counts.get(race, 0) >= 46:
                        continue
                    bgr = _decode_parquet_image(row["image"])
                    if bgr is None:
                        continue
                    bgr = _resize_max_side(bgr, 512)
                    sha = _sha256_bgr(bgr)
                    if sha in seen:
                        continue
                    mp_pre = _fast_mp_pose_check(bgr)
                    ok_s, side_lm, s_meta = _is_clean_genuine_side_profile(bgr, mp_pre=mp_pre)
                    if not ok_s or side_lm is None:
                        continue
                    seen.add(sha)
                    gender = FAIRFACE_GENDERS.get(int(row["gender"]), "Unknown")
                    demo = {"ethnicity": race, "gender": gender, "age_bin": int(row["age"])}
                    acq = _score_active_candidate(bgr, side_lm, s_meta, race)
                    s_meta["active_score"] = acq
                    candidates.append((acq, bgr, side_lm, src_tag, demo, s_meta, sha))
                    eth_counts[race] = eth_counts.get(race, 0) + 1

    # Also mine 24 multi-pitch profiles from untouched StevenLe456/head-pose shard 0001.parquet (different subjects!)
    print("[Active Miner] Scanning StevenLe456/head-pose (train/0001.parquet, new subjects)...")
    hp1_url = "datasets/StevenLe456/head-pose@refs/convert/parquet/default/train/0001.parquet"
    hp_added = 0
    with fs.open(hp1_url, "rb") as fh:
        pf = pq.ParquetFile(fh)
        for rg_idx in range(min(3, pf.num_row_groups)):
            if hp_added >= 28:
                break
            tbl = pf.read_row_group(rg_idx, columns=["x", "y"])
            for row in tbl.to_pylist()[::9]:
                if hp_added >= 28:
                    break
                bgr = _decode_parquet_image(row["x"])
                if bgr is None:
                    continue
                bgr = _resize_max_side(bgr, 512)
                sha = _sha256_bgr(bgr)
                if sha in seen:
                    continue
                mp_pre = _fast_mp_pose_check(bgr)
                ok_s, side_lm, s_meta = _is_clean_genuine_side_profile(bgr, mp_pre=mp_pre)
                if not ok_s or side_lm is None:
                    continue
                seen.add(sha)
                demo = {"ethnicity": "Multi_HeadPose_S2", "pose_label": row.get("y")}
                acq = _score_active_candidate(bgr, side_lm, s_meta, "Multi_HeadPose_S2")
                s_meta["active_score"] = acq
                candidates.append((acq, bgr, side_lm, "HeadPose_S2", demo, s_meta, sha))
                hp_added += 1

    # Rank by highest active-learning uncertainty score and materialize top `target_count`
    candidates.sort(key=lambda t: t[0], reverse=True)
    selected = candidates[:target_count]
    recs = []
    dist_eth: dict[str, int] = {}
    for idx, (acq, bgr, side_lm, src_tag, demo, s_meta, sha) in enumerate(selected, start=1):
        sid = f"r2s_{idx:03d}"
        recs.append(_save_sample(out_dir, sid, bgr, side_lm, src_tag, demo, s_meta, sha))
        et = demo.get("ethnicity", "Unknown")
        dist_eth[et] = dist_eth.get(et, 0) + 1

    mf = out_dir / "manifest.jsonl"
    with mf.open("w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")

    print(f"[Active Miner Done] Pool={len(candidates)} -> Selected top {len(recs)} hard profiles -> {mf}")
    print(f"  Demographic breakdown: {dist_eth}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=160)
    args = parser.parse_args()
    mine_run2_hard_side(args.target)


if __name__ == "__main__":
    main()
