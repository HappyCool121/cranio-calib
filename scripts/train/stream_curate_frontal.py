"""Stream CelebAMask-HQ (human 19-class GT masks) + FairFace 1.25 multi-ethnic frontals for Run 3."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import cv2
from huggingface_hub import HfFileSystem
import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train"))

os.environ["CRANIO_CALIB_LANDMARK_BACKEND"] = "heuristic"

from audit_workbench import load_manifest, save_manifest  # noqa: E402
from cranio_calib.vision.frontal import extract_frontal_analysis  # noqa: E402
from cranio_calib.vision.geometry import compute_anthropometry  # noqa: E402
from cranio_calib.vision.neural_refine import (  # noqa: E402
    ensure_complete_frontal_22_landmarks,
)
from cranio_calib.vision.schemas import LandmarkPoint, LandmarkSet  # noqa: E402
from stream_curate import (  # noqa: E402
    DATA_ROOT,
    FAIRFACE_GENDERS,
    FAIRFACE_RACES,
    _decode_parquet_image,
    _fast_mp_pose_check,
    _resize_max_side,
    _save_sample,
    _sha256_bgr,
)

# Exact empirically verified 19-class bijection from `v-xchen-v/celebamask_hq` human label PNG -> BiSeNet CLS_*:
# 0:bg->0, 1:hair->17, 2:hat->18, 3:ear_r(earring)->9, 4:skin->1, 5:l_brow->2, 6:r_brow->3,
# 7:l_eye->4, 8:r_eye->5, 9:eye_g->6, 10:nose->10, 11:u_lip->12, 12:l_lip->13, 13:mouth->11,
# 14:cloth->16, 15:neck->14, 16:neck_l->15, 17:l_ear->7, 18:r_ear->8
CELEBAMASK_HQ_TO_BISENET_LUT = np.array(
    [0, 17, 18, 9, 1, 2, 3, 4, 5, 6, 10, 12, 13, 11, 16, 14, 15, 7, 8],
    dtype=np.uint8,
)


def decode_and_remap_celebamask_gt(label_cell: Any, target_hw: tuple[int, int]) -> np.ndarray | None:
    """Decode `(512, 512)` human ground-truth segmentation mask and remap to BiSeNet 19-class indices."""
    if isinstance(label_cell, dict) and label_cell.get("bytes"):
        arr = np.frombuffer(label_cell["bytes"], dtype=np.uint8)
        lbl = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    elif label_cell is not None:
        lbl = np.array(label_cell, dtype=np.uint8)
    else:
        return None
    if lbl is None:
        return None
    if lbl.ndim == 3:
        lbl = lbl[:, :, 0]
    lbl = np.clip(lbl, 0, 18).astype(np.uint8)
    remapped = CELEBAMASK_HQ_TO_BISENET_LUT[lbl]
    th, tw = target_hw
    if remapped.shape != (th, tw):
        remapped = cv2.resize(remapped, (tw, th), interpolation=cv2.INTER_NEAREST)
    return remapped


def _extract_complete_frontal_candidate(
    bgr: np.ndarray,
    seg_override: np.ndarray | None = None,
    max_abs_yaw: float = 16.5,
    max_abs_pitch: float = 16.5,
) -> tuple[bool, LandmarkSet | None, dict[str, Any]]:
    h, w = bgr.shape[:2]
    if min(h, w) < 160:
        return False, None, {}
    mp_det, mp_yaw, mp_pitch, _ = _fast_mp_pose_check(bgr)
    if (
        not mp_det
        or mp_yaw is None
        or abs(mp_yaw) > max_abs_yaw
        or (mp_pitch is not None and abs(mp_pitch) > max_abs_pitch)
    ):
        return False, None, {}

    try:
        front_lm, q, _, _ = extract_frontal_analysis(bgr, seg_override=seg_override)
    except Exception:  # noqa: BLE001
        return False, None, {}
    if front_lm is None or not q.front_detected:
        return False, None, {}
    if (
        q.yaw_deg is None
        or abs(q.yaw_deg) > max_abs_yaw
        or (q.pitch_deg is not None and abs(q.pitch_deg) > max_abs_pitch)
    ):
        return False, None, {}

    meas = compute_anthropometry(front_lm, None, q)
    fwhr = meas["fwhr"].value
    if fwhr is None or not (1.42 <= fwhr <= 2.60):
        return False, None, {}

    # Backfill complete 22 boundary keys (e.g. synthesized occluded ear_top/bot when ears are under hair)
    complete_22 = ensure_complete_frontal_22_landmarks(front_lm)
    merged_pts = dict(front_lm.points)
    merged_pts.update(complete_22)
    full_lm = front_lm.model_copy(update={"points": merged_pts})

    occ_keys = [k for k, p in complete_22.items() if p.occluded]
    meta = {
        "yaw_deg": q.yaw_deg,
        "pitch_deg": q.pitch_deg,
        "fwhr": round(fwhr, 2),
        "gt_human_mask": bool(seg_override is not None),
        "occluded_boundary_keys": occ_keys,
        "occluded_regions": q.occluded_regions,
    }
    return True, full_lm, meta


def upgrade_gold_front_and_stream_pilot_front(
    gold_cm_add_target: int = 12,
    pilot_cm_target: int = 76,
    pilot_ff_target: int = 74,
) -> None:
    fs = HfFileSystem()
    gold_dir = DATA_ROOT / "gold_front"
    pilot_dir = DATA_ROOT / "pilot_front"
    pilot_dir.mkdir(parents=True, exist_ok=True)

    gold_mf = gold_dir / "manifest.jsonl"
    gold_recs = load_manifest(gold_mf)
    seen_hashes: set[str] = {r["sha256"] for r in gold_recs if "sha256" in r}
    gold_by_sha: dict[str, dict[str, Any]] = {r["sha256"]: r for r in gold_recs if "sha256" in r}

    # 1. Ensure all existing verified gold_front records have all 22 boundary landmarks populated
    backfilled = 0
    for r in gold_recs:
        if r.get("audit_status") in ("approved", "adjusted_verified"):
            pts = {k: LandmarkPoint(**v) for k, v in r["landmarks"].items()}
            lm = LandmarkSet(
                view="front",
                image_width=int(r["width"]),
                image_height=int(r["height"]),
                facing="front",
                points=pts,
            )
            c22 = ensure_complete_frontal_22_landmarks(lm)
            added = False
            for k, pt in c22.items():
                if k not in r["landmarks"]:
                    r["landmarks"][k] = pt.model_dump()
                    added = True
            if added:
                backfilled += 1
    print(f"[Gold Front] Existing records={len(gold_recs)} (backfilled 22-pt ear keys on {backfilled} records)")

    # 2. Stream CelebAMask-HQ human-GT-mask portraits:
    #    - Upgrade any matching existing `approved` CelebAMask_HQ records in gold_front with human-GT outer contours
    #    - Add `gold_cm_add_target` new human-GT-mask records into gold_front (`pending` visual audit)
    #    - Stream `pilot_cm_target` disjoint human-GT-mask records into pilot_front (`pending` visual audit)
    cm_url = "datasets/v-xchen-v/celebamask_hq@refs/convert/parquet/default/train/0000.parquet"
    print(f"[1/2] Streaming v-xchen-v/celebamask_hq with remapped 19-class human GT masks...")
    pilot_recs: list[dict[str, Any]] = []
    if (pilot_dir / "manifest.jsonl").exists():
        pilot_recs = load_manifest(pilot_dir / "manifest.jsonl")
        for r in pilot_recs:
            seen_hashes.add(r["sha256"])

    gold_added = 0
    gold_upgraded = 0
    pilot_cm_count = sum(1 for r in pilot_recs if r["source"] == "CelebAMask_HQ_GT")

    with fs.open(cm_url, "rb") as fh:
        pf = pq.ParquetFile(fh)
        for rg_idx in range(pf.num_row_groups):
            if gold_added >= gold_cm_add_target and pilot_cm_count >= pilot_cm_target:
                break
            tbl = pf.read_row_group(rg_idx, columns=["image", "label"])
            for row in tbl.to_pylist():
                if gold_added >= gold_cm_add_target and pilot_cm_count >= pilot_cm_target:
                    break
                bgr_raw = _decode_parquet_image(row["image"])
                if bgr_raw is None:
                    continue
                bgr = _resize_max_side(bgr_raw, 512)
                sha = _sha256_bgr(bgr)

                # If this exact image is one of the 5 Run-0 CelebAMask_HQ images in gold_front and was unedited (`approved`),
                # upgrade its boundary initialization to the human-drawn polygon mask and mark `pending` for re-audit!
                if sha in gold_by_sha:
                    g_rec = gold_by_sha[sha]
                    if (
                        g_rec.get("source") == "CelebAMask_HQ"
                        and g_rec.get("audit_status") == "approved"
                        and not g_rec.get("teacher_meta", {}).get("gt_human_mask")
                    ):
                        gt_seg = decode_and_remap_celebamask_gt(row["label"], bgr.shape[:2])
                        if gt_seg is not None:
                            ok_f, full_lm, f_meta = _extract_complete_frontal_candidate(
                                bgr, seg_override=gt_seg
                            )
                            if ok_f and full_lm is not None:
                                g_rec["landmarks"] = {
                                    k: pt.model_dump() for k, pt in full_lm.points.items()
                                }
                                g_rec["teacher_meta"] = f_meta
                                g_rec["audit_status"] = "pending"
                                g_rec["audit_notes"] = "Upgraded to CelebAMask-HQ human GT polygon init for Run 3 audit"
                                gold_upgraded += 1
                    continue

                if sha in seen_hashes:
                    continue

                gt_seg = decode_and_remap_celebamask_gt(row["label"], bgr.shape[:2])
                if gt_seg is None:
                    continue
                ok_f, full_lm, f_meta = _extract_complete_frontal_candidate(bgr, seg_override=gt_seg)
                if not ok_f or full_lm is None:
                    continue

                seen_hashes.add(sha)
                demo = {"ethnicity": "CelebAMask_HQ"}
                # Interleave disjointly: every 5th clean GT portrait goes to gold_front holdout until quota met
                if gold_added < gold_cm_add_target and (gold_added + pilot_cm_count) % 5 == 0:
                    sid = f"gf_{len(gold_recs) + 1:03d}"
                    gold_recs.append(
                        _save_sample(
                            gold_dir, sid, bgr, full_lm, "CelebAMask_HQ_GT", demo, f_meta, sha
                        )
                    )
                    gold_added += 1
                elif pilot_cm_count < pilot_cm_target:
                    sid = f"pf_{len(pilot_recs) + 1:03d}"
                    pilot_recs.append(
                        _save_sample(
                            pilot_dir, sid, bgr, full_lm, "CelebAMask_HQ_GT", demo, f_meta, sha
                        )
                    )
                    pilot_cm_count += 1

    print(
        f"  CelebAMask-HQ GT -> gold_upgraded={gold_upgraded}, gold_added={gold_added}, pilot_cm={pilot_cm_count}"
    )

    # 3. Stream balanced 7-ethnicity FairFace 1.25/train frontals into pilot_front (zero overlap with gold_front!)
    print("[2/2] Streaming multi-ethnic FairFace 1.25/train/0000.parquet frontals...")
    ff_url = "datasets/HuggingFaceM4/FairFace@refs/convert/parquet/1.25/train/0000.parquet"
    race_counts = {r: 0 for r in FAIRFACE_RACES.values()}
    for r in pilot_recs:
        eth = r.get("demographics", {}).get("ethnicity")
        if eth in race_counts:
            race_counts[eth] += 1
    per_race_cap = max(11, (pilot_ff_target + 6) // 7)
    pilot_ff_count = sum(race_counts.values())

    with fs.open(ff_url, "rb") as fh:
        pf = pq.ParquetFile(fh)
        for rg_idx in range(pf.num_row_groups):
            if pilot_ff_count >= pilot_ff_target:
                break
            tbl = pf.read_row_group(rg_idx, columns=["image", "race", "gender", "age"])
            for row in tbl.to_pylist():
                if pilot_ff_count >= pilot_ff_target:
                    break
                race = FAIRFACE_RACES.get(int(row["race"]), "Unknown")
                if race in race_counts and race_counts[race] >= per_race_cap:
                    continue
                bgr_raw = _decode_parquet_image(row["image"])
                if bgr_raw is None:
                    continue
                bgr = _resize_max_side(bgr_raw, 512)
                sha = _sha256_bgr(bgr)
                if sha in seen_hashes:
                    continue
                ok_f, full_lm, f_meta = _extract_complete_frontal_candidate(bgr, seg_override=None)
                if not ok_f or full_lm is None:
                    continue
                seen_hashes.add(sha)
                gender = FAIRFACE_GENDERS.get(int(row["gender"]), "Unknown")
                demo = {"ethnicity": race, "gender": gender, "age_bin": int(row["age"])}
                sid = f"pf_{len(pilot_recs) + 1:03d}"
                pilot_recs.append(
                    _save_sample(
                        pilot_dir, sid, bgr, full_lm, "FairFace_1.25_train", demo, f_meta, sha
                    )
                )
                if race in race_counts:
                    race_counts[race] += 1
                pilot_ff_count += 1

    save_manifest(gold_mf, gold_recs)
    save_manifest(pilot_dir / "manifest.jsonl", pilot_recs)

    gold_shas = {r["sha256"] for r in gold_recs}
    pilot_shas = {r["sha256"] for r in pilot_recs}
    assert len(gold_shas & pilot_shas) == 0, "FATAL: SHA-256 overlap between gold_front and pilot_front!"
    print(
        f"[Done] gold_front={len(gold_recs)} | pilot_front={len(pilot_recs)} (FairFace races={race_counts}) | overlap=0"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold-cm-add", type=int, default=12)
    parser.add_argument("--pilot-cm", type=int, default=76)
    parser.add_argument("--pilot-ff", type=int, default=74)
    args = parser.parse_args()
    upgrade_gold_front_and_stream_pilot_front(
        gold_cm_add_target=args.gold_cm_add,
        pilot_cm_target=args.pilot_cm,
        pilot_ff_target=args.pilot_ff,
    )


if __name__ == "__main__":
    main()
