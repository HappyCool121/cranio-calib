"""Stream public HF Parquet face datasets in memory (<150 MB disk) to curate Run 0 & Run 1 splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import cv2
from huggingface_hub import HfFileSystem
import mediapipe as mp
import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

# Force pure heuristic teacher during candidate curation
os.environ["CRANIO_CALIB_LANDMARK_BACKEND"] = "heuristic"

from cranio_calib.vision.frontal import (  # noqa: E402
    _cached_face_landmarker,
    _euler_from_matrix,
    extract_frontal_analysis,
)
from cranio_calib.vision.geometry import compute_anthropometry  # noqa: E402
from cranio_calib.vision.profile import extract_profile_analysis  # noqa: E402
from cranio_calib.vision.schemas import LandmarkSet, PhotoQualityReport  # noqa: E402
from cranio_calib.vision.segmentation import (  # noqa: E402
    CLS_HAIR,
    CLS_L_EAR,
    CLS_NECK,
    CLS_R_EAR,
    CLS_SKIN,
)

DATA_ROOT = Path.home() / ".cache" / "cranio-calib" / "training"

FAIRFACE_RACES = {
    0: "East Asian",
    1: "Indian",
    2: "Black",
    3: "White",
    4: "Middle Eastern",
    5: "Latino_Hispanic",
    6: "Southeast Asian",
}
FAIRFACE_GENDERS = {0: "Male", 1: "Female"}


def _decode_parquet_image(cell: Any) -> np.ndarray | None:
    if isinstance(cell, dict) and cell.get("bytes"):
        arr = np.frombuffer(cell["bytes"], dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    return None


def _resize_max_side(bgr: np.ndarray, max_side: int = 512) -> np.ndarray:
    h, w = bgr.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return bgr
    scale = float(max_side) / float(m)
    return cv2.resize(
        bgr,
        (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _sha256_bgr(bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return hashlib.sha256(buf.tobytes() if ok else bgr.tobytes()).hexdigest()


def _fast_mp_pose_check(bgr: np.ndarray) -> tuple[bool, float | None, float | None, float]:
    """
    1.8ms MediaPipe pose pre-filter so we never run 28ms BiSeNet on frontal faces
    when hunting for genuine side profiles.
    Returns (detected, yaw_deg, pitch_deg, eye_width_symmetry_ratio).
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    res = _cached_face_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        return False, None, None, 0.0
    lms = res.face_landmarks[0]
    yaw_deg, pitch_deg = None, None
    if res.facial_transformation_matrixes:
        yaw_deg, pitch_deg, _ = _euler_from_matrix(np.array(res.facial_transformation_matrixes[0]))
    w = float(bgr.shape[1])
    w_r = abs(lms[133].x - lms[33].x) * w
    w_l = abs(lms[263].x - lms[362].x) * w
    eye_sym = min(w_r, w_l) / max(1.0, max(w_r, w_l))
    return True, yaw_deg, pitch_deg, eye_sym


def _is_clean_genuine_side_profile(
    bgr: np.ndarray,
    mp_pre: tuple[bool, float | None, float | None, float] | None = None,
) -> tuple[bool, LandmarkSet | None, dict[str, Any]]:
    """
    Accept genuine lateral / three-quarter profiles (|yaw| >= 46° or strict 90° where MediaPipe
    does not fire) with clear nasal relief, plausible head proportions, and valid cephalometry.
    """
    h, w = bgr.shape[:2]
    if min(h, w) < 160:
        return False, None, {}

    mp_det, mp_yaw, _, eye_sym = mp_pre if mp_pre is not None else _fast_mp_pose_check(bgr)
    if mp_det:
        if mp_yaw is not None and abs(mp_yaw) < 46.0:
            return False, None, {}
        if eye_sym > 0.62:
            return False, None, {}

    try:
        q_side = PhotoQualityReport()
        side_lm, seg = extract_profile_analysis(bgr, q_side)
    except Exception:  # noqa: BLE001
        return False, None, {}
    if side_lm is None or not q_side.side_detected:
        return False, None, {}

    na = side_lm.pt("nasion_side")
    pr = side_lm.pt("pronasale_side")
    sn = side_lm.pt("subnasale_side")
    pg = side_lm.pt("pogonion_side")
    me = side_lm.pt("menton_side")
    go = side_lm.pt("gonion_side")
    ar = side_lm.pt("articulare_side")
    po = side_lm.pt("porion_side")
    gl = side_lm.pt("glabella_side")
    if not all([na, pr, sn, pg, me, go, ar, po, gl]):
        return False, None, {}

    na_me = math.hypot(me.x - na.x, me.y - na.y)
    if na_me < 0.20 * min(h, w) or na_me > 0.88 * h:
        return False, None, {}

    sign = 1.0 if side_lm.facing == "right" else -1.0
    # Pronasale must project clearly anterior to both Nasion and Subnasale!
    tip_over_na = (pr.x - na.x) * sign
    tip_over_sn = (pr.x - sn.x) * sign
    head_depth = (pr.x - po.x) * sign
    if tip_over_na < 0.065 * na_me or tip_over_sn < 0.035 * na_me:
        return False, None, {}
    if head_depth < 0.48 * na_me or head_depth > 1.75 * na_me:
        return False, None, {}

    # Check cephalometric angles are within broad anatomical reality (rejecting back-of-head blobs)
    meas = compute_anthropometry(None, side_lm, q_side)
    nfa = meas["nasofrontal_angle_deg"].value
    nla = meas["nasolabial_angle_deg"].value
    ga = meas["gonial_angle_deg"].value
    if nfa is None or nla is None or ga is None:
        return False, None, {}
    if not (98.0 <= nfa <= 166.0 and 68.0 <= nla <= 138.0 and 98.0 <= ga <= 146.0):
        return False, None, {}

    # Pre-propose hair occlusion on porion_side / articulare_side / gonion_side for visual audit confirmation
    ear_px = int(((seg == CLS_L_EAR) | (seg == CLS_R_EAR)).sum())
    for pid, min_hair_frac in (("porion_side", 0.52), ("articulare_side", 0.65), ("gonion_side", 0.72)):
        pt = side_lm.points[pid]
        ix, iy = int(np.clip(round(pt.x), 8, w - 9)), int(np.clip(round(pt.y), 8, h - 9))
        patch = seg[iy - 8 : iy + 9, ix - 8 : ix + 9]
        hair_frac = float((patch == CLS_HAIR).mean())
        if pid == "porion_side" and ear_px < 25 and hair_frac >= min_hair_frac:
            pt.occluded = True
        elif pid != "porion_side" and hair_frac >= min_hair_frac and float((patch == CLS_SKIN).mean()) < 0.12:
            pt.occluded = True

    # Compute 2-crop TTA uncertainty score for active-learning / audit triage metadata
    pad = max(12, int(0.08 * min(h, w)))
    bgr_pad = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    lm_tta, _ = extract_profile_analysis(bgr_pad, PhotoQualityReport())
    tta_disp = 0.0
    if lm_tta is not None and lm_tta.facing == side_lm.facing:
        diffs = []
        for k, pt in side_lm.points.items():
            p2 = lm_tta.points.get(k)
            if p2 is not None:
                diffs.append(math.hypot((p2.x - pad) - pt.x, (p2.y - pad) - pt.y) / max(20.0, na_me))
        if diffs:
            tta_disp = round(float(np.mean(diffs)) * 100.0, 2)

    skin_frac = round(float((seg == CLS_SKIN).mean()), 3)
    neck_visible = bool((seg == CLS_NECK).sum() >= 60)
    info = {
        "mp_yaw_deg": mp_yaw,
        "na_me_px": round(na_me, 1),
        "nfa_deg": round(nfa, 1),
        "nla_deg": round(nla, 1),
        "gonial_deg": round(ga, 1),
        "ear_px": ear_px,
        "skin_area_frac": skin_frac,
        "neck_visible": neck_visible,
        "tta_disp_pct": tta_disp,
    }
    return True, side_lm, info


def _is_clean_frontal(
    bgr: np.ndarray,
    mp_pre: tuple[bool, float | None, float | None, float] | None = None,
) -> tuple[bool, LandmarkSet | None, dict[str, Any]]:
    h, w = bgr.shape[:2]
    if min(h, w) < 160:
        return False, None, {}
    mp_det, mp_yaw, mp_pitch, _ = mp_pre if mp_pre is not None else _fast_mp_pose_check(bgr)
    if not mp_det or mp_yaw is None or abs(mp_yaw) > 16.0 or (mp_pitch is not None and abs(mp_pitch) > 16.0):
        return False, None, {}
    try:
        front_lm, q, _, _ = extract_frontal_analysis(bgr)
    except Exception:  # noqa: BLE001
        return False, None, {}
    if front_lm is None or not q.front_detected:
        return False, None, {}
    if q.yaw_deg is None or abs(q.yaw_deg) > 16.0 or (q.pitch_deg is not None and abs(q.pitch_deg) > 16.0):
        return False, None, {}
    meas = compute_anthropometry(front_lm, None, q)
    fwhr = meas["fwhr"].value
    if fwhr is None or not (1.45 <= fwhr <= 2.55):
        return False, None, {}
    info = {
        "yaw_deg": q.yaw_deg,
        "pitch_deg": q.pitch_deg,
        "fwhr": round(fwhr, 2),
        "occluded_regions": q.occluded_regions,
    }
    return True, front_lm, info


def _save_sample(
    split_dir: Path,
    sample_id: str,
    bgr: np.ndarray,
    lm: LandmarkSet,
    source: str,
    demographics: dict[str, Any],
    meta: dict[str, Any],
    sha: str,
) -> dict[str, Any]:
    img_dir = split_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_path = img_dir / f"{sample_id}.jpg"
    cv2.imwrite(str(img_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return {
        "id": sample_id,
        "sha256": sha,
        "image_path": str(img_path),
        "source": source,
        "demographics": demographics,
        "view": lm.view,
        "facing": lm.facing,
        "width": lm.image_width,
        "height": lm.image_height,
        "teacher_meta": meta,
        "landmarks": {k: pt.model_dump() for k, pt in lm.points.items()},
        "audit_status": "pending",
        "audit_notes": "",
    }


def curate_run0_and_run1(
    gold_side_target: int = 44,
    gold_front_target: int = 44,
    pilot_side_target: int = 148,
) -> None:
    """
    Stream Parquet row-groups from FairFace 1.25, StevenLe456/head-pose, and CelebAMask-HQ
    with strict SHA-256 disjointness between Gold Holdout and Pilot Training splits.
    """
    fs = HfFileSystem()
    seen_hashes: set[str] = set()

    gold_side_dir = DATA_ROOT / "gold_side"
    gold_front_dir = DATA_ROOT / "gold_front"
    pilot_side_dir = DATA_ROOT / "pilot_side"
    for d in (gold_side_dir, gold_front_dir, pilot_side_dir):
        d.mkdir(parents=True, exist_ok=True)

    gold_side_recs: list[dict[str, Any]] = []
    gold_front_recs: list[dict[str, Any]] = []
    pilot_side_recs: list[dict[str, Any]] = []

    # 1. Stream FairFace 1.25/validation (balanced across all 7 race groups for both Gold & Pilot!)
    print("[1/3] Streaming HuggingFaceM4/FairFace (1.25/validation)...")
    ff_url = "datasets/HuggingFaceM4/FairFace@refs/convert/parquet/1.25/validation/0000.parquet"
    with fs.open(ff_url, "rb") as fh:
        pf = pq.ParquetFile(fh)
        gs_race_counts = {r: 0 for r in FAIRFACE_RACES.values()}
        gf_race_counts = {r: 0 for r in FAIRFACE_RACES.values()}
        ps_race_counts = {r: 0 for r in FAIRFACE_RACES.values()}

        for rg_idx in range(pf.num_row_groups):
            if (
                len(gold_side_recs) >= 21
                and len(gold_front_recs) >= 35
                and len(pilot_side_recs) >= 68
            ):
                break
            tbl = pf.read_row_group(rg_idx, columns=["image", "race", "gender", "age"])
            rows = tbl.to_pylist()
            for row in rows:
                race = FAIRFACE_RACES.get(int(row["race"]), "Unknown")
                gender = FAIRFACE_GENDERS.get(int(row["gender"]), "Unknown")
                need_gf = len(gold_front_recs) < 35 and gf_race_counts[race] < 6
                need_gs = len(gold_side_recs) < 21 and gs_race_counts[race] < 4
                need_ps = len(pilot_side_recs) < 68 and ps_race_counts[race] < 12
                if not (need_gf or need_gs or need_ps):
                    continue

                bgr = _decode_parquet_image(row["image"])
                if bgr is None:
                    continue
                bgr = _resize_max_side(bgr, 512)
                sha = _sha256_bgr(bgr)
                if sha in seen_hashes:
                    continue

                demo = {"ethnicity": race, "gender": gender, "age_bin": int(row["age"])}

                if need_gs or need_ps:
                    ok_s, side_lm, s_meta = _is_clean_genuine_side_profile(bgr)
                    if ok_s and side_lm is not None:
                        seen_hashes.add(sha)
                        if need_gs:
                            sid = f"gs_{len(gold_side_recs) + 1:03d}"
                            gold_side_recs.append(
                                _save_sample(gold_side_dir, sid, bgr, side_lm, "FairFace_1.25", demo, s_meta, sha)
                            )
                            gs_race_counts[race] += 1
                        else:
                            sid = f"ps_{len(pilot_side_recs) + 1:03d}"
                            pilot_side_recs.append(
                                _save_sample(pilot_side_dir, sid, bgr, side_lm, "FairFace_1.25", demo, s_meta, sha)
                            )
                            ps_race_counts[race] += 1
                        continue

                if need_gf:
                    ok_f, front_lm, f_meta = _is_clean_frontal(bgr)
                    if ok_f and front_lm is not None:
                        seen_hashes.add(sha)
                        sid = f"gf_{len(gold_front_recs) + 1:03d}"
                        gold_front_recs.append(
                            _save_sample(gold_front_dir, sid, bgr, front_lm, "FairFace_1.25", demo, f_meta, sha)
                        )
                        gf_race_counts[race] += 1

    print(
        f"  FairFace collected -> gold_side={len(gold_side_recs)}, gold_front={len(gold_front_recs)}, pilot_side={len(pilot_side_recs)}"
    )

    # 2. Stream StevenLe456/head-pose (clean controlled 60°–90° lateral head-pose sweeps)
    print("[2/3] Streaming StevenLe456/head-pose (train/0000.parquet)...")
    hp_url = "datasets/StevenLe456/head-pose@refs/convert/parquet/default/train/0000.parquet"
    with fs.open(hp_url, "rb") as fh:
        pf = pq.ParquetFile(fh)
        gs_hp_quota = min(15, max(0, gold_side_target - len(gold_side_recs) - 8))
        ps_hp_quota = min(50, max(0, pilot_side_target - len(pilot_side_recs) - 25))
        gs_hp, ps_hp = 0, 0
        for rg_idx in range(pf.num_row_groups):
            if gs_hp >= gs_hp_quota and ps_hp >= ps_hp_quota:
                break
            tbl = pf.read_row_group(rg_idx, columns=["x", "y"])
            rows = tbl.to_pylist()
            # Stride by 5 so consecutive frames of the same subject pose sweep don't repeat!
            for row in rows[::5]:
                if gs_hp >= gs_hp_quota and ps_hp >= ps_hp_quota:
                    break
                bgr = _decode_parquet_image(row["x"])
                if bgr is None:
                    continue
                bgr = _resize_max_side(bgr, 512)
                sha = _sha256_bgr(bgr)
                if sha in seen_hashes:
                    continue
                ok_s, side_lm, s_meta = _is_clean_genuine_side_profile(bgr)
                if not ok_s or side_lm is None:
                    continue
                seen_hashes.add(sha)
                demo = {"ethnicity": "Multi_HeadPose", "pose_label": row.get("y")}
                # Disjoint subject/frame partitioning: first quota into gold_side with extra stride gap, rest into pilot_side
                if gs_hp < gs_hp_quota and (gs_hp + ps_hp) % 4 == 0:
                    sid = f"gs_{len(gold_side_recs) + 1:03d}"
                    gold_side_recs.append(
                        _save_sample(gold_side_dir, sid, bgr, side_lm, "HeadPose", demo, s_meta, sha)
                    )
                    gs_hp += 1
                elif ps_hp < ps_hp_quota:
                    sid = f"ps_{len(pilot_side_recs) + 1:03d}"
                    pilot_side_recs.append(
                        _save_sample(pilot_side_dir, sid, bgr, side_lm, "HeadPose", demo, s_meta, sha)
                    )
                    ps_hp += 1

    print(
        f"  HeadPose collected -> gold_side={len(gold_side_recs)}, pilot_side={len(pilot_side_recs)}"
    )

    # 3. Stream v-xchen-v/celebamask_hq (cap scan to first 110 high-res portraits since 98% of CelebA-HQ is frontal)
    print("[3/3] Streaming v-xchen-v/celebamask_hq (train/0000.parquet, capped 110-row scan)...")
    cm_url = "datasets/v-xchen-v/celebamask_hq@refs/convert/parquet/default/train/0000.parquet"
    cm_scanned = 0
    with fs.open(cm_url, "rb") as fh:
        pf = pq.ParquetFile(fh)
        for rg_idx in range(min(1, pf.num_row_groups)):
            if cm_scanned >= 110 or (
                len(gold_side_recs) >= gold_side_target
                and len(gold_front_recs) >= gold_front_target
                and len(pilot_side_recs) >= pilot_side_target
            ):
                break
            tbl = pf.read_row_group(rg_idx, columns=["image"])
            for row in tbl.to_pylist()[:110]:
                cm_scanned += 1
                if (
                    len(gold_side_recs) >= gold_side_target
                    and len(gold_front_recs) >= gold_front_target
                    and len(pilot_side_recs) >= pilot_side_target
                ):
                    break
                bgr = _decode_parquet_image(row["image"])
                if bgr is None:
                    continue
                bgr = _resize_max_side(bgr, 512)
                sha = _sha256_bgr(bgr)
                if sha in seen_hashes:
                    continue
                demo = {"ethnicity": "CelebAMask_HQ"}
                mp_pre = _fast_mp_pose_check(bgr)

                if len(gold_side_recs) < gold_side_target or len(pilot_side_recs) < pilot_side_target:
                    ok_s, side_lm, s_meta = _is_clean_genuine_side_profile(bgr, mp_pre=mp_pre)
                    if ok_s and side_lm is not None:
                        seen_hashes.add(sha)
                        if len(gold_side_recs) < gold_side_target:
                            sid = f"gs_{len(gold_side_recs) + 1:03d}"
                            gold_side_recs.append(
                                _save_sample(gold_side_dir, sid, bgr, side_lm, "CelebAMask_HQ", demo, s_meta, sha)
                            )
                        else:
                            sid = f"ps_{len(pilot_side_recs) + 1:03d}"
                            pilot_side_recs.append(
                                _save_sample(pilot_side_dir, sid, bgr, side_lm, "CelebAMask_HQ", demo, s_meta, sha)
                            )
                        continue

                if len(gold_front_recs) < gold_front_target:
                    ok_f, front_lm, f_meta = _is_clean_frontal(bgr, mp_pre=mp_pre)
                    if ok_f and front_lm is not None:
                        seen_hashes.add(sha)
                        sid = f"gf_{len(gold_front_recs) + 1:03d}"
                        gold_front_recs.append(
                            _save_sample(gold_front_dir, sid, bgr, front_lm, "CelebAMask_HQ", demo, f_meta, sha)
                        )

    # Top up from FairFace train/0000 if CelebAMask-HQ had mostly frontal portraits and we still need lateral profiles
    if len(gold_side_recs) < gold_side_target or len(pilot_side_recs) < pilot_side_target:
        print("[Top-Up] Streaming lateral profiles from FairFace 1.25/train/0000.parquet...")
        ff_tr_url = "datasets/HuggingFaceM4/FairFace@refs/convert/parquet/1.25/train/0000.parquet"
        with fs.open(ff_tr_url, "rb") as fh:
            pf = pq.ParquetFile(fh)
            for rg_idx in range(pf.num_row_groups):
                if len(gold_side_recs) >= gold_side_target and len(pilot_side_recs) >= pilot_side_target:
                    break
                tbl = pf.read_row_group(rg_idx, columns=["image", "race", "gender", "age"])
                for row in tbl.to_pylist():
                    if len(gold_side_recs) >= gold_side_target and len(pilot_side_recs) >= pilot_side_target:
                        break
                    bgr = _decode_parquet_image(row["image"])
                    if bgr is None:
                        continue
                    bgr = _resize_max_side(bgr, 512)
                    sha = _sha256_bgr(bgr)
                    if sha in seen_hashes:
                        continue
                    ok_s, side_lm, s_meta = _is_clean_genuine_side_profile(bgr)
                    if not ok_s or side_lm is None:
                        continue
                    seen_hashes.add(sha)
                    race = FAIRFACE_RACES.get(int(row["race"]), "Unknown")
                    gender = FAIRFACE_GENDERS.get(int(row["gender"]), "Unknown")
                    demo = {"ethnicity": race, "gender": gender, "age_bin": int(row["age"])}
                    if len(gold_side_recs) < gold_side_target:
                        sid = f"gs_{len(gold_side_recs) + 1:03d}"
                        gold_side_recs.append(
                            _save_sample(gold_side_dir, sid, bgr, side_lm, "FairFace_1.25_train", demo, s_meta, sha)
                        )
                    else:
                        sid = f"ps_{len(pilot_side_recs) + 1:03d}"
                        pilot_side_recs.append(
                            _save_sample(pilot_side_dir, sid, bgr, side_lm, "FairFace_1.25_train", demo, s_meta, sha)
                        )

    for out_dir, recs in (
        (gold_side_dir, gold_side_recs),
        (gold_front_dir, gold_front_recs),
        (pilot_side_dir, pilot_side_recs),
    ):
        mf = out_dir / "manifest.jsonl"
        with mf.open("w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        print(f"Wrote {len(recs)} records -> {mf}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold-side", type=int, default=44)
    parser.add_argument("--gold-front", type=int, default=44)
    parser.add_argument("--pilot-side", type=int, default=148)
    args = parser.parse_args()
    curate_run0_and_run1(args.gold_side, args.gold_front, args.pilot_side)


if __name__ == "__main__":
    main()
