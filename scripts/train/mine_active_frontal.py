"""Active-Learning Epistemic Uncertainty & Occlusion-Frontier Miner for Run 4 Frontal Portraits."""

from __future__ import annotations

import argparse
import json
import math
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

from audit_workbench import load_manifest  # noqa: E402
from cranio_calib.vision.neural_refine import (  # noqa: E402
    FRONTAL_BOUNDARY_IDS,
    predict_frontal_onnx_raw,
)
from cranio_calib.vision.segmentation import (  # noqa: E402
    CLS_CLOTH,
    CLS_HAIR,
    CLS_HAT,
    CLS_NECK,
    CLS_SKIN,
    parse_face_semantics,
)
from stream_curate import (  # noqa: E402
    DATA_ROOT,
    FAIRFACE_GENDERS,
    FAIRFACE_RACES,
    _decode_parquet_image,
    _resize_max_side,
    _save_sample,
    _sha256_bgr,
)
from stream_curate_frontal import (  # noqa: E402
    _extract_complete_frontal_candidate,
    decode_and_remap_celebamask_gt,
)


def _existing_shas() -> set[str]:
    shas: set[str] = set()
    for split in ("gold_side", "gold_front", "pilot_side", "run2_hard_side", "pilot_front"):
        mf = DATA_ROOT / split / "manifest.jsonl"
        if mf.exists():
            for r in load_manifest(mf):
                if r.get("sha256"):
                    shas.add(r["sha256"])
    return shas


def _preclean_submental_neck_proposal(
    bgr: np.ndarray,
    full_lm: Any,
    seg_hint: np.ndarray | None = None,
) -> Any:
    """
    Pre-place pending training proposal `neck_r` / `neck_l` strictly below `menton` on connected
    sub-mental `CLS_NECK` flanks (without clamping upper-helix `ear_outer` anatomy).
    """
    h, w = bgr.shape[:2]
    seg = seg_hint if seg_hint is not None else parse_face_semantics(bgr)
    pts = dict(full_lm.points)
    me = pts["menton"]
    gl, sn = pts["glabella"], pts["subnasale"]
    go_r, go_l = pts["gonion_r"], pts["gonion_l"]
    zy_r, zy_l = pts["zygo_r"], pts["zygo_l"]
    mid_h = max(24.0, math.hypot(sn.x - gl.x, sn.y - gl.y))
    bigon_w = max(30.0, go_l.x - go_r.x)
    bizygo_w = max(40.0, zy_l.x - zy_r.x)
    mx_i = int(np.clip(round(me.x), 10, w - 11))

    ny_def = round(float(min(h - 4, me.y + max(11.0, 0.15 * mid_h))), 2)
    nr_def = round(float(np.clip(me.x - 0.41 * bigon_w, 6.0, w - 7.0)), 2)
    nl_def = round(float(np.clip(me.x + 0.41 * bigon_w, 6.0, w - 7.0)), 2)

    if me.y > h - max(16.0, 0.13 * mid_h):
        pts["neck_r"] = pts["neck_r"].model_copy(update={"x": nr_def, "y": ny_def, "occluded": True})
        pts["neck_l"] = pts["neck_l"].model_copy(update={"x": nl_def, "y": ny_def, "occluded": True})
        return full_lm.model_copy(update={"points": pts})

    lab_l = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32) * (100.0 / 255.0)
    skin_px = seg == CLS_SKIN
    med_l = float(np.median(lab_l[skin_px])) if int(skin_px.sum()) >= 100 else 55.0
    l_thr = max(16.0, 0.38 * med_l)

    ny0 = int(min(h - 3, round(me.y + max(6.0, 0.08 * mid_h))))
    ny1 = int(min(h - 1, round(me.y + max(18.0, 0.26 * mid_h))))
    good = []
    for yy in range(ny0, ny1):
        raw_nk = ((seg[yy, :] == CLS_NECK) & (lab_l[yy, :] >= l_thr)).astype(np.uint8)
        closed_nk = cv2.morphologyEx(raw_nk[None, :], cv2.MORPH_CLOSE, np.ones((1, 7), dtype=np.uint8))[0]
        if closed_nk[mx_i] == 0:
            continue
        rx_e, lx_e = mx_i, mx_i
        while rx_e > 2 and closed_nk[rx_e - 1] > 0:
            rx_e -= 1
        while lx_e < w - 3 and closed_nk[lx_e + 1] > 0:
            lx_e += 1
        if (mx_i - rx_e) >= 12 and (lx_e - mx_i) >= 12:
            dl, dr = float(mx_i - rx_e), float(lx_e - mx_i)
            max_asym = 0.08 * bigon_w
            if dr > dl + max_asym:
                lx_e = int(round(mx_i + dl + max_asym))
            elif dl > dr + max_asym:
                rx_e = int(round(mx_i - (dr + max_asym)))
            sp_nk = float(lx_e - rx_e)
            if 0.38 * bizygo_w <= sp_nk <= 0.88 * bizygo_w:
                p_r = seg[max(0, yy - 2) : min(h, yy + 3), max(0, rx_e - 5) : min(w, rx_e + 2)]
                p_l = seg[max(0, yy - 2) : min(h, yy + 3), max(0, lx_e - 1) : min(w, lx_e + 6)]
                c_mid = float((seg[yy, rx_e + 3 : max(rx_e + 4, lx_e - 3)] == CLS_CLOTH).mean())
                c_flank = max(
                    float((p_r == CLS_CLOTH).mean()) if p_r.size else 1.0,
                    float((p_l == CLS_CLOTH).mean()) if p_l.size else 1.0,
                )
                h_narrow = (sp_nk < 0.52 * bizygo_w) and (
                    max(
                        float(np.isin(p_r, [CLS_HAIR, CLS_HAT]).mean()) if p_r.size else 0.0,
                        float(np.isin(p_l, [CLS_HAIR, CLS_HAT]).mean()) if p_l.size else 0.0,
                    )
                    >= 0.35
                )
                if c_mid < 0.16 and c_flank < 0.22 and (not h_narrow):
                    good.append((float(rx_e), float(lx_e), float(yy)))

    if len(good) >= 2:
        top_k = good[: max(2, (len(good) + 1) // 2)]
        pts["neck_r"] = pts["neck_r"].model_copy(
            update={"x": round(float(np.median([r[0] for r in top_k])), 2), "y": round(float(np.median([r[2] for r in top_k])), 2), "occluded": False}
        )
        pts["neck_l"] = pts["neck_l"].model_copy(
            update={"x": round(float(np.median([r[1] for r in top_k])), 2), "y": round(float(np.median([r[2] for r in top_k])), 2), "occluded": False}
        )
    else:
        pts["neck_r"] = pts["neck_r"].model_copy(update={"x": nr_def, "y": ny_def, "occluded": True})
        pts["neck_l"] = pts["neck_l"].model_copy(update={"x": nl_def, "y": ny_def, "occluded": True})

    return full_lm.model_copy(update={"points": pts})


def _score_active_frontal(
    bgr: np.ndarray,
    full_lm: Any,
    ethnicity: str,
) -> float:
    """
    Score epistemic uncertainty & Rule-4 occlusion frontier priority using `frontal_boundary_v1.onnx`
    vs Heuristic coordinate disagreement + occlusion Shannon entropy on hairline, temples, neck, and ears.
    """
    pred = predict_frontal_onnx_raw(bgr, full_lm)
    zr, zl = full_lm.points["zygo_r"], full_lm.points["zygo_l"]
    bizygo = max(36.0, math.hypot(zl.x - zr.x, zl.y - zr.y))

    gon_dis = 0.0
    ear_dis = 0.0
    boundary_dis = 0.0
    occ_entropy = 0.0
    occ_disagree = 0.0
    low_conf = 0.0

    if pred is not None:
        xy_v1, conf_v1, occ_v1 = pred
        for k_g in (6, 7):
            hp = full_lm.points[FRONTAL_BOUNDARY_IDS[k_g]]
            gon_dis += 0.5 * (math.hypot(float(xy_v1[k_g, 0]) - hp.x, float(xy_v1[k_g, 1]) - hp.y) / bizygo)
        for k_e in (14, 15):
            hp = full_lm.points[FRONTAL_BOUNDARY_IDS[k_e]]
            if not hp.occluded:
                ear_dis += 0.5 * (math.hypot(float(xy_v1[k_e, 0]) - hp.x, float(xy_v1[k_e, 1]) - hp.y) / bizygo)
        b_list = []
        for k_b in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9):
            hp = full_lm.points[FRONTAL_BOUNDARY_IDS[k_b]]
            b_list.append(math.hypot(float(xy_v1[k_b, 0]) - hp.x, float(xy_v1[k_b, 1]) - hp.y) / bizygo)
        boundary_dis = float(np.mean(b_list))

        for k_o in (0, 2, 3, 10, 11, 14, 15, 16, 17, 18, 19):
            p = float(np.clip(occ_v1[k_o], 0.02, 0.98))
            occ_entropy += -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)) / 11.0
            h_occ = 1.0 if full_lm.points[FRONTAL_BOUNDARY_IDS[k_o]].occluded else 0.0
            occ_disagree += abs(p - h_occ) / 11.0
        low_conf = float(1.0 - np.mean(conf_v1))

    eth_boost = (
        1.30
        if ethnicity in ("Indian", "CelebAMask_HQ", "East Asian", "Black", "Latino_Hispanic", "Southeast Asian", "Middle Eastern")
        else 1.0
    )
    score = (
        2.1 * min(0.35, gon_dis)
        + 1.4 * min(0.35, ear_dis)
        + 1.8 * min(0.28, boundary_dis)
        + 1.6 * occ_entropy
        + 1.9 * occ_disagree
        + 0.7 * low_conf
    ) * eth_boost
    return round(float(score), 4)


def mine_run4_hard_front(target_count: int = 128) -> None:
    fs = HfFileSystem()
    seen = _existing_shas()
    print(f"[Active Frontal Miner] Loaded {len(seen)} existing SHA-256 hashes (strictly excluded)")

    out_dir = DATA_ROOT / "run4_hard_front"
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[float, Any, Any, str, dict[str, Any], dict[str, Any], str]] = []

    # 1. Scan deeper untouched rows of v-xchen-v/celebamask_hq (starting at row 190) with human 19-class GT polygon masks
    print("[1/2] Mining high-uncertainty CelebAMask-HQ human-GT-mask frontals (rows 190+)...")
    cm_url = "datasets/v-xchen-v/celebamask_hq@refs/convert/parquet/default/train/0000.parquet"
    cm_pool = 0
    row_cursor = 0
    with fs.open(cm_url, "rb") as fh:
        pf = pq.ParquetFile(fh)
        for rg_idx in range(pf.num_row_groups):
            if cm_pool >= 88:
                break
            rg_rows = pf.metadata.row_group(rg_idx).num_rows
            if row_cursor + rg_rows <= 190:
                row_cursor += rg_rows
                continue
            tbl = pf.read_row_group(rg_idx, columns=["image", "label"])
            start_off = max(0, 190 - row_cursor)
            row_cursor += rg_rows
            for row in tbl.to_pylist()[start_off:]:
                if cm_pool >= 88:
                    break
                bgr_raw = _decode_parquet_image(row["image"])
                if bgr_raw is None:
                    continue
                bgr = _resize_max_side(bgr_raw, 512)
                sha = _sha256_bgr(bgr)
                if sha in seen:
                    continue
                gt_seg = decode_and_remap_celebamask_gt(row["label"], bgr.shape[:2])
                if gt_seg is None:
                    continue
                ok_f, full_lm, f_meta = _extract_complete_frontal_candidate(bgr, seg_override=gt_seg)
                if not ok_f or full_lm is None:
                    continue
                full_lm = _preclean_submental_neck_proposal(bgr, full_lm, seg_hint=gt_seg)
                seen.add(sha)
                acq = _score_active_frontal(bgr, full_lm, "CelebAMask_HQ")
                f_meta["active_score"] = acq
                candidates.append((acq, bgr, full_lm, "CelebAMask_HQ_GT", {"ethnicity": "CelebAMask_HQ"}, f_meta, sha))
                cm_pool += 1

    print(f"  CelebAMask-HQ GT pool collected: {cm_pool}")

    # 2. Scan untouched FairFace 1.25/train/0001.parquet across all 7 ethnic groups
    print("[2/2] Mining high-uncertainty multi-ethnic FairFace 1.25/train/0001.parquet frontals...")
    ff_url = "datasets/HuggingFaceM4/FairFace@refs/convert/parquet/1.25/train/0001.parquet"
    eth_counts = {r: 0 for r in FAIRFACE_RACES.values()}
    ff_pool = 0
    with fs.open(ff_url, "rb") as fh:
        pf = pq.ParquetFile(fh)
        for rg_idx in range(pf.num_row_groups):
            if ff_pool >= 132:
                break
            tbl = pf.read_row_group(rg_idx, columns=["image", "race", "gender", "age"])
            for row in tbl.to_pylist():
                if ff_pool >= 132:
                    break
                race = FAIRFACE_RACES.get(int(row["race"]), "Unknown")
                if eth_counts.get(race, 0) >= 20:
                    continue
                bgr_raw = _decode_parquet_image(row["image"])
                if bgr_raw is None:
                    continue
                bgr = _resize_max_side(bgr_raw, 512)
                sha = _sha256_bgr(bgr)
                if sha in seen:
                    continue
                ok_f, full_lm, f_meta = _extract_complete_frontal_candidate(bgr, seg_override=None)
                if not ok_f or full_lm is None:
                    continue
                full_lm = _preclean_submental_neck_proposal(bgr, full_lm, seg_hint=None)
                seen.add(sha)
                gender = FAIRFACE_GENDERS.get(int(row["gender"]), "Unknown")
                demo = {"ethnicity": race, "gender": gender, "age_bin": int(row["age"])}
                acq = _score_active_frontal(bgr, full_lm, race)
                f_meta["active_score"] = acq
                candidates.append((acq, bgr, full_lm, "FairFace_1.25_train1", demo, f_meta, sha))
                eth_counts[race] = eth_counts.get(race, 0) + 1
                ff_pool += 1

    print(f"  FairFace train1 pool collected: {ff_pool} ({eth_counts})")

    candidates.sort(key=lambda t: t[0], reverse=True)
    selected = candidates[:target_count]
    recs = []
    dist_eth: dict[str, int] = {}
    for idx, (acq, bgr, full_lm, src_tag, demo, f_meta, sha) in enumerate(selected, start=1):
        sid = f"r4f_{idx:03d}"
        recs.append(_save_sample(out_dir, sid, bgr, full_lm, src_tag, demo, f_meta, sha))
        et = demo.get("ethnicity", "Unknown")
        dist_eth[et] = dist_eth.get(et, 0) + 1

    mf = out_dir / "manifest.jsonl"
    with mf.open("w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")

    print(f"[Active Frontal Miner Done] Pool={len(candidates)} -> Selected top {len(recs)} hard frontals -> {mf}")
    print(f"  Demographic breakdown: {dist_eth}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=128)
    args = parser.parse_args()
    mine_run4_hard_front(args.target)


if __name__ == "__main__":
    main()
