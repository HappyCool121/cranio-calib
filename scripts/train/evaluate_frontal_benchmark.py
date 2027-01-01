"""Evaluate Heuristic vs Hybrid vs Neural Frontal Boundary ONNX on the Frozen Gold Frontal Holdout."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train"))

from audit_workbench import load_manifest, render_single_panel  # noqa: E402
from cranio_calib.vision.frontal import extract_frontal_analysis  # noqa: E402
from cranio_calib.vision.geometry import compute_anthropometry  # noqa: E402
from cranio_calib.vision.neural_refine import (  # noqa: E402
    FRONTAL_BOUNDARY_IDS,
    ensure_complete_frontal_22_landmarks,
)
from cranio_calib.vision.schemas import (  # noqa: E402
    LandmarkPoint,
    LandmarkSet,
    PhotoQualityReport,
)

OCC_ELIGIBLE_FRONT = {
    "trichion",
    "temp_r",
    "temp_l",
    "neck_r",
    "neck_l",
    "ear_outer_r",
    "ear_outer_l",
    "ear_top_r",
    "ear_top_l",
    "ear_bot_r",
    "ear_bot_l",
}


def _gt_lmset(rec: dict[str, Any]) -> LandmarkSet:
    pts = {k: LandmarkPoint(**v) for k, v in rec["landmarks"].items()}
    lm = LandmarkSet(
        view="front",
        image_width=int(rec["width"]),
        image_height=int(rec["height"]),
        facing="front",
        points=pts,
    )
    c22 = ensure_complete_frontal_22_landmarks(lm)
    merged = dict(lm.points)
    merged.update(c22)
    return lm.model_copy(update={"points": merged})


def evaluate_gold_front(
    gold_manifest: Path,
    out_report: Path,
    comparison_dir: Path | None = None,
) -> dict[str, Any]:
    records = [
        r
        for r in load_manifest(gold_manifest)
        if r.get("audit_status") in ("approved", "adjusted_verified")
    ]
    if not records:
        raise RuntimeError(f"No audited Gold Front records found in {gold_manifest}")

    results_by_mode: dict[str, Any] = {}
    saved_preds: dict[str, dict[str, LandmarkSet]] = defaultdict(dict)

    for mode in ("heuristic", "hybrid", "neural"):
        os.environ["CRANIO_CALIB_LANDMARK_BACKEND"] = mode
        img_nmes_bizygo: list[float] = []
        img_nmes_ipd: list[float] = []
        per_lm_errs: dict[str, list[float]] = defaultdict(list)
        per_eth_nmes: dict[str, list[float]] = defaultdict(list)
        ratio_errs: dict[str, list[float]] = defaultdict(list)
        occ_tp, occ_fp, occ_fn = 0, 0, 0

        for rec in records:
            bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            gt_lm = _gt_lmset(rec)
            zr, zl = gt_lm.points["zygo_r"], gt_lm.points["zygo_l"]
            bizygo = max(30.0, math.hypot(zl.x - zr.x, zl.y - zr.y))
            ic_r, ic_l = gt_lm.points["iris_center_r"], gt_lm.points["iris_center_l"]
            ipd = max(20.0, math.hypot(ic_l.x - ic_r.x, ic_l.y - ic_r.y))

            pred_lm, pred_q, _, _ = extract_frontal_analysis(bgr)
            if pred_lm is None:
                img_nmes_bizygo.append(25.0)
                img_nmes_ipd.append(50.0)
                continue

            c22_pred = ensure_complete_frontal_22_landmarks(pred_lm)
            merged_p = dict(pred_lm.points)
            merged_p.update(c22_pred)
            pred_lm = pred_lm.model_copy(update={"points": merged_p})
            saved_preds[rec["id"]][mode] = pred_lm

            pt_errs_bz = []
            pt_errs_ipd = []
            for pid in FRONTAL_BOUNDARY_IDS:
                g_pt = gt_lm.points[pid]
                p_pt = pred_lm.points[pid]
                if pid in OCC_ELIGIBLE_FRONT:
                    if g_pt.occluded and p_pt.occluded:
                        occ_tp += 1
                    elif (not g_pt.occluded) and p_pt.occluded:
                        occ_fp += 1
                    elif g_pt.occluded and (not p_pt.occluded):
                        occ_fn += 1

                if not g_pt.occluded:
                    d_px = math.hypot(p_pt.x - g_pt.x, p_pt.y - g_pt.y)
                    ebz = (d_px / bizygo) * 100.0
                    eip = (d_px / ipd) * 100.0
                    pt_errs_bz.append(ebz)
                    pt_errs_ipd.append(eip)
                    per_lm_errs[pid].append(ebz)

            mean_bz = float(np.mean(pt_errs_bz)) if pt_errs_bz else 0.0
            mean_ip = float(np.mean(pt_errs_ipd)) if pt_errs_ipd else 0.0
            img_nmes_bizygo.append(mean_bz)
            img_nmes_ipd.append(mean_ip)
            eth = rec.get("demographics", {}).get("ethnicity", "Unknown")
            per_eth_nmes[eth].append(mean_bz)

            gt_meas = compute_anthropometry(gt_lm, None, PhotoQualityReport(front_detected=True))
            pr_meas = compute_anthropometry(pred_lm, None, pred_q)
            for m_key in ("fwhr", "jaw_width_pct", "bitemporal_width_pct", "neck_width_pct", "total_facial_whr"):
                if m_key in gt_meas and m_key in pr_meas:
                    gv = gt_meas[m_key].value
                    pv = pr_meas[m_key].value
                    if gv is not None and pv is not None:
                        ratio_errs[m_key].append(abs(pv - gv))

        occ_prec = occ_tp / max(1, occ_tp + occ_fp)
        occ_rec = occ_tp / max(1, occ_tp + occ_fn)
        occ_f1 = (
            (2.0 * occ_prec * occ_rec / (occ_prec + occ_rec))
            if (occ_prec + occ_rec) > 0
            else (1.0 if (occ_tp + occ_fp + occ_fn) == 0 else 0.0)
        )

        results_by_mode[mode] = {
            "num_gold_images": len(img_nmes_bizygo),
            "mean_nme_bizygo_pct": round(float(np.mean(img_nmes_bizygo)), 3),
            "median_nme_bizygo_pct": round(float(np.median(img_nmes_bizygo)), 3),
            "mean_nme_ipd_pct": round(float(np.mean(img_nmes_ipd)), 3),
            "failure_rate_at_8pct": round(
                float(np.mean([e > 8.0 for e in img_nmes_bizygo]) * 100.0), 2
            ),
            "metric_mae": {k: round(float(np.mean(v)), 3) for k, v in ratio_errs.items() if v},
            "occlusion_f1": round(occ_f1, 3),
            "occlusion_precision": round(occ_prec, 3),
            "occlusion_recall": round(occ_rec, 3),
            "occlusion_counts": {"tp": occ_tp, "fp": occ_fp, "fn": occ_fn},
            "per_ethnicity_nme_bizygo_pct": {
                k: round(float(np.mean(v)), 3) for k, v in sorted(per_eth_nmes.items())
            },
            "per_landmark_nme_bizygo_pct": {
                k: round(float(np.mean(per_lm_errs[k])), 3)
                for k in FRONTAL_BOUNDARY_IDS
                if per_lm_errs[k]
            },
        }

    os.environ.pop("CRANIO_CALIB_LANDMARK_BACKEND", None)

    if comparison_dir is not None:
        comparison_dir.mkdir(parents=True, exist_ok=True)
        ranked = []
        for rec in records:
            sid = rec["id"]
            if "heuristic" in saved_preds[sid] and "hybrid" in saved_preds[sid]:
                gt_lm = _gt_lmset(rec)
                zr, zl = gt_lm.points["zygo_r"], gt_lm.points["zygo_l"]
                bizygo = max(30.0, math.hypot(zl.x - zr.x, zl.y - zr.y))

                def _err(lm_p: LandmarkSet) -> float:
                    vals = [
                        math.hypot(lm_p.points[k].x - gt_lm.points[k].x, lm_p.points[k].y - gt_lm.points[k].y)
                        / bizygo
                        * 100.0
                        for k in FRONTAL_BOUNDARY_IDS
                        if not gt_lm.points[k].occluded
                    ]
                    return float(np.mean(vals)) if vals else 0.0

                e_h = _err(saved_preds[sid]["heuristic"])
                e_hy = _err(saved_preds[sid]["hybrid"])
                ranked.append((e_h - e_hy, e_h, e_hy, rec))

        ranked.sort(key=lambda t: t[0], reverse=True)
        for idx, (_, e_h, e_hy, rec) in enumerate(ranked[:6]):
            sid = rec["id"]
            r_gt = {**rec, "id": f"{sid} GOLD_AUDITED"}
            r_he = {
                **rec,
                "id": f"{sid} HEURISTIC (NME {e_h:.2f}%)",
                "landmarks": {k: v.model_dump() for k, v in saved_preds[sid]["heuristic"].points.items()},
            }
            r_hy = {
                **rec,
                "id": f"{sid} HYBRID_V1 (NME {e_hy:.2f}%)",
                "landmarks": {k: v.model_dump() for k, v in saved_preds[sid]["hybrid"].points.items()},
            }
            strip = np.hstack(
                [render_single_panel(r_gt, 560), render_single_panel(r_he, 560), render_single_panel(r_hy, 560)]
            )
            cv2.imwrite(str(comparison_dir / f"front_compare_{idx + 1:02d}_{sid}.png"), strip)

    h_nme = results_by_mode["heuristic"]["mean_nme_bizygo_pct"]
    hy_nme = results_by_mode["hybrid"]["mean_nme_bizygo_pct"]
    ne_nme = results_by_mode["neural"]["mean_nme_bizygo_pct"]
    report = {
        "relative_nme_reduction_hybrid_pct": round(((h_nme - hy_nme) / max(1e-6, h_nme)) * 100.0, 2),
        "relative_nme_reduction_neural_pct": round(((h_nme - ne_nme) / max(1e-6, h_nme)) * 100.0, 2),
        "modes": results_by_mode,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold-manifest", type=Path, required=True)
    parser.add_argument("--out-report", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, default=None)
    args = parser.parse_args()
    evaluate_gold_front(args.gold_manifest, args.out_report, args.comparison_dir)


if __name__ == "__main__":
    main()
