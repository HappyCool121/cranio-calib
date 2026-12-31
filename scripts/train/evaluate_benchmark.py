"""Evaluate Heuristic (b25c5e1) vs Hybrid vs Neural ONNX against the Frozen Gold Holdout & Promotion Gates."""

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
from cranio_calib.vision.geometry import compute_anthropometry  # noqa: E402
from cranio_calib.vision.neural_refine import PROFILE_LANDMARK_IDS  # noqa: E402
from cranio_calib.vision.profile import extract_profile_analysis  # noqa: E402
from cranio_calib.vision.schemas import (  # noqa: E402
    LandmarkPoint,
    LandmarkSet,
    PhotoQualityReport,
)


def _gt_lmset(rec: dict[str, Any]) -> LandmarkSet:
    pts = {k: LandmarkPoint(**v) for k, v in rec["landmarks"].items()}
    return LandmarkSet(
        view="side",
        image_width=int(rec["width"]),
        image_height=int(rec["height"]),
        facing=rec.get("facing", "right"),
        points=pts,
    )


def evaluate_gold_side(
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
        raise RuntimeError(f"No audited Gold Side records found in {gold_manifest}")

    results_by_mode: dict[str, Any] = {}
    saved_preds: dict[str, dict[str, LandmarkSet]] = defaultdict(dict)

    for mode in ("heuristic", "hybrid", "neural"):
        os.environ["CRANIO_CALIB_LANDMARK_BACKEND"] = mode
        img_nmes: list[float] = []
        per_lm_errs: dict[str, list[float]] = defaultdict(list)
        per_eth_nmes: dict[str, list[float]] = defaultdict(list)
        angle_errs: dict[str, list[float]] = defaultdict(list)
        occ_tp, occ_fp, occ_fn = 0, 0, 0

        for rec in records:
            bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            gt_lm = _gt_lmset(rec)
            gt_na = gt_lm.points["nasion_side"]
            gt_me = gt_lm.points["menton_side"]
            na_me = max(25.0, math.hypot(gt_me.x - gt_na.x, gt_me.y - gt_na.y))

            q = PhotoQualityReport()
            pred_lm, _ = extract_profile_analysis(bgr, q)
            if pred_lm is None:
                img_nmes.append(25.0)
                continue

            saved_preds[rec["id"]][mode] = pred_lm
            pt_errs = []
            for pid in PROFILE_LANDMARK_IDS:
                g_pt = gt_lm.points[pid]
                p_pt = pred_lm.points.get(pid)
                if p_pt is None:
                    continue
                if g_pt.occluded and p_pt.occluded:
                    occ_tp += 1
                elif (not g_pt.occluded) and p_pt.occluded:
                    occ_fp += 1
                elif g_pt.occluded and (not p_pt.occluded):
                    occ_fn += 1

                if not g_pt.occluded:
                    e_pct = (math.hypot(p_pt.x - g_pt.x, p_pt.y - g_pt.y) / na_me) * 100.0
                    pt_errs.append(e_pct)
                    per_lm_errs[pid].append(e_pct)

            mean_nme = float(np.mean(pt_errs)) if pt_errs else 0.0
            img_nmes.append(mean_nme)
            eth = rec.get("demographics", {}).get("ethnicity", "Unknown")
            per_eth_nmes[eth].append(mean_nme)

            gt_meas = compute_anthropometry(None, gt_lm, PhotoQualityReport(side_detected=True))
            pr_meas = compute_anthropometry(None, pred_lm, PhotoQualityReport(side_detected=True))
            for a_key in ("nasofrontal_angle_deg", "nasolabial_angle_deg", "gonial_angle_deg"):
                gv = gt_meas[a_key].value
                pv = pr_meas[a_key].value
                if gv is not None and pv is not None:
                    angle_errs[a_key].append(abs(pv - gv))

        occ_prec = occ_tp / max(1, occ_tp + occ_fp)
        occ_rec = occ_tp / max(1, occ_tp + occ_fn)
        occ_f1 = (
            (2.0 * occ_prec * occ_rec / (occ_prec + occ_rec))
            if (occ_prec + occ_rec) > 0
            else (1.0 if (occ_tp + occ_fp + occ_fn) == 0 else 0.0)
        )

        results_by_mode[mode] = {
            "num_gold_images": len(img_nmes),
            "mean_nme_pct": round(float(np.mean(img_nmes)), 3),
            "median_nme_pct": round(float(np.median(img_nmes)), 3),
            "failure_rate_at_8pct": round(float(np.mean([e > 8.0 for e in img_nmes]) * 100.0), 2),
            "angle_mae_deg": {k: round(float(np.mean(v)), 2) for k, v in angle_errs.items() if v},
            "occlusion_f1": round(occ_f1, 3),
            "occlusion_counts": {"tp": occ_tp, "fp": occ_fp, "fn": occ_fn},
            "per_ethnicity_nme_pct": {
                k: round(float(np.mean(v)), 3) for k, v in sorted(per_eth_nmes.items())
            },
            "per_landmark_nme_pct": {
                k: round(float(np.mean(per_lm_errs[k])), 3)
                for k in PROFILE_LANDMARK_IDS
                if per_lm_errs[k]
            },
        }

    # Reset environment back to conservative heuristic default
    os.environ["CRANIO_CALIB_LANDMARK_BACKEND"] = "heuristic"

    # Render side-by-side Gold vs Heuristic vs Hybrid comparison strips on largest improvements
    if comparison_dir is not None:
        comparison_dir.mkdir(parents=True, exist_ok=True)
        ranked = []
        for rec in records:
            sid = rec["id"]
            if "heuristic" in saved_preds[sid] and "hybrid" in saved_preds[sid]:
                gt_lm = _gt_lmset(rec)
                na_me = max(
                    25.0,
                    math.hypot(
                        gt_lm.points["menton_side"].x - gt_lm.points["nasion_side"].x,
                        gt_lm.points["menton_side"].y - gt_lm.points["nasion_side"].y,
                    ),
                )

                def _err(lm_p: LandmarkSet) -> float:
                    return float(
                        np.mean(
                            [
                                math.hypot(lm_p.points[k].x - gt_lm.points[k].x, lm_p.points[k].y - gt_lm.points[k].y)
                                / na_me
                                * 100.0
                                for k in PROFILE_LANDMARK_IDS
                                if not gt_lm.points[k].occluded
                            ]
                        )
                    )

                e_h = _err(saved_preds[sid]["heuristic"])
                e_hy = _err(saved_preds[sid]["hybrid"])
                ranked.append((e_h - e_hy, e_h, e_hy, rec))

        ranked.sort(key=lambda t: t[0], reverse=True)
        for idx, (gain, e_h, e_hy, rec) in enumerate(ranked[:6]):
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
            cv2.imwrite(str(comparison_dir / f"compare_{idx + 1:02d}_{sid}.png"), strip)

    h_nme = results_by_mode["heuristic"]["mean_nme_pct"]
    hy_nme = results_by_mode["hybrid"]["mean_nme_pct"]
    ne_nme = results_by_mode["neural"]["mean_nme_pct"]
    rel_gain_hybrid = round(((h_nme - hy_nme) / max(1e-6, h_nme)) * 100.0, 2)
    rel_gain_neural = round(((h_nme - ne_nme) / max(1e-6, h_nme)) * 100.0, 2)

    report = {
        "relative_nme_reduction_hybrid_pct": rel_gain_hybrid,
        "relative_nme_reduction_neural_pct": rel_gain_neural,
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
    evaluate_gold_side(args.gold_manifest, args.out_report, args.comparison_dir)


if __name__ == "__main__":
    main()
