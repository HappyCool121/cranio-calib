"""Capstone NTU URECA Multi-Run Ablation, Demographic Subgroup Parity, & External iBUG 300-W Sanity Report."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
import zipfile

import cv2
from huggingface_hub import HfFileSystem
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train"))

from audit_workbench import load_manifest  # noqa: E402
from cranio_calib.auto_grader import auto_grade_from_vision  # noqa: E402
from cranio_calib.models import get_model_cache_dir, set_landmark_backend  # noqa: E402
from cranio_calib.rubric import load_rubric  # noqa: E402
from cranio_calib.scoring import compute_score_report  # noqa: E402
from cranio_calib.vision import analyze_images, load_bgr_image  # noqa: E402
from cranio_calib.vision.frontal import extract_frontal_analysis  # noqa: E402
from cranio_calib.vision.neural_refine import ensure_complete_frontal_22_landmarks  # noqa: E402
from evaluate_benchmark import evaluate_gold_side  # noqa: E402
from evaluate_frontal_benchmark import evaluate_gold_front  # noqa: E402


def _parse_pts_bytes(raw: bytes) -> np.ndarray | None:
    lines = [ln.strip() for ln in raw.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
    coords: list[list[float]] = []
    in_block = False
    for ln in lines:
        if ln == "{":
            in_block = True
            continue
        if ln == "}":
            break
        if in_block:
            parts = ln.split()
            if len(parts) >= 2:
                # Official iBUG 300-W .pts coordinates are 1-indexed (MATLAB convention)
                coords.append([float(parts[0]) - 1.0, float(parts[1]) - 1.0])
    if len(coords) != 68:
        return None
    return np.array(coords, dtype=np.float32)


def _point_to_polyline_dist(pt: tuple[float, float], poly: np.ndarray) -> float:
    px, py = pt
    best = 1e9
    for i in range(len(poly) - 1):
        ax, ay = float(poly[i, 0]), float(poly[i, 1])
        bx, by = float(poly[i + 1, 0]), float(poly[i + 1, 1])
        vx, vy = bx - ax, by - ay
        denom = vx * vx + vy * vy
        t = 0.0 if denom <= 1e-8 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / denom))
        cx, cy = ax + t * vx, ay + t * vy
        best = min(best, math.hypot(px - cx, py - cy))
    return best


def evaluate_external_300w_anchor(max_samples: int = 72) -> dict[str, Any]:
    """Stream ~72 frontal human-annotated 68-pt faces from quoctai219/300W in memory (zero disk write)."""
    fs = HfFileSystem()
    zip_path = "datasets/quoctai219/300W/300w_dataset.zip"

    shared_map = [
        ("menton", 8),
        ("subnasale", 33),
        ("exo_r", 36),
        ("endo_r", 39),
        ("endo_l", 42),
        ("exo_l", 45),
        ("cheilion_r", 48),
        ("cheilion_l", 54),
    ]
    jaw_contour_ids = ("gonion_r", "chin_r", "menton", "chin_l", "gonion_l")

    errs_pt: dict[str, list[float]] = {"heuristic": [], "hybrid": []}
    errs_per_kp: dict[str, dict[str, list[float]]] = {
        "heuristic": {k: [] for k, _ in shared_map},
        "hybrid": {k: [] for k, _ in shared_map},
    }
    errs_jaw_curve: dict[str, list[float]] = {"heuristic": [], "hybrid": []}
    evaluated = 0
    scanned = 0

    with fs.open(zip_path, "rb") as f_remote:
        zf = zipfile.ZipFile(f_remote)
        all_names = set(zf.namelist())
        pts_entries = sorted(n for n in all_names if n.endswith(".pts"))
        indoor = [n for n in pts_entries if "01_Indoor" in n]
        outdoor = [n for n in pts_entries if "02_Outdoor" in n]
        # Interleave Indoor and Outdoor deterministically across the full 600-image benchmark
        interleaved: list[str] = []
        for i in range(0, max(len(indoor), len(outdoor)), 3):
            if i < len(indoor):
                interleaved.append(indoor[i])
            if i < len(outdoor):
                interleaved.append(outdoor[i])

        for pts_name in interleaved:
            if evaluated >= max_samples:
                break
            base = pts_name[:-4]
            img_name = next((base + ext for ext in (".png", ".jpg", ".jpeg") if (base + ext) in all_names), None)
            if img_name is None:
                continue

            scanned += 1
            pts68 = _parse_pts_bytes(zf.read(pts_name))
            if pts68 is None:
                continue

            # Filter out extreme lateral profiles in 300-W using horizontal eye-span symmetry
            eye_r_w = float(np.linalg.norm(pts68[39] - pts68[36]))
            eye_l_w = float(np.linalg.norm(pts68[45] - pts68[42]))
            if min(eye_r_w, eye_l_w) < 6.0 or (max(eye_r_w, eye_l_w) / min(eye_r_w, eye_l_w)) > 1.55:
                continue

            img_arr = np.frombuffer(zf.read(img_name), dtype=np.uint8)
            bgr_full = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
            if bgr_full is None:
                continue

            h_f, w_f = bgr_full.shape[:2]
            xmin, ymin = float(pts68[:, 0].min()), float(pts68[:, 1].min())
            xmax, ymax = float(pts68[:, 0].max()), float(pts68[:, 1].max())
            span = max(xmax - xmin, ymax - ymin)
            pad_x = 0.60 * span
            pad_top = 0.85 * span
            pad_bot = 0.55 * span
            cx0 = max(0, int(math.floor(xmin - pad_x)))
            cy0 = max(0, int(math.floor(ymin - pad_top)))
            cx1 = min(w_f, int(math.ceil(xmax + pad_x)))
            cy1 = min(h_f, int(math.ceil(ymax + pad_bot)))
            bgr = bgr_full[cy0:cy1, cx0:cx1].copy()
            pts = pts68 - np.array([[float(cx0), float(cy0)]], dtype=np.float32)

            iod = float(np.linalg.norm(pts[45] - pts[36]))
            if iod < 20.0:
                continue

            preds: dict[str, Any] = {}
            ok = True
            for mode in ("heuristic", "hybrid"):
                set_landmark_backend(mode)
                lm, q, _, _ = extract_frontal_analysis(bgr)
                if lm is None or (q.yaw_deg is not None and abs(q.yaw_deg) > 22.0):
                    ok = False
                    break
                c22 = ensure_complete_frontal_22_landmarks(lm)
                merged = dict(lm.points)
                merged.update(c22)
                # Ensure MediaPipe selected the annotated face in crowded scenes
                exo_r_p = merged["exo_r"]
                if math.hypot(exo_r_p.x - float(pts[36, 0]), exo_r_p.y - float(pts[36, 1])) > 0.45 * iod:
                    ok = False
                    break
                preds[mode] = merged

            if not ok:
                continue

            evaluated += 1
            jaw_poly = pts[0:17]
            for mode in ("heuristic", "hybrid"):
                mp_pts = preds[mode]
                kp_e = []
                for cc_id, ibug_idx in shared_map:
                    p = mp_pts[cc_id]
                    e_pct = (math.hypot(p.x - float(pts[ibug_idx, 0]), p.y - float(pts[ibug_idx, 1])) / iod) * 100.0
                    kp_e.append(e_pct)
                    errs_per_kp[mode][cc_id].append(e_pct)
                errs_pt[mode].append(float(np.mean(kp_e)))

                jc_e = [
                    (_point_to_polyline_dist((mp_pts[jid].x, mp_pts[jid].y), jaw_poly) / iod) * 100.0
                    for jid in jaw_contour_ids
                ]
                errs_jaw_curve[mode].append(float(np.mean(jc_e)))

    set_landmark_backend("hybrid")
    return {
        "dataset": "quoctai219/300W (Official iBUG 300-W 01_Indoor + 02_Outdoor, zero-disk HTTP Range stream)",
        "scanned_candidates": scanned,
        "evaluated_frontal_portraits": evaluated,
        "normalization": "Inter-Ocular Outer Canthal Distance ||exo_l (#45) - exo_r (#36)||",
        "heuristic": {
            "shared_8pt_mean_nme_iod_pct": round(float(np.mean(errs_pt["heuristic"])), 3),
            "shared_8pt_median_nme_iod_pct": round(float(np.median(errs_pt["heuristic"])), 3),
            "mandibular_5pt_curve_nme_iod_pct": round(float(np.mean(errs_jaw_curve["heuristic"])), 3),
            "per_keypoint_nme_iod_pct": {
                k: round(float(np.mean(v)), 3) for k, v in errs_per_kp["heuristic"].items() if v
            },
        },
        "hybrid_v2": {
            "shared_8pt_mean_nme_iod_pct": round(float(np.mean(errs_pt["hybrid"])), 3),
            "shared_8pt_median_nme_iod_pct": round(float(np.median(errs_pt["hybrid"])), 3),
            "mandibular_5pt_curve_nme_iod_pct": round(float(np.mean(errs_jaw_curve["hybrid"])), 3),
            "per_keypoint_nme_iod_pct": {
                k: round(float(np.mean(v)), 3) for k, v in errs_per_kp["hybrid"].items() if v
            },
        },
    }


def verify_iris_zero_drift(gold_front_manifest: Path) -> dict[str, Any]:
    records = [
        r
        for r in load_manifest(gold_front_manifest)
        if r.get("audit_status") in ("approved", "adjusted_verified")
    ]
    iris_keys = [
        "iris_center_r",
        "iris_center_l",
        "iris_lat_r",
        "iris_med_r",
        "iris_inf_r",
        "iris_lat_l",
        "iris_med_l",
        "iris_inf_l",
    ]
    max_drift = 0.0
    checked_points = 0
    for rec in records:
        bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        set_landmark_backend("heuristic")
        lm_he, q_he, _, _ = extract_frontal_analysis(bgr)
        set_landmark_backend("hybrid")
        lm_hy, q_hy, _, _ = extract_frontal_analysis(bgr)
        if lm_he is None or lm_hy is None:
            continue
        for ik in iris_keys:
            if ik in lm_he.points and ik in lm_hy.points:
                d = math.hypot(
                    lm_he.points[ik].x - lm_hy.points[ik].x,
                    lm_he.points[ik].y - lm_hy.points[ik].y,
                )
                max_drift = max(max_drift, d)
                checked_points += 1
        if q_he.mm_per_px is not None and q_hy.mm_per_px is not None:
            max_drift = max(max_drift, abs(q_he.mm_per_px - q_hy.mm_per_px))
    set_landmark_backend("hybrid")
    return {
        "gold_front_images": len(records),
        "checked_iris_points": checked_points,
        "max_coordinate_or_scale_drift": round(max_drift, 6),
    }


def profile_onnx_assets() -> list[dict[str, Any]]:
    mdir = get_model_cache_dir()
    specs = [
        ("face_landmarker.task", None),
        ("bisenet_resnet18.onnx", (1, 3, 512, 512)),
        ("profile_ceph_v1.onnx", (1, 3, 256, 256)),
        ("profile_ceph_v2.onnx", (1, 3, 384, 384)),
        ("frontal_boundary_v1.onnx", (2, 7, 384, 384)),
        ("frontal_boundary_v2.onnx", (2, 7, 384, 384)),
    ]
    out: list[dict[str, Any]] = []
    for fname, shape in specs:
        fpath = mdir / fname
        if not fpath.exists():
            continue
        size_mb = round(fpath.stat().st_size / (1024.0 * 1024.0), 3)
        entry: dict[str, Any] = {"asset": fname, "size_mb": size_mb}
        if shape is not None:
            sess = ort.InferenceSession(str(fpath), providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            dummy = np.random.randn(*shape).astype(np.float32)
            for _ in range(4):
                sess.run(None, {in_name: dummy})
            times_ms = []
            for _ in range(25):
                t0 = time.perf_counter()
                sess.run(None, {in_name: dummy})
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            entry["input_shape"] = list(shape)
            entry["cpu_mean_ms"] = round(float(np.mean(times_ms)), 2)
            entry["cpu_median_ms"] = round(float(np.median(times_ms)), 2)
        out.append(entry)
    return out


def summarize_corpus_ledger(training_root: Path) -> dict[str, Any]:
    splits = ["gold_side", "pilot_side", "run2_hard_side", "gold_front", "pilot_front", "run4_hard_front"]
    shas_by_split: dict[str, set[str]] = {}
    ledger: dict[str, Any] = {}
    for sp in splits:
        mpath = training_root / sp / "manifest.jsonl"
        rows = load_manifest(mpath)
        statuses = Counter(r.get("audit_status", "unknown") for r in rows)
        verified = [r for r in rows if r.get("audit_status") in ("approved", "adjusted_verified")]
        shas_by_split[sp] = {r["sha256"] for r in verified}
        eth_counts = Counter(r.get("demographics", {}).get("ethnicity", r.get("source", "Unknown")) for r in verified)
        ledger[sp] = {
            "total_candidates_audited": len(rows),
            "verified_count": len(verified),
            "status_counts": dict(statuses),
            "demographic_breakdown": dict(sorted(eth_counts.items())),
        }

    ledger["leakage_checks"] = {
        "gold_side_vs_side_train_overlap": len(
            shas_by_split["gold_side"] & (shas_by_split["pilot_side"] | shas_by_split["run2_hard_side"])
        ),
        "gold_front_vs_front_train_overlap": len(
            shas_by_split["gold_front"] & (shas_by_split["pilot_front"] | shas_by_split["run4_hard_front"])
        ),
        "total_verified_side_train": len(shas_by_split["pilot_side"] | shas_by_split["run2_hard_side"]),
        "total_verified_front_train": len(shas_by_split["pilot_front"] | shas_by_split["run4_hard_front"]),
    }
    return ledger


def evaluate_demo_score_stability() -> dict[str, Any]:
    front_bgr = load_bgr_image(REPO_ROOT / "samples" / "demo_front.jpg")
    side_bgr = load_bgr_image(REPO_ROOT / "samples" / "demo_side.jpg")
    out: dict[str, Any] = {}
    for rubric_id in ("calibrated_96_male", "ureca_sea_east_asian_male_experimental"):
        cfg = load_rubric(rubric_id)
        per_mode: dict[str, Any] = {}
        for mode in ("heuristic", "hybrid", "neural"):
            set_landmark_backend(mode)
            vis = analyze_images(front_bgr, side_bgr, iris_diameter_mm=cfg.iris_diameter_mm)
            ratings = auto_grade_from_vision(vis, rubric=cfg)
            rep = compute_score_report(ratings, rubric=cfg, photo_limitations=vis.quality.photo_limitations)
            per_mode[mode] = {
                "true_score_4dp": rep.true_score_4dp,
                "true_score_2dp": rep.true_score_2dp,
                "pillars": {k: round(v.score_10, 3) for k, v in rep.pillars.items()},
                "key_measurements": {
                    k: vis.measurements[k].display
                    for k in ("fwhr", "jaw_width_pct", "neck_width_pct", "gonial_angle_deg", "nasofrontal_angle_deg")
                    if k in vis.measurements
                },
            }
        out[rubric_id] = per_mode
    set_landmark_backend("hybrid")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path.home() / ".cache/cranio-calib/training/runs/run4_ureca_ablation.json",
    )
    parser.add_argument("--max-300w", type=int, default=72)
    args = parser.parse_args()

    t_root = Path.home() / ".cache/cranio-calib/training"
    m_dir = get_model_cache_dir()
    tmp_reports = t_root / "runs" / "ablation_tmp"
    tmp_reports.mkdir(parents=True, exist_ok=True)

    print("[1/6] Summarizing audited corpus ledger & SHA-256 disjointness...")
    ledger = summarize_corpus_ledger(t_root)

    print("[2/6] Running Side-Profile Multi-Run Ablation on Frozen Gold Side (N=39)...")
    os.environ["CRANIO_CALIB_PROFILE_ONNX"] = str(m_dir / "profile_ceph_v1.onnx")
    side_r1 = evaluate_gold_side(t_root / "gold_side/manifest.jsonl", tmp_reports / "side_r1.json")
    os.environ["CRANIO_CALIB_PROFILE_ONNX"] = str(m_dir / "profile_ceph_v2.onnx")
    side_r2 = evaluate_gold_side(t_root / "gold_side/manifest.jsonl", tmp_reports / "side_r2.json")
    os.environ.pop("CRANIO_CALIB_PROFILE_ONNX", None)

    print("[3/6] Running Frontal Boundary Multi-Run Ablation on Frozen Gold Front (N=44)...")
    os.environ["CRANIO_CALIB_FRONTAL_ONNX"] = str(m_dir / "frontal_boundary_v1.onnx")
    front_r3 = evaluate_gold_front(t_root / "gold_front/manifest.jsonl", tmp_reports / "front_r3.json")
    os.environ["CRANIO_CALIB_FRONTAL_ONNX"] = str(m_dir / "frontal_boundary_v2.onnx")
    front_r4 = evaluate_gold_front(t_root / "gold_front/manifest.jsonl", tmp_reports / "front_r4.json")
    os.environ.pop("CRANIO_CALIB_FRONTAL_ONNX", None)

    print("[4/6] Verifying 0.000 internal iris calibration drift & profiling ONNX CPU latencies...")
    iris_check = verify_iris_zero_drift(t_root / "gold_front/manifest.jsonl")
    onnx_profile = profile_onnx_assets()

    print("[5/6] Streaming External Academic Sanity Anchor (iBUG 300-W, zero disk materialization)...")
    ext_300w = evaluate_external_300w_anchor(max_samples=args.max_300w)

    print("[6/6] Computing 96-Metric TRUE_SCORE end-to-end stability on IRB-safe demo subject...")
    demo_stability = evaluate_demo_score_stability()

    fairface_7 = [
        "Black",
        "East Asian",
        "Indian",
        "Latino_Hispanic",
        "Middle Eastern",
        "Southeast Asian",
        "White",
    ]
    r4_eth = front_r4["modes"]["hybrid"]["per_ethnicity_nme_bizygo_pct"]
    ff_vals = [r4_eth[e] for e in fairface_7 if e in r4_eth]
    eth_gap = round(max(ff_vals) - min(ff_vals), 3) if ff_vals else None

    ablation = {
        "corpus_ledger": ledger,
        "side_profile_gold_ablation": {
            "heuristic_baseline": side_r2["modes"]["heuristic"],
            "run1_profile_v1_hybrid": side_r1["modes"]["hybrid"],
            "run1_profile_v1_neural": side_r1["modes"]["neural"],
            "run2_profile_v2_hybrid": side_r2["modes"]["hybrid"],
            "run2_profile_v2_neural": side_r2["modes"]["neural"],
            "run1_rel_nme_reduction_pct": side_r1["relative_nme_reduction_hybrid_pct"],
            "run2_rel_nme_reduction_pct": side_r2["relative_nme_reduction_hybrid_pct"],
        },
        "frontal_boundary_gold_ablation": {
            "heuristic_baseline": front_r4["modes"]["heuristic"],
            "run3_frontal_v1_hybrid": front_r3["modes"]["hybrid"],
            "run3_frontal_v1_neural": front_r3["modes"]["neural"],
            "run4_frontal_v2_hybrid": front_r4["modes"]["hybrid"],
            "run4_frontal_v2_neural": front_r4["modes"]["neural"],
            "run3_rel_nme_reduction_pct": front_r3["relative_nme_reduction_hybrid_pct"],
            "run4_rel_nme_reduction_pct": front_r4["relative_nme_reduction_hybrid_pct"],
            "fairface_7_ethnicity_max_min_gap_pct": eth_gap,
        },
        "iris_calibration_integrity": iris_check,
        "external_300w_anchor": ext_300w,
        "onnx_runtime_footprint": onnx_profile,
        "demo_subject_96_metric_stability": demo_stability,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ablation, indent=2), encoding="utf-8")
    print(f"[URECA Ablation Report Saved] -> {args.out}")


if __name__ == "__main__":
    main()
