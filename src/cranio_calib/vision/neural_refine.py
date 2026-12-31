"""Pure NumPy + ONNX Runtime sub-pixel cephalometric landmark refiner (zero PyTorch dependency)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from cranio_calib.models import get_landmark_backend, load_profile_ceph_session
from cranio_calib.vision.schemas import LandmarkPoint, LandmarkSet
from cranio_calib.vision.segmentation import (
    CLS_CLOTH,
    CLS_HAIR,
    CLS_HAT,
    CLS_L_BROW,
    CLS_L_EAR,
    CLS_L_EYE,
    CLS_L_LIP,
    CLS_MOUTH,
    CLS_NOSE,
    CLS_R_BROW,
    CLS_R_EAR,
    CLS_R_EYE,
    CLS_SKIN,
    CLS_U_LIP,
)

PROFILE_ROI_SIZE = 384

# Canonical 17-point lateral cephalometric landmark ordering shared between ONNX export and runtime
PROFILE_LANDMARK_SPECS: list[tuple[str, str, str]] = [
    ("forehead_sup", "Superior Forehead", "upper_profile"),
    ("glabella_side", "Glabella (Profile)", "upper_profile"),
    ("nasion_side", "Nasion / Radix (Profile)", "nose_profile"),
    ("dorsum_side", "Mid-Dorsum (Profile)", "nose_profile"),
    ("pronasale_side", "Pronasale / Tip (Profile)", "nose_profile"),
    ("columella_side", "Columella", "nose_profile"),
    ("subnasale_side", "Subnasale (Profile)", "nose_profile"),
    ("labiale_superius_side", "Labiale Superius (Profile)", "lips_profile"),
    ("stomion_side", "Stomion (Profile)", "lips_profile"),
    ("labiale_inferius_side", "Labiale Inferius (Profile)", "lips_profile"),
    ("supramentale_side", "Supramentale / B-Point", "chin_profile"),
    ("pogonion_side", "Pogonion (Profile)", "chin_profile"),
    ("menton_side", "Menton (Profile)", "jaw_profile"),
    ("gonion_side", "Gonion (Profile)", "jaw_profile"),
    ("articulare_side", "Articulare / Ramus Top", "jaw_profile"),
    ("porion_side", "Porion (Frankfort Rear)", "frankfort"),
    ("orbitale_side", "Orbitale (Frankfort Front)", "frankfort"),
]

PROFILE_LANDMARK_IDS: list[str] = [s[0] for s in PROFILE_LANDMARK_SPECS]

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def compute_canonical_profile_roi(
    bgr_image: np.ndarray,
    facing_right: bool,
    heuristic_lm: LandmarkSet | None = None,
    seg: np.ndarray | None = None,
    scale_mult: float = 1.0,
    out_size: int = PROFILE_ROI_SIZE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Extract a square Head-ROI centered on the lateral craniofacial complex (forehead-to-menton,
    porion-to-pronasale) and canonically flip left-facing profiles horizontally so the network
    always operates on a right-facing profile (+x = anterior nose/chin, -x = posterior ear/ramus).
    """
    h, w = bgr_image.shape[:2]

    xs: list[float] = []
    ys: list[float] = []
    if heuristic_lm is not None and heuristic_lm.points:
        for pt in heuristic_lm.points.values():
            xs.append(float(pt.x))
            ys.append(float(pt.y))

    if (not xs) and seg is not None:
        head_cls = np.isin(
            seg,
            [
                CLS_SKIN,
                CLS_NOSE,
                CLS_U_LIP,
                CLS_L_LIP,
                CLS_MOUTH,
                CLS_L_BROW,
                CLS_R_BROW,
                CLS_L_EYE,
                CLS_R_EYE,
                CLS_L_EAR,
                CLS_R_EAR,
            ],
        )
        if head_cls.sum() >= 100:
            yx = np.argwhere(head_cls)
            xs = [float(np.percentile(yx[:, 1], 2)), float(np.percentile(yx[:, 1], 98))]
            ys = [float(np.percentile(yx[:, 0], 2)), float(np.percentile(yx[:, 0], 98))]

    if xs and ys:
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        span_x = max(32.0, x_max - x_min)
        span_y = max(32.0, y_max - y_min)
        # Pad 1.52x around landmark envelope so forehead crown, ear helix, and submental shadow are inside ROI
        box_size = max(span_x, span_y) * 1.52 * float(scale_mult)
        ant_sign = 1.0 if facing_right else -1.0
        # Slight posterior shift (-0.06 * span) so the full ear/occiput/ramus sits comfortably inside the square
        cx = 0.5 * (x_min + x_max) - ant_sign * 0.06 * max(span_x, span_y)
        cy = 0.5 * (y_min + y_max) - 0.02 * span_y
    else:
        box_size = float(min(h, w)) * float(scale_mult)
        cx = 0.5 * float(w)
        cy = 0.5 * float(h)

    box_size = max(48.0, float(box_size))
    x0 = cx - 0.5 * box_size
    y0 = cy - 0.5 * box_size

    # Affine warp directly from full image into out_size x out_size square (handles out-of-bounds cleanly with border replicate)
    scale = float(out_size) / box_size
    m = np.array(
        [
            [scale, 0.0, -x0 * scale],
            [0.0, scale, -y0 * scale],
        ],
        dtype=np.float32,
    )
    roi_bgr = cv2.warpAffine(
        bgr_image,
        m,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if not facing_right:
        roi_bgr = cv2.flip(roi_bgr, 1)

    meta = {
        "x0": float(x0),
        "y0": float(y0),
        "box_size": float(box_size),
        "facing_right": bool(facing_right),
        "out_size": int(out_size),
        "img_w": int(w),
        "img_h": int(h),
    }
    return roi_bgr, meta


def image_xy_to_roi_norm(x: float, y: float, meta: dict[str, Any]) -> tuple[float, float]:
    """Map original image pixel (x, y) into canonical right-facing normalized [0, 1]^2 ROI coordinates."""
    nx = (float(x) - float(meta["x0"])) / float(meta["box_size"])
    ny = (float(y) - float(meta["y0"])) / float(meta["box_size"])
    if not meta["facing_right"]:
        nx = 1.0 - nx
    return (float(nx), float(ny))


def roi_norm_to_image_xy(nx: float, ny: float, meta: dict[str, Any]) -> tuple[float, float]:
    """Map canonical right-facing normalized [0, 1]^2 ROI coordinates back to original image pixel (x, y)."""
    ux = float(nx) if meta["facing_right"] else (1.0 - float(nx))
    x = float(meta["x0"]) + ux * float(meta["box_size"])
    y = float(meta["y0"]) + float(ny) * float(meta["box_size"])
    x = float(np.clip(x, 0.0, max(1.0, float(meta["img_w"]) - 1.0)))
    y = float(np.clip(y, 0.0, max(1.0, float(meta["img_h"]) - 1.0)))
    return (x, y)


def _preprocess_roi_bgr(roi_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))[None, :, :, :]
    return ((chw - _IMAGENET_MEAN) / _IMAGENET_STD).astype(np.float32)


def predict_profile_onnx_raw(
    bgr_image: np.ndarray,
    facing_right: bool,
    heuristic_lm: LandmarkSet | None = None,
    seg: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Run 2-scale (1.00x, 1.12x) canonical TTA inference with `profile_ceph_v1.onnx`.
    Returns (xy_img[17, 2], conf[17], occ_prob[17]) or None if ONNX model is unavailable.
    """
    sess = load_profile_ceph_session()
    if sess is None:
        return None

    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    in_dim = in_meta.shape[-1] if (in_meta.shape and isinstance(in_meta.shape[-1], int)) else PROFILE_ROI_SIZE
    xy_acc = np.zeros((len(PROFILE_LANDMARK_SPECS), 2), dtype=np.float64)
    conf_acc = np.zeros(len(PROFILE_LANDMARK_SPECS), dtype=np.float64)
    occ_acc = np.zeros(len(PROFILE_LANDMARK_SPECS), dtype=np.float64)
    scales = (1.0, 1.12)

    for sm in scales:
        roi_bgr, meta = compute_canonical_profile_roi(
            bgr_image,
            facing_right=facing_right,
            heuristic_lm=heuristic_lm,
            seg=seg,
            scale_mult=sm,
            out_size=int(in_dim),
        )
        tensor = _preprocess_roi_bgr(roi_bgr)
        coords, conf, occ_prob = sess.run(None, {in_name: tensor})
        c0 = coords[0]  # (17, 2) in [0, 1]^2
        cf0 = conf[0]  # (17,) in [0, 1]
        oc0 = occ_prob[0]  # (17,) in [0, 1]
        for k in range(len(PROFILE_LANDMARK_SPECS)):
            ix, iy = roi_norm_to_image_xy(float(c0[k, 0]), float(c0[k, 1]), meta)
            xy_acc[k, 0] += ix
            xy_acc[k, 1] += iy
        conf_acc += cf0.astype(np.float64)
        occ_acc += oc0.astype(np.float64)

    n_s = float(len(scales))
    return (
        (xy_acc / n_s).astype(np.float32),
        (conf_acc / n_s).astype(np.float32),
        (occ_acc / n_s).astype(np.float32),
    )


def _snap_gonion_to_local_jaw_gradient(
    bgr_clean: np.ndarray,
    px: float,
    py: float,
    facing_right: bool,
    radius_px: int,
) -> tuple[float, float]:
    """Refine neural 64x64 Gonion prediction onto the crisp full-res mandibular border gradient within radius_px."""
    h, w = bgr_clean.shape[:2]
    r = max(3, min(18, int(radius_px)))
    x0, x1 = max(1, int(round(px)) - r), min(w - 1, int(round(px)) + r + 1)
    y0, y1 = max(1, int(round(py)) - r), min(h - 1, int(round(py)) + r + 1)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return (px, py)

    patch_gray = cv2.cvtColor(bgr_clean[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(patch_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch_gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.GaussianBlur(np.hypot(gx, gy), (5, 5), 0)
    gmax = float(np.max(gmag))
    if gmax < 12.0:
        return (px, py)

    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist_pen = np.hypot(xx - px, yy - py) / float(r)
    score = (gmag / gmax) - 0.55 * dist_pen
    by, bx = np.unravel_index(int(np.argmax(score)), score.shape)
    # Blend 55% neural DSNT center + 45% local full-res mandibular edge peak
    return (0.55 * px + 0.45 * float(x0 + bx), 0.55 * py + 0.45 * float(y0 + by))


def maybe_refine_profile_landmarks(
    bgr_clean: np.ndarray,
    heuristic_lm: LandmarkSet,
    seg: np.ndarray,
    backend: str | None = None,
    conf_threshold: float = 0.58,
    occ_threshold: float = 0.54,
) -> LandmarkSet:
    """
    Domain-decomposed conservative `hybrid` (or direct `neural`) refinement for 17 side-profile landmarks:
      1. Preserves <1px full-res CIELAB dermal contour accuracy on anterior silhouette points (0..12)
         when inside the neural anatomical corridor, while rescuing severe washout/eyeglass outliers (>11% drift).
      2. Refines 2D posterior mandibular angle (`gonion_side`) where 1D heuristics trap under earlobes/collars.
      3. Applies neural Rule-4 occlusion detection (`porion_side`, `articulare_side`, `gonion_side`, `forehead_sup`).
    """
    mode = (backend or get_landmark_backend()).strip().lower()
    if mode == "heuristic":
        return heuristic_lm

    facing_right = heuristic_lm.facing != "left"
    pred = predict_profile_onnx_raw(
        bgr_clean, facing_right=facing_right, heuristic_lm=heuristic_lm, seg=seg
    )
    if pred is None:
        return heuristic_lm

    xy_pred, conf_pred, occ_pred = pred
    na_h = heuristic_lm.pt("nasion_side")
    me_h = heuristic_lm.pt("menton_side")
    ar_h = heuristic_lm.pt("articulare_side")
    head_span = (
        max(40.0, float(np.hypot(me_h.x - na_h.x, me_h.y - na_h.y)))
        if (na_h and me_h)
        else max(60.0, 0.35 * min(heuristic_lm.image_width, heuristic_lm.image_height))
    )
    max_hybrid_shift = 0.50 * head_span
    outlier_corridor = 0.18 * head_span
    occ_eligible = {"porion_side", "articulare_side", "gonion_side", "forehead_sup"}
    h_img, w_img = seg.shape[:2]
    ear_total_px = int(((seg == CLS_L_EAR) | (seg == CLS_R_EAR)).sum())

    new_pts: dict[str, LandmarkPoint] = {}
    for k, (pid, label, group) in enumerate(PROFILE_LANDMARK_SPECS):
        h_pt = heuristic_lm.points.get(pid)
        px, py = float(xy_pred[k, 0]), float(xy_pred[k, 1])
        cf = float(conf_pred[k])
        is_occ = bool((pid in occ_eligible) and (occ_pred[k] >= occ_threshold))
        if pid in occ_eligible and mode == "hybrid":
            # Fuse neural RGB occlusion head with semantic BiSeNet evidence around predicted anatomical locus:
            # 1) Never flag visible segmented ears/clean jaw skin as occluded (prevents false positives).
            # 2) Boost recall when ear_total_px < 20 AND the predicted ear/ramus locus sits inside hair/hat/cloth/dark-hood!
            r_p = max(8, int(round(0.055 * head_span)))
            ix = int(np.clip(round(px), r_p, max(r_p, w_img - r_p - 1)))
            iy = int(np.clip(round(py), r_p, max(r_p, h_img - r_p - 1)))
            patch = seg[iy - r_p : iy + r_p + 1, ix - r_p : ix + r_p + 1]
            ear_frac = float(((patch == CLS_L_EAR) | (patch == CLS_R_EAR)).mean()) if patch.size else 0.0
            skin_frac = float((patch == CLS_SKIN).mean()) if patch.size else 0.0
            occ_sem_frac = float(np.isin(patch, [CLS_HAIR, CLS_HAT, CLS_CLOTH, 0]).mean()) if patch.size else 0.0

            if pid in ("porion_side", "articulare_side"):
                if ear_total_px >= 35 and ear_frac >= 0.08:
                    is_occ = False
                elif ear_total_px < 20 and occ_sem_frac >= 0.55 and skin_frac < 0.25:
                    is_occ = True
            elif pid == "gonion_side":
                if skin_frac >= 0.38 and occ_pred[k] < 0.80:
                    is_occ = False
                elif ear_total_px < 18 and occ_sem_frac >= 0.72 and skin_frac < 0.16 and occ_pred[k] >= 0.25:
                    is_occ = True
            elif pid == "forehead_sup":
                # Only mark superior forehead occluded if hair/hat actually covers the predicted forehead pixel
                if float(np.isin(patch, [CLS_HAIR, CLS_HAT]).mean()) < 0.55 or skin_frac >= 0.35:
                    is_occ = False

        if mode == "neural" or h_pt is None:
            new_pts[pid] = LandmarkPoint(
                id=pid,
                label=label,
                x=round(px, 2),
                y=round(py, 2),
                group=group,
                occluded=bool(occ_pred[k] >= occ_threshold),
            )
            continue

        dist = float(np.hypot(px - h_pt.x, py - h_pt.y))

        if pid == "gonion_side" and cf >= conf_threshold:
            # Check if heuristic Gonion is trapped abnormally high near Articulare/earlobe (<28% of Na-Me)
            ramus_h = (
                float(np.hypot(h_pt.x - ar_h.x, h_pt.y - ar_h.y))
                if ar_h is not None
                else 0.35 * head_span
            )
            earlobe_trapped = ramus_h < 0.27 * head_span
            if dist > max_hybrid_shift and dist > 1e-6:
                sc = max_hybrid_shift / dist
                px = h_pt.x + (px - h_pt.x) * sc
                py = h_pt.y + (py - h_pt.y) * sc
            sx, sy = _snap_gonion_to_local_jaw_gradient(
                bgr_clean, px, py, facing_right, radius_px=max(4, int(round(0.06 * head_span)))
            )
            # Trust neural+gradient rescue strongly (0.85) when heuristic was earlobe-trapped, else conservative 0.62 blend
            w_neural = 0.86 if earlobe_trapped else 0.60
            fx = w_neural * sx + (1.0 - w_neural) * h_pt.x
            fy = w_neural * sy + (1.0 - w_neural) * h_pt.y
            new_pts[pid] = LandmarkPoint(
                id=pid,
                label=label,
                x=round(fx, 2),
                y=round(fy, 2),
                group=group,
                occluded=bool(is_occ or h_pt.occluded),
            )
        elif cf >= 0.72 and dist > outlier_corridor and pid in ("forehead_sup", "glabella_side"):
            # Corridor outlier rescue: heuristic forehead/glabella washed out onto bright wall or collapsed onto eyeglass frame!
            fx = 0.78 * px + 0.22 * h_pt.x
            fy = 0.78 * py + 0.22 * h_pt.y
            new_pts[pid] = LandmarkPoint(
                id=pid,
                label=label,
                x=round(fx, 2),
                y=round(fy, 2),
                group=group,
                occluded=bool(is_occ or h_pt.occluded),
            )
        else:
            # Heuristic sub-pixel CIELAB contour agrees with neural anatomical corridor -> keep <1px dermal precision!
            new_pts[pid] = h_pt.model_copy(
                update={"occluded": bool(h_pt.occluded or is_occ)}
            )

    return LandmarkSet(
        view="side",
        image_width=heuristic_lm.image_width,
        image_height=heuristic_lm.image_height,
        facing=heuristic_lm.facing,
        points=new_pts,
    )
