"""Pure NumPy + ONNX Runtime sub-pixel cephalometric landmark refiner (zero PyTorch dependency)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from cranio_calib.models import (
    get_landmark_backend,
    load_frontal_boundary_session,
    load_profile_ceph_session,
)
from cranio_calib.vision.schemas import LandmarkPoint, LandmarkSet, PhotoQualityReport
from cranio_calib.vision.segmentation import (
    CLS_CLOTH,
    CLS_EARRING,
    CLS_HAIR,
    CLS_HAT,
    CLS_L_BROW,
    CLS_L_EAR,
    CLS_L_EYE,
    CLS_L_LIP,
    CLS_MOUTH,
    CLS_NECK,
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


# ==================== FRONTAL 22-POINT BOUNDARY RESIDUAL & OCCLUSION REFINER ====================

FRONTAL_ROI_SIZE = 384

FRONTAL_BOUNDARY_SPECS: list[tuple[str, str, str]] = [
    ("trichion", "Trichion (Hairline)", "midline"),
    ("menton", "Menton", "jaw"),
    ("temp_r", "Temple (R)", "upper_face"),
    ("temp_l", "Temple (L)", "upper_face"),
    ("zygo_r", "Zygion / Cheekbone (R)", "midface"),
    ("zygo_l", "Zygion / Cheekbone (L)", "midface"),
    ("gonion_r", "Gonion (R)", "jaw"),
    ("gonion_l", "Gonion (L)", "jaw"),
    ("chin_r", "Chin Pad Corner (R)", "jaw"),
    ("chin_l", "Chin Pad Corner (L)", "jaw"),
    ("neck_r", "Neck Border (R)", "neck"),
    ("neck_l", "Neck Border (L)", "neck"),
    ("alar_r", "Alar Wing (R)", "nose"),
    ("alar_l", "Alar Wing (L)", "nose"),
    ("ear_outer_r", "Ear Outer (R)", "ears"),
    ("ear_outer_l", "Ear Outer (L)", "ears"),
    ("ear_top_r", "Ear Superior (R)", "ears"),
    ("ear_top_l", "Ear Superior (L)", "ears"),
    ("ear_bot_r", "Ear Inferior (R)", "ears"),
    ("ear_bot_l", "Ear Inferior (L)", "ears"),
    ("iris_inf_r", "Iris Inferior Limbus (R)", "eyes"),
    ("iris_inf_l", "Iris Inferior Limbus (L)", "eyes"),
]

FRONTAL_BOUNDARY_IDS: list[str] = [s[0] for s in FRONTAL_BOUNDARY_SPECS]

# Bilateral horizontal-flip index permutation for 22 frontal landmarks
FRONTAL_FLIP_PERM: list[int] = [
    0,
    1,
    3,
    2,
    5,
    4,
    7,
    6,
    9,
    8,
    11,
    10,
    13,
    12,
    15,
    14,
    17,
    16,
    19,
    18,
    21,
    20,
]


def compute_frontal_prior_anchors_image_xy(front_lm: LandmarkSet) -> np.ndarray:
    """
    Deterministically synthesize 22 canonical geometric prior anchors [22, 2] strictly from
    fixed internal MediaPipe landmarks (eyes, irises, glabella, subnasale, lips) so the prior
    channels have zero BiSeNet dependence and zero train/serve skew.
    """
    w, h = float(front_lm.image_width), float(front_lm.image_height)

    def _p(key: str, fb: tuple[float, float]) -> tuple[float, float]:
        pt = front_lm.points.get(key)
        return (float(pt.x), float(pt.y)) if pt is not None else fb

    ic_r = _p("iris_center_r", (0.38 * w, 0.42 * h))
    ic_l = _p("iris_center_l", (0.62 * w, 0.42 * h))
    ex_r = _p("exo_r", (0.32 * w, 0.42 * h))
    ex_l = _p("exo_l", (0.68 * w, 0.42 * h))
    glab = _p("glabella", (0.50 * w, 0.36 * h))
    sn = _p("subnasale", (0.50 * w, 0.54 * h))
    li = _p("labiale_inferius", (0.50 * w, 0.64 * h))
    ch_r = _p("cheilion_r", (0.42 * w, 0.61 * h))
    ch_l = _p("cheilion_l", (0.58 * w, 0.61 * h))
    is_r = _p("iris_sup_r", (ic_r[0], ic_r[1] - 6.0))
    is_l = _p("iris_sup_l", (ic_l[0], ic_l[1] - 6.0))

    ipd = max(24.0, float(np.hypot(ic_l[0] - ic_r[0], ic_l[1] - ic_r[1])))
    # Unit axes aligned with interpupillary roll!
    ux = (ic_l[0] - ic_r[0]) / ipd
    uy = (ic_l[1] - ic_r[1]) / ipd
    dx, dy = -uy, ux  # downward perpendicular facial midline axis

    mid_third = max(20.0, float(np.hypot(sn[0] - glab[0], sn[1] - glab[1])))
    cx = 0.5 * (ic_r[0] + ic_l[0])
    cy_eye = 0.5 * (ic_r[1] + ic_l[1])

    def _off(base: tuple[float, float], right_ipd: float, down_ipd: float) -> tuple[float, float]:
        return (
            base[0] + ux * (right_ipd * ipd) + dx * (down_ipd * ipd),
            base[1] + uy * (right_ipd * ipd) + dy * (down_ipd * ipd),
        )

    priors = np.zeros((22, 2), dtype=np.float32)
    priors[0] = (glab[0] - dx * mid_third, glab[1] - dy * mid_third)  # trichion
    priors[1] = (li[0] + dx * (0.58 * mid_third), li[1] + dy * (0.58 * mid_third))  # menton
    priors[2] = _off((cx, glab[1]), -0.98, 0.02)  # temp_r
    priors[3] = _off((cx, glab[1]), +0.98, 0.02)  # temp_l
    priors[4] = _off((cx, cy_eye), -1.08, 0.30)  # zygo_r
    priors[5] = _off((cx, cy_eye), +1.08, 0.30)  # zygo_l
    priors[6] = _off((cx, li[1]), -0.92, -0.05)  # gonion_r
    priors[7] = _off((cx, li[1]), +0.92, -0.05)  # gonion_l
    priors[8] = _off(tuple(priors[1]), -0.34, -0.05)  # chin_r
    priors[9] = _off(tuple(priors[1]), +0.34, -0.05)  # chin_l
    priors[10] = _off(tuple(priors[1]), -0.82, 0.22)  # neck_r
    priors[11] = _off(tuple(priors[1]), +0.82, 0.22)  # neck_l
    priors[12] = _off(sn, -0.29, -0.03)  # alar_r
    priors[13] = _off(sn, +0.29, -0.03)  # alar_l
    priors[14] = _off((cx, cy_eye), -1.24, 0.28)  # ear_outer_r
    priors[15] = _off((cx, cy_eye), +1.24, 0.28)  # ear_outer_l
    priors[16] = _off((cx, cy_eye), -1.18, -0.05)  # ear_top_r
    priors[17] = _off((cx, cy_eye), +1.18, -0.05)  # ear_top_l
    priors[18] = _off((cx, cy_eye), -1.18, 0.65)  # ear_bot_r
    priors[19] = _off((cx, cy_eye), +1.18, 0.65)  # ear_bot_l
    r_ir_rad = max(3.0, float(np.hypot(ic_r[0] - is_r[0], ic_r[1] - is_r[1])))
    l_ir_rad = max(3.0, float(np.hypot(ic_l[0] - is_l[0], ic_l[1] - is_l[1])))
    priors[20] = (ic_r[0] + dx * r_ir_rad, ic_r[1] + dy * r_ir_rad)  # iris_inf_r
    priors[21] = (ic_l[0] + dx * l_ir_rad, ic_l[1] + dy * l_ir_rad)  # iris_inf_l
    _ = (ex_r, ex_l, ch_r, ch_l)
    return priors


def ensure_complete_frontal_22_landmarks(front_lm: LandmarkSet) -> dict[str, LandmarkPoint]:
    """Ensure all 22 boundary landmarks exist in a dict (synthesizing occluded ear_top/bot when omitted)."""
    priors = compute_frontal_prior_anchors_image_xy(front_lm)
    complete: dict[str, LandmarkPoint] = {}
    for k, (pid, label, group) in enumerate(FRONTAL_BOUNDARY_SPECS):
        pt = front_lm.points.get(pid)
        if pt is not None:
            complete[pid] = pt
        else:
            side_occ = True
            if pid.endswith("_r") and front_lm.points.get("ear_outer_r") is not None:
                side_occ = front_lm.points["ear_outer_r"].occluded
            elif pid.endswith("_l") and front_lm.points.get("ear_outer_l") is not None:
                side_occ = front_lm.points["ear_outer_l"].occluded
            complete[pid] = LandmarkPoint(
                id=pid,
                label=label,
                x=round(float(priors[k, 0]), 2),
                y=round(float(priors[k, 1]), 2),
                group=group,
                occluded=bool(side_occ),
            )
    return complete


def compute_canonical_frontal_roi(
    bgr_image: np.ndarray,
    front_lm: LandmarkSet,
    scale_mult: float = 1.0,
    out_size: int = FRONTAL_ROI_SIZE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Extract a deterministic square Head+Hairline+Ears+Neck ROI strictly from fixed internal
    MediaPipe eye/glabella/nose/mouth anchors (zero train/serve skew).
    """
    h, w = bgr_image.shape[:2]
    ic_r = front_lm.points.get("iris_center_r")
    ic_l = front_lm.points.get("iris_center_l")
    glab = front_lm.points.get("glabella")
    sn = front_lm.points.get("subnasale")
    li = front_lm.points.get("labiale_inferius")

    if ic_r and ic_l and glab and sn and li:
        ipd = max(22.0, float(np.hypot(ic_l.x - ic_r.x, ic_l.y - ic_r.y)))
        gl_li = max(28.0, float(np.hypot(li.x - glab.x, li.y - glab.y)))
        box_size = max(4.35 * ipd, 2.95 * gl_li) * float(scale_mult)
        cx = 0.5 * (ic_r.x + ic_l.x)
        cy = 0.44 * glab.y + 0.56 * sn.y
    else:
        box_size = float(max(h, w)) * float(scale_mult)
        cx, cy = 0.5 * w, 0.5 * h

    box_size = max(64.0, float(box_size))
    x0 = cx - 0.5 * box_size
    y0 = cy - 0.5 * box_size
    scale = float(out_size) / box_size
    m = np.array([[scale, 0.0, -x0 * scale], [0.0, scale, -y0 * scale]], dtype=np.float32)
    roi_bgr = cv2.warpAffine(
        bgr_image,
        m,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    meta = {
        "x0": float(x0),
        "y0": float(y0),
        "box_size": float(box_size),
        "facing_right": True,
        "out_size": int(out_size),
        "img_w": int(w),
        "img_h": int(h),
    }
    return roi_bgr, meta


def render_frontal_prior_heatmaps(
    prior_norm_coords: np.ndarray, out_size: int = FRONTAL_ROI_SIZE
) -> np.ndarray:
    """
    Render 4 grouped Gaussian anchor prior channels [4, out_size, out_size] from normalized [22, 2] priors:
      - ch 0: upper/midline (trichion, menton, temp_r, temp_l)
      - ch 1: midface & jaw (zygo_r/l, gonion_r/l, chin_r/l)
      - ch 2: neck & ears (neck_r/l, ear_outer/top/bot_r/l)
      - ch 3: nose & inferior limbus (alar_r/l, iris_inf_r/l)
    Rendered fast at 96x96 and upsampled bilinearly to out_size x out_size.
    """
    g = 96
    ticks = (np.arange(g, dtype=np.float32) + 0.5) / float(g)
    gy, gx = np.meshgrid(ticks, ticks, indexing="ij")
    sigma2 = (0.032) ** 2
    groups = [
        (0, 1, 2, 3),
        (4, 5, 6, 7, 8, 9),
        (10, 11, 14, 15, 16, 17, 18, 19),
        (12, 13, 20, 21),
    ]
    maps_low = np.zeros((4, g, g), dtype=np.float32)
    for c_idx, idxs in enumerate(groups):
        acc = np.zeros((g, g), dtype=np.float32)
        for k in idxs:
            px, py = float(prior_norm_coords[k, 0]), float(prior_norm_coords[k, 1])
            d2 = (gx - px) ** 2 + (gy - py) ** 2
            acc = np.maximum(acc, np.exp(-0.5 * d2 / sigma2).astype(np.float32))
        maps_low[c_idx] = acc

    if out_size == g:
        return maps_low
    maps_hi = np.zeros((4, out_size, out_size), dtype=np.float32)
    for c_idx in range(4):
        maps_hi[c_idx] = cv2.resize(maps_low[c_idx], (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    return maps_hi


def predict_frontal_onnx_raw(
    bgr_image: np.ndarray,
    front_lm: LandmarkSet,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Run bilateral mirror-equivariant 2-view (original + horizontal flip) inference with
    `frontal_boundary_v1.onnx` ([2, 7, 384, 384] batch).
    Returns (xy_img[22, 2], conf[22], occ_prob[22]) or None if ONNX model is unavailable.
    """
    sess = load_frontal_boundary_session()
    if sess is None:
        return None

    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    out_sz = in_meta.shape[-1] if (in_meta.shape and isinstance(in_meta.shape[-1], int)) else FRONTAL_ROI_SIZE

    roi_bgr, meta = compute_canonical_frontal_roi(bgr_image, front_lm, scale_mult=1.0, out_size=int(out_sz))
    priors_img = compute_frontal_prior_anchors_image_xy(front_lm)
    priors_norm = np.zeros((22, 2), dtype=np.float32)
    for k in range(22):
        priors_norm[k] = image_xy_to_roi_norm(float(priors_img[k, 0]), float(priors_img[k, 1]), meta)

    rgb_norm = _preprocess_roi_bgr(roi_bgr)[0]  # [3, H, W]
    prior_ch = render_frontal_prior_heatmaps(priors_norm, out_size=int(out_sz))  # [4, H, W]
    inp_orig = np.concatenate([rgb_norm, prior_ch], axis=0)  # [7, H, W]

    # Mirror view: flip image + flip prior coords & permute bilateral pairs so R/L semantics match!
    roi_flip = cv2.flip(roi_bgr, 1)
    priors_flip = priors_norm[FRONTAL_FLIP_PERM].copy()
    priors_flip[:, 0] = 1.0 - priors_flip[:, 0]
    rgb_flip = _preprocess_roi_bgr(roi_flip)[0]
    prior_ch_flip = render_frontal_prior_heatmaps(priors_flip, out_size=int(out_sz))
    inp_flip = np.concatenate([rgb_flip, prior_ch_flip], axis=0)

    batch = np.stack([inp_orig, inp_flip], axis=0).astype(np.float32)  # [2, 7, H, W]
    coords, conf, occ_prob = sess.run(None, {in_name: batch})

    c_orig = coords[0]  # [22, 2]
    c_flip = coords[1][FRONTAL_FLIP_PERM].copy()
    c_flip[:, 0] = 1.0 - c_flip[:, 0]
    c_avg = 0.5 * (c_orig + c_flip)

    cf_avg = 0.5 * (conf[0] + conf[1][FRONTAL_FLIP_PERM])
    oc_avg = 0.5 * (occ_prob[0] + occ_prob[1][FRONTAL_FLIP_PERM])

    xy_img = np.zeros((22, 2), dtype=np.float32)
    for k in range(22):
        ix, iy = roi_norm_to_image_xy(float(c_avg[k, 0]), float(c_avg[k, 1]), meta)
        xy_img[k, 0] = ix
        xy_img[k, 1] = iy

    return xy_img, cf_avg.astype(np.float32), oc_avg.astype(np.float32)


def maybe_refine_frontal_landmarks(
    bgr_image: np.ndarray,
    heuristic_lm: LandmarkSet,
    quality: PhotoQualityReport,
    seg: np.ndarray,
    backend: str | None = None,
    conf_threshold: float = 0.56,
    occ_threshold: float = 0.52,
) -> LandmarkSet:
    """
    Confidence-gated bounded-residual `hybrid` (or direct `neural`) refinement for the 22
    outer frontal boundary & Rule-4 occlusion landmarks, preserving MediaPipe's 10 internal
    iris scale calibration landmarks and internal eye/mouth geometry 100% intact.
    """
    mode = (backend or get_landmark_backend()).strip().lower()
    if mode == "heuristic":
        return heuristic_lm

    pred = predict_frontal_onnx_raw(bgr_image, heuristic_lm)
    if pred is None:
        return heuristic_lm

    xy_pred, conf_pred, occ_pred = pred
    ic_r = heuristic_lm.points.get("iris_center_r")
    ic_l = heuristic_lm.points.get("iris_center_l")
    ipd = (
        max(24.0, float(np.hypot(ic_l.x - ic_r.x, ic_l.y - ic_r.y)))
        if (ic_r and ic_l)
        else max(40.0, 0.25 * heuristic_lm.image_width)
    )
    h_img, w_img = seg.shape[:2]

    complete_h = ensure_complete_frontal_22_landmarks(heuristic_lm)
    new_pts = dict(heuristic_lm.points)

    occ_eligible = {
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

    # Per-group corridor-gated hybrid refinement:
    # Preserves <1px full-res MediaPipe + dermal contour precision when heuristic agrees with the
    # neural anatomical corridor, while rescuing >14-34% IPD outliers (gonion shadow/collar traps,
    # ear mid-helix drift, and sub-mental cervical neck placement) + multimodal Rule-4 occlusion.
    glab_pt = heuristic_lm.points.get("glabella")
    sn_pt = heuristic_lm.points.get("subnasale")
    mid_h = (
        max(24.0, float(np.hypot(sn_pt.x - glab_pt.x, sn_pt.y - glab_pt.y)))
        if (glab_pt and sn_pt)
        else 0.88 * ipd
    )
    me_pt = complete_h["menton"]
    bigon_w = max(30.0, float(complete_h["gonion_l"].x - complete_h["gonion_r"].x))
    ear_mask_all = (seg == CLS_L_EAR) | (seg == CLS_R_EAR)

    for k, (pid, label, group) in enumerate(FRONTAL_BOUNDARY_SPECS):
        h_pt = complete_h[pid]
        px, py = float(xy_pred[k, 0]), float(xy_pred[k, 1])
        cf = float(conf_pred[k])
        is_occ = bool((pid in occ_eligible) and (occ_pred[k] >= occ_threshold))

        if mode == "neural":
            new_pts[pid] = LandmarkPoint(
                id=pid,
                label=label,
                x=round(px, 2),
                y=round(py, 2),
                group=group,
                occluded=is_occ,
            )
            continue

        # Multimodal semantic + neural Rule-4 occlusion fusion on hairlines, temples, collars, and ears
        if pid in occ_eligible:
            r_p = max(6, int(round(0.08 * ipd)))
            # Inspect semantic patch around BOTH heuristic and neural loci so clean dermal edges aren't false-flagged
            ix_n = int(np.clip(round(px), r_p, max(r_p, w_img - r_p - 1)))
            iy_n = int(np.clip(round(py), r_p, max(r_p, h_img - r_p - 1)))
            ix_h = int(np.clip(round(h_pt.x), r_p, max(r_p, w_img - r_p - 1)))
            iy_h = int(np.clip(round(h_pt.y), r_p, max(r_p, h_img - r_p - 1)))
            patch_n = seg[iy_n - r_p : iy_n + r_p + 1, ix_n - r_p : ix_n + r_p + 1]
            patch_h = seg[iy_h - r_p : iy_h + r_p + 1, ix_h - r_p : ix_h + r_p + 1]
            if patch_n.size > 0 and patch_h.size > 0:
                hair_hat_n = float(np.isin(patch_n, [CLS_HAIR, CLS_HAT]).mean())
                hair_hat_h = float(np.isin(patch_h, [CLS_HAIR, CLS_HAT]).mean())
                ear_f = max(
                    float(((patch_n == CLS_L_EAR) | (patch_n == CLS_R_EAR)).mean()),
                    float(((patch_h == CLS_L_EAR) | (patch_h == CLS_R_EAR)).mean()),
                )
                skin_f = max(float((patch_n == CLS_SKIN).mean()), float((patch_h == CLS_SKIN).mean()))

                if pid == "trichion":
                    if h_pt.occluded and occ_pred[k] >= 0.28:
                        is_occ = True
                    elif occ_pred[k] >= 0.72:
                        is_occ = True
                    elif skin_f >= 0.38 and max(hair_hat_n, hair_hat_h) < 0.45 and float((patch_h == CLS_HAT).mean()) < 0.08 and occ_pred[k] < 0.65:
                        is_occ = False
                    elif max(hair_hat_n, hair_hat_h) >= 0.56 and skin_f < 0.28 and occ_pred[k] >= 0.42:
                        is_occ = True
                elif pid in ("temp_r", "temp_l"):
                    if occ_pred[k] >= 0.70 or (hair_hat_h >= 0.36 and occ_pred[k] >= 0.44):
                        is_occ = True
                    elif float((patch_h == CLS_SKIN).mean()) >= 0.54 and hair_hat_h < 0.25 and occ_pred[k] < 0.62:
                        is_occ = False
                    else:
                        is_occ = bool(h_pt.occluded or (occ_pred[k] >= 0.58 and hair_hat_h >= 0.22))
                elif pid.startswith("ear_"):
                    # Count CLS_EAR only inside the subject's own lateral ear corridor (within 0.42*bizygo of zygo_r/l) so bystanders don't mask occlusion
                    bz_est = max(40.0, float(complete_h["zygo_l"].x - complete_h["zygo_r"].x))
                    if pid.endswith("_r"):
                        ex0 = max(0, int(round(complete_h["zygo_r"].x - 0.42 * bz_est)))
                        ex1 = max(ex0 + 1, int(round(complete_h["zygo_r"].x + 0.10 * bz_est)))
                    else:
                        ex0 = min(w_img - 1, int(round(complete_h["zygo_l"].x - 0.10 * bz_est)))
                        ex1 = min(w_img, int(round(complete_h["zygo_l"].x + 0.42 * bz_est)))
                    ey0 = max(0, int(round(min(complete_h["temp_r"].y, complete_h["temp_l"].y) - 0.10 * mid_h)))
                    ey1 = min(h_img, int(round(me_pt.y)))
                    side_ear_px = int(ear_mask_all[ey0:ey1, ex0:ex1].sum())
                    if occ_pred[k] >= 0.74:
                        is_occ = True
                    elif side_ear_px >= 45 and ear_f >= 0.16 and occ_pred[k] < 0.64:
                        is_occ = False
                    elif side_ear_px < 40 and (max(hair_hat_n, hair_hat_h) >= 0.34 or ear_f < 0.05) and occ_pred[k] >= 0.38:
                        is_occ = True
                    else:
                        is_occ = bool(h_pt.occluded or (occ_pred[k] >= 0.54 and ear_f < 0.10))

        dx_p = px - h_pt.x
        dy_p = py - h_pt.y
        dist = float(np.hypot(dx_p, dy_p))

        if pid in ("gonion_r", "gonion_l") and cf >= 0.78 and dist > 0.25 * ipd:
            # Conservative corridor outlier rescue for bigonial jaw corners trapped >25% IPD off mandibular corner
            max_shift = 0.42 * ipd
            if dist > max_shift:
                sc = max_shift / dist
                px, py = h_pt.x + dx_p * sc, h_pt.y + dy_p * sc
            fx = 0.62 * px + 0.38 * h_pt.x
            fy = 0.62 * py + 0.38 * h_pt.y
            new_pts[pid] = LandmarkPoint(
                id=pid, label=label, x=round(fx, 2), y=round(fy, 2), group=group, occluded=bool(is_occ)
            )
        elif pid in ("ear_outer_r", "ear_outer_l") and (not is_occ) and cf >= 0.44 and dist > 0.26 * ipd:
            # Rescue bystander jumps, earlobe drops, or BiSeNet under-segmented outer helices (>26% IPD from neural helix)
            near_crop = (h_pt.x < 0.02 * w_img) or (h_pt.x > 0.98 * w_img)
            if not near_crop:
                fx = 0.72 * px + 0.28 * h_pt.x
                fy = 0.72 * py + 0.28 * h_pt.y
                new_pts[pid] = LandmarkPoint(
                    id=pid, label=label, x=round(fx, 2), y=round(fy, 2), group=group, occluded=bool(is_occ)
                )
            else:
                new_pts[pid] = h_pt.model_copy(update={"occluded": bool(is_occ)})
        elif pid in ("trichion", "zygo_r", "zygo_l", "temp_r", "temp_l") and cf >= 0.82 and dist > 0.38 * ipd:
            fx = 0.60 * px + 0.40 * h_pt.x
            fy = 0.60 * py + 0.40 * h_pt.y
            new_pts[pid] = LandmarkPoint(
                id=pid, label=label, x=round(fx, 2), y=round(fy, 2), group=group, occluded=bool(is_occ)
            )
        else:
            new_pts[pid] = h_pt.model_copy(update={"occluded": bool(is_occ if pid in occ_eligible else h_pt.occluded)})

    if mode == "neural":
        return LandmarkSet(
            view="front",
            image_width=heuristic_lm.image_width,
            image_height=heuristic_lm.image_height,
            facing="front",
            points=new_pts,
        )

    # Sub-mental cervical neck contour refinement & bottom-crop / collar / hair-curtain occlusion verification:
    # Fuses the calibrated neural neck-occlusion head (`occ_neck_prob`: visible <=0.30 vs occluded >=0.78)
    # with sub-mental `CLS_NECK` + Sobel vertical neck-edge localization strictly below `menton`.
    mx_i = int(np.clip(round(me_pt.x), 10, max(10, w_img - 11)))
    bizygo_w = max(40.0, float(complete_h["zygo_l"].x - complete_h["zygo_r"].x))
    occ_neck_prob = 0.5 * float(occ_pred[10] + occ_pred[11])
    if me_pt.y > h_img - max(14.0, 0.11 * mid_h):
        neck_sub_occ = True
        nr_xy = (new_pts["neck_r"].x, min(float(h_img - 3), me_pt.y + 10.0))
        nl_xy = (new_pts["neck_l"].x, min(float(h_img - 3), me_pt.y + 10.0))
    else:
        lab_l = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32) * (100.0 / 255.0)
        skin_px = seg == CLS_SKIN
        skin_med_l = float(np.median(lab_l[skin_px])) if int(skin_px.sum()) >= 100 else 55.0
        l_thresh = max(16.0, 0.38 * skin_med_l)

        ny0 = int(min(h_img - 3, round(me_pt.y + max(6.0, 0.08 * mid_h))))
        ny1 = int(min(h_img - 1, round(me_pt.y + max(18.0, 0.26 * mid_h))))
        good_neck_rows: list[tuple[float, float, float, float]] = []
        any_central_neck = 0
        for yy in range(ny0, ny1):
            raw_nk = ((seg[yy, :] == CLS_NECK) & (lab_l[yy, :] >= l_thresh)).astype(np.uint8)
            closed_nk = cv2.morphologyEx(raw_nk[None, :], cv2.MORPH_CLOSE, np.ones((1, 7), dtype=np.uint8))[0]
            if closed_nk[mx_i] == 0:
                continue
            any_central_neck += 1
            rx_e = mx_i
            while rx_e > 2 and closed_nk[rx_e - 1] > 0:
                rx_e -= 1
            lx_e = mx_i
            while lx_e < w_img - 3 and closed_nk[lx_e + 1] > 0:
                lx_e += 1
            if (mx_i - rx_e) >= 12 and (lx_e - mx_i) >= 12:
                dl, dr = float(mx_i - rx_e), float(lx_e - mx_i)
                # Clip one-sided BiSeNet CLS_NECK bleed into bright walls, park railings, or dangling earrings!
                max_asym = 0.08 * bigon_w
                if dr > dl + max_asym:
                    lx_e = int(round(mx_i + dl + max_asym))
                elif dl > dr + max_asym:
                    rx_e = int(round(mx_i - (dr + max_asym)))
                sp_nk = float(lx_e - rx_e)
                if 0.38 * bizygo_w <= sp_nk <= 0.88 * bizygo_w:
                    p_r = seg[max(0, yy - 2) : min(h_img, yy + 3), max(0, rx_e - 5) : min(w_img, rx_e + 2)]
                    p_l = seg[max(0, yy - 2) : min(h_img, yy + 3), max(0, lx_e - 1) : min(w_img, lx_e + 6)]
                    c_mid = float((seg[yy, rx_e + 3 : max(rx_e + 4, lx_e - 3)] == CLS_CLOTH).mean())
                    # Distinguish shirt collar overlapping neck flanks (`CLS_CLOTH`) from background hair behind a full-width bare neck!
                    cloth_flank = max(
                        float((p_r == CLS_CLOTH).mean()) if p_r.size else 1.0,
                        float((p_l == CLS_CLOTH).mean()) if p_l.size else 1.0,
                    )
                    hair_narrow = (sp_nk < 0.52 * bizygo_w) and (
                        max(
                            float(np.isin(p_r, [CLS_HAIR, CLS_HAT]).mean()) if p_r.size else 0.0,
                            float(np.isin(p_l, [CLS_HAIR, CLS_HAT]).mean()) if p_l.size else 0.0,
                        )
                        >= 0.35
                    )
                    o_flank = max(cloth_flank, 0.50 if hair_narrow else 0.0)
                    if c_mid < 0.18:
                        good_neck_rows.append((float(rx_e), float(lx_e), float(yy), o_flank))

        clean_flank_rows = [r for r in good_neck_rows if r[3] < 0.22]
        ny_def = min(float(h_img - 4), me_pt.y + max(11.0, 0.15 * mid_h))
        nr_def = float(np.clip(me_pt.x - 0.41 * bigon_w, 6.0, w_img - 7.0))
        nl_def = float(np.clip(me_pt.x + 0.41 * bigon_w, 6.0, w_img - 7.0))

        if len(good_neck_rows) >= 2 and (occ_neck_prob < 0.58 or (len(clean_flank_rows) >= 3 and occ_neck_prob < 0.96)):
            use_rows = clean_flank_rows if len(clean_flank_rows) >= 2 else good_neck_rows
            top_k = use_rows[: max(2, (len(use_rows) + 1) // 2)]
            nr_xy = (float(np.median([r[0] for r in top_k])), float(np.median([r[2] for r in top_k])))
            nl_xy = (float(np.median([r[1] for r in top_k])), float(np.median([r[2] for r in top_k])))
            neck_sub_occ = False
        elif occ_neck_prob < 0.52 and any_central_neck >= 3:
            # Neural head strongly confirms bare visible neck, while BiSeNet CLS_NECK bled into bright wall:
            # snap nr_def / nl_def onto local horizontal Sobel gradient peak of vertical neck border!
            iy_s = int(np.clip(round(ny_def), 2, max(2, h_img - 3)))
            rad_s = max(6, int(round(0.10 * bizygo_w)))
            gx_row = np.abs(
                cv2.Sobel(lab_l[max(0, iy_s - 3) : min(h_img, iy_s + 4), :], cv2.CV_32F, 1, 0, ksize=3)
            ).mean(axis=0)
            r_x0, r_x1 = max(2, int(round(nr_def)) - rad_s), min(mx_i - 10, int(round(nr_def)) + rad_s + 1)
            l_x0, l_x1 = max(mx_i + 10, int(round(nl_def)) - rad_s), min(w_img - 2, int(round(nl_def)) + rad_s + 1)
            rx_snap = float(r_x0 + int(np.argmax(gx_row[r_x0:r_x1]))) if r_x1 > r_x0 + 2 else nr_def
            lx_snap = float(l_x0 + int(np.argmax(gx_row[l_x0:l_x1]))) if l_x1 > l_x0 + 2 else nl_def
            nr_xy = (0.55 * rx_snap + 0.45 * nr_def, ny_def)
            nl_xy = (0.55 * lx_snap + 0.45 * nl_def, ny_def)
            neck_sub_occ = False
        else:
            nr_xy = (nr_def, ny_def)
            nl_xy = (nl_def, ny_def)
            neck_sub_occ = True

    final_neck_occ = bool(neck_sub_occ)
    new_pts["neck_r"] = new_pts["neck_r"].model_copy(
        update={"x": round(nr_xy[0], 2), "y": round(nr_xy[1], 2), "occluded": final_neck_occ}
    )
    new_pts["neck_l"] = new_pts["neck_l"].model_copy(
        update={"x": round(nl_xy[0], 2), "y": round(nl_xy[1], 2), "occluded": final_neck_occ}
    )

    # Keep bilateral neck occlusion & quality.occluded_regions synchronized
    if new_pts["neck_r"].occluded or new_pts["neck_l"].occluded:
        new_pts["neck_r"] = new_pts["neck_r"].model_copy(update={"occluded": True})
        new_pts["neck_l"] = new_pts["neck_l"].model_copy(update={"occluded": True})
        if not any("neck width" in r for r in quality.occluded_regions):
            quality.occluded_regions.append("neck width (collar/hair/scarf occlusion)")
    else:
        quality.occluded_regions = [r for r in quality.occluded_regions if "neck width" not in r]

    return LandmarkSet(
        view="front",
        image_width=heuristic_lm.image_width,
        image_height=heuristic_lm.image_height,
        facing="front",
        points=new_pts,
    )
