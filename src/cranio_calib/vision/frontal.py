"""Frontal view landmark extraction (MediaPipe 478 + BiSeNet 19-class) and CIELAB colorimetry."""

from __future__ import annotations

from functools import lru_cache
import math

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from cranio_calib.models import ensure_face_landmarker_model
from cranio_calib.vision.schemas import (
    ColorimetrySignals,
    LandmarkPoint,
    LandmarkSet,
    PhotoQualityReport,
)
from cranio_calib.vision.segmentation import (
    CLS_CLOTH,
    CLS_EYEGLASS,
    CLS_HAIR,
    CLS_HAT,
    CLS_L_BROW,
    CLS_L_EAR,
    CLS_L_EYE,
    CLS_L_LIP,
    CLS_NECK,
    CLS_NOSE,
    CLS_R_BROW,
    CLS_R_EAR,
    CLS_R_EYE,
    CLS_SKIN,
    CLS_U_LIP,
    parse_face_semantics,
)


@lru_cache(maxsize=1)
def _cached_face_landmarker() -> mp_vision.FaceLandmarker:
    model_path = ensure_face_landmarker_model()
    opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
        min_face_detection_confidence=0.35,
        min_face_presence_confidence=0.35,
    )
    return mp_vision.FaceLandmarker.create_from_options(opts)


def _euler_from_matrix(mat4: np.ndarray) -> tuple[float, float, float]:
    """Extract (yaw_deg, pitch_deg, roll_deg) from MediaPipe 4x4 facial transform matrix."""
    r = mat4[:3, :3]
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(-r[1, 2], r[2, 2]))
        yaw = math.degrees(math.atan2(r[0, 2], sy))
        roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    else:
        pitch = math.degrees(math.atan2(r[2, 1], r[1, 1]))
        yaw = math.degrees(math.atan2(r[0, 2], sy))
        roll = 0.0
    return (round(yaw, 2), round(pitch, 2), round(roll, 2))


def _scan_skin_horizontal_span(
    seg: np.ndarray, y_center: int, half_band: int, x_min_ref: float, x_max_ref: float
) -> tuple[float | None, float | None, bool]:
    """Find outer skin horizontal boundaries in a horizontal band, checking for hair occlusion."""
    h, w = seg.shape
    y0 = max(0, y_center - half_band)
    y1 = min(h, y_center + half_band + 1)
    if y1 <= y0:
        return None, None, True

    band = seg[y0:y1, :]
    face_fg = np.isin(
        band,
        [CLS_SKIN, CLS_NOSE, CLS_L_BROW, CLS_R_BROW, CLS_L_EYE, CLS_R_EYE, CLS_U_LIP, CLS_L_LIP],
    )
    cols = np.where(face_fg.mean(axis=0) >= 0.25)[0]
    if len(cols) < 10:
        return None, None, True

    left_x = float(cols[0])
    right_x = float(cols[-1])

    # Check if hair encroaches significantly inside expected reference span
    hair_band = band == CLS_HAIR
    pad = max(4, int(0.03 * (x_max_ref - x_min_ref)))
    left_hair = bool(
        left_x > x_min_ref + pad
        and hair_band[:, max(0, int(left_x) - pad) : int(left_x) + 1].mean() > 0.35
    )
    right_hair = bool(
        right_x < x_max_ref - pad
        and hair_band[:, int(right_x) : min(w, int(right_x) + pad + 1)].mean() > 0.35
    )
    return left_x, right_x, (left_hair or right_hair)


def extract_frontal_analysis(
    bgr_image: np.ndarray, iris_diameter_mm: float = 11.85
) -> tuple[LandmarkSet | None, PhotoQualityReport, ColorimetrySignals, np.ndarray]:
    """
    Run MediaPipe 478 + BiSeNet 19-class semantic parsing on the frontal reference image.
    Returns (front_landmarks, quality_report, colorimetry_signals, semantic_map).
    """
    h, w = bgr_image.shape[:2]
    seg = parse_face_semantics(bgr_image)
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    detector = _cached_face_landmarker()
    res = detector.detect(mp_img)

    quality = PhotoQualityReport(front_detected=bool(res.face_landmarks))
    if not res.face_landmarks:
        quality.photo_limitations.append("No frontal face detected by MediaPipe Face Landmarker")
        return None, quality, ColorimetrySignals(), seg

    lms = res.face_landmarks[0]

    def mpxy(idx: int) -> tuple[float, float]:
        return (float(lms[idx].x * w), float(lms[idx].y * h))

    def mpmid(i1: int, i2: int) -> tuple[float, float]:
        x1, y1 = mpxy(i1)
        x2, y2 = mpxy(i2)
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    # Head pose from 4x4 matrix
    if res.facial_transformation_matrixes:
        mat4 = np.array(res.facial_transformation_matrixes[0], dtype=np.float64)
        yaw, pitch, roll = _euler_from_matrix(mat4)
        quality.yaw_deg = yaw
        quality.pitch_deg = pitch
        quality.roll_deg = roll
        if abs(yaw) > 6.0:
            quality.pose_warnings.append(f"Frontal head yaw is {yaw:+.1f}° (ideal 0° ± 5°)")
        if abs(pitch) > 8.0:
            quality.pose_warnings.append(f"Frontal head pitch is {pitch:+.1f}° (ideal eye-level 0° ± 7°)")
        if abs(roll) > 5.0:
            quality.pose_warnings.append(
                f"Head roll is {roll:+.1f}° (auto-corrected via inter-canthal/midline axes)"
            )

    # Blendshape expression checks
    if res.face_blendshapes:
        bmap = {b.category_name: float(b.score) for b in res.face_blendshapes[0]}
        if bmap.get("jawOpen", 0.0) > 0.18:
            quality.expression_warnings.append("Jaw appears open (teeth not in light occlusion)")
        if max(bmap.get("mouthSmileLeft", 0.0), bmap.get("mouthSmileRight", 0.0)) > 0.25:
            quality.expression_warnings.append("Non-neutral smile detected (skews mouth/cheek metrics)")
        if max(bmap.get("eyeSquintLeft", 0.0), bmap.get("eyeSquintRight", 0.0)) > 0.35:
            quality.expression_warnings.append("Eye squinting detected (skews palpebral aperture & sclera show)")
        if max(bmap.get("browInnerUp", 0.0), bmap.get("browOuterUpLeft", 0.0)) > 0.32:
            quality.expression_warnings.append("Elevated eyebrows detected (skews eye-to-brow distance)")

    # Eyeglasses check
    if float((seg == CLS_EYEGLASS).sum()) / float(h * w) > 0.008:
        quality.occluded_regions.append("eyeglasses")
        quality.photo_limitations.append("Eyeglasses detected obscuring periorbital/canthal region")

    pts: dict[str, LandmarkPoint] = {}

    def add_pt(
        pid: str,
        label: str,
        xy: tuple[float, float],
        group: str,
        occluded: bool = False,
    ) -> None:
        pts[pid] = LandmarkPoint(
            id=pid,
            label=label,
            x=round(float(xy[0]), 2),
            y=round(float(xy[1]), 2),
            group=group,
            occluded=occluded,
        )

    # Core midline points: separate supraorbital Glabella (for Facial Thirds) from Mid-Brow (for FWHR)
    glabella_xy = mpxy(9)
    mid_brow_r = mpmid(55, 105)
    mid_brow_l = mpmid(285, 334)
    mid_brow_xy = ((mid_brow_r[0] + mid_brow_l[0]) * 0.5, (mid_brow_r[1] + mid_brow_l[1]) * 0.5)
    nasion_xy = mpxy(168)
    pronasale_xy = mpxy(4)
    subnasale_xy = mpxy(2)
    lab_sup_xy = mpxy(0)
    cupid_r_xy = mpxy(37)
    cupid_l_xy = mpxy(267)
    stom_up_xy = mpxy(13)
    stom_lo_xy = mpxy(14)
    lab_inf_xy = mpxy(17)
    menton_mp = mpxy(152)

    # Refine menton with BiSeNet skin bottom at midline column if clean (no beard/neck merge)
    mid_x_i = int(np.clip(round(menton_mp[0]), 4, w - 5))
    menton_xy = menton_mp
    skin_mid_rows = np.where(seg[:, mid_x_i - 3 : mid_x_i + 4] == CLS_SKIN)[0]
    if len(skin_mid_rows) > 0:
        seg_bottom_y = float(np.percentile(skin_mid_rows, 99.5))
        if abs(seg_bottom_y - menton_mp[1]) <= 0.08 * h:
            menton_xy = (menton_mp[0], 0.55 * menton_mp[1] + 0.45 * seg_bottom_y)

    # Trichion (hairline) detection via BiSeNet skin -> hair/hat/bg upward ray along midline vector
    vx = glabella_xy[0] - subnasale_xy[0]
    vy = glabella_xy[1] - subnasale_xy[1]
    vnorm = max(1e-6, math.hypot(vx, vy))
    ux, uy = vx / vnorm, vy / vnorm
    mid_third_h = math.hypot(subnasale_xy[0] - glabella_xy[0], subnasale_xy[1] - glabella_xy[1])

    mp_forehead_top = mpxy(10)
    trichion_xy = (glabella_xy[0] + ux * mid_third_h, glabella_xy[1] + uy * mid_third_h)
    trichion_occluded = False

    last_skin_pt: tuple[float, float] | None = None
    saw_hair_or_hat = False
    hat_hits = 0
    max_scan = int(mid_third_h * 1.75)
    for step in range(4, max(10, max_scan), 2):
        sx = int(round(glabella_xy[0] + ux * step))
        sy = int(round(glabella_xy[1] + uy * step))
        if sx < 2 or sx >= w - 2 or sy < 1 or sy >= h - 1:
            # Hit top of image before hairline ended!
            if step < mid_third_h * 0.85:
                trichion_occluded = True
            break
        patch = seg[max(0, sy - 1) : min(h, sy + 2), max(0, sx - 2) : min(w, sx + 3)]
        skin_frac = float((patch == CLS_SKIN).mean())
        hair_frac = float((patch == CLS_HAIR).mean())
        hat_frac = float((patch == CLS_HAT).mean())
        if hat_frac > 0.3:
            hat_hits += 1
        if skin_frac >= 0.45:
            last_skin_pt = (float(sx), float(sy))
        elif hair_frac >= 0.35 or hat_frac >= 0.35:
            saw_hair_or_hat = True
            if last_skin_pt is not None:
                break

    if hat_hits > 2:
        trichion_occluded = True
        quality.occluded_regions.append("hairline (hat/headwear)")
    elif last_skin_pt is not None:
        upper_span = math.hypot(
            last_skin_pt[0] - glabella_xy[0], last_skin_pt[1] - glabella_xy[1]
        )
        # If bangs drop far down forehead (< 58% of midface third), flag hairline occluded by bangs
        if saw_hair_or_hat and upper_span < 0.58 * mid_third_h:
            trichion_occluded = True
            trichion_xy = last_skin_pt
            quality.occluded_regions.append("hairline/trichion (covered by bangs/fringe)")
        else:
            trichion_xy = last_skin_pt
    else:
        trichion_xy = mp_forehead_top
        trichion_occluded = True
        quality.occluded_regions.append("hairline/trichion")

    add_pt("trichion", "Trichion (Hairline)", trichion_xy, "midline", occluded=trichion_occluded)
    add_pt("glabella", "Glabella", glabella_xy, "midline")
    add_pt("mid_brow", "Mid-Brow (FWHR Top)", mid_brow_xy, "midline")
    add_pt("nasion", "Nasion", nasion_xy, "midline")
    add_pt("pronasale_front", "Pronasale (Tip)", pronasale_xy, "nose")
    add_pt("subnasale", "Subnasale", subnasale_xy, "nose")
    add_pt("labiale_superius", "Labiale Superius", lab_sup_xy, "lips")
    add_pt("cupid_peak_r", "Cupid Peak (R)", cupid_r_xy, "lips")
    add_pt("cupid_peak_l", "Cupid Peak (L)", cupid_l_xy, "lips")
    add_pt("stomion_upper", "Stomion (Upper)", stom_up_xy, "lips")
    add_pt("stomion_lower", "Stomion (Lower)", stom_lo_xy, "lips")
    add_pt("labiale_inferius", "Labiale Inferius", lab_inf_xy, "lips")
    add_pt("menton", "Menton", menton_xy, "jaw")

    # Iris landmarks (468..472 subject right / img-left; 473..477 subject left / img-right)
    r_iris_pts = [mpxy(i) for i in (469, 470, 471, 472)]
    l_iris_pts = [mpxy(i) for i in (474, 475, 476, 477)]
    r_iris_c = mpxy(468)
    l_iris_c = mpxy(473)

    r_xs, r_ys = [p[0] for p in r_iris_pts], [p[1] for p in r_iris_pts]
    l_xs, l_ys = [p[0] for p in l_iris_pts], [p[1] for p in l_iris_pts]

    add_pt("iris_center_r", "Iris Center (R)", r_iris_c, "eyes")
    add_pt("iris_lat_r", "Iris Lateral (R)", (min(r_xs), r_iris_c[1]), "eyes")
    add_pt("iris_med_r", "Iris Medial (R)", (max(r_xs), r_iris_c[1]), "eyes")
    add_pt("iris_sup_r", "Iris Superior (R)", (r_iris_c[0], min(r_ys)), "eyes")
    add_pt("iris_inf_r", "Iris Inferior (R)", (r_iris_c[0], max(r_ys)), "eyes")

    add_pt("iris_center_l", "Iris Center (L)", l_iris_c, "eyes")
    add_pt("iris_med_l", "Iris Medial (L)", (min(l_xs), l_iris_c[1]), "eyes")
    add_pt("iris_lat_l", "Iris Lateral (L)", (max(l_xs), l_iris_c[1]), "eyes")
    add_pt("iris_sup_l", "Iris Superior (L)", (l_iris_c[0], min(l_ys)), "eyes")
    add_pt("iris_inf_l", "Iris Inferior (L)", (l_iris_c[0], max(l_ys)), "eyes")

    hvid_px = 0.5 * ((max(r_xs) - min(r_xs)) + (max(l_xs) - min(l_xs)))
    quality.iris_diameter_px = round(hvid_px, 2)
    quality.mm_per_px = round(iris_diameter_mm / max(1.0, hvid_px), 5)

    # Canthi, eyelids, and eyebrows
    add_pt("exo_r", "Lateral Canthus (R)", mpxy(33), "eyes")
    add_pt("endo_r", "Medial Canthus (R)", mpxy(133), "eyes")
    add_pt("upper_lid_r", "Upper Eyelid (R)", mpxy(159), "eyes")
    add_pt("lower_lid_r", "Lower Eyelid (R)", mpxy(145), "eyes")
    add_pt("upper_lid_med_r", "Medial Upper Lid (R)", mpxy(157), "eyes")
    add_pt("lower_lid_med_r", "Medial Lower Lid (R)", mpxy(154), "eyes")
    add_pt("upper_lid_lat_r", "Lateral Upper Lid (R)", mpxy(161), "eyes")

    add_pt("exo_l", "Lateral Canthus (L)", mpxy(263), "eyes")
    add_pt("endo_l", "Medial Canthus (L)", mpxy(362), "eyes")
    add_pt("upper_lid_l", "Upper Eyelid (L)", mpxy(386), "eyes")
    add_pt("lower_lid_l", "Lower Eyelid (L)", mpxy(374), "eyes")
    add_pt("upper_lid_med_l", "Medial Upper Lid (L)", mpxy(384), "eyes")
    add_pt("lower_lid_med_l", "Medial Lower Lid (L)", mpxy(381), "eyes")
    add_pt("upper_lid_lat_l", "Lateral Upper Lid (L)", mpxy(388), "eyes")

    # Eyebrows: track medial start, upward arch peak (for Eyebrow Tilt), and outer tail (for Extension)
    brow_med_r = mpmid(55, 107)
    brow_peak_r = mpmid(63, 105)
    brow_lat_r = mpmid(46, 70)
    brow_inf_r = mpxy(52)
    brow_inf_lat_r = mpxy(53)

    brow_med_l = mpmid(285, 336)
    brow_peak_l = mpmid(293, 334)
    brow_lat_l = mpmid(276, 300)
    brow_inf_l = mpxy(282)
    brow_inf_lat_l = mpxy(283)

    # Note: in CelebAMask-HQ subject-perspective labels, left side of image is CLS_R_BROW or CLS_L_BROW depending on model flip;
    # safely union both brow classes on each half of midline!
    brow_mask = (seg == CLS_L_BROW) | (seg == CLS_R_BROW)
    r_brow_cols = np.where(brow_mask[:, :mid_x_i])[1]
    l_brow_cols = np.where(brow_mask[:, mid_x_i:])[1]
    if len(r_brow_cols) > 25:
        seg_lat_rx = float(np.percentile(r_brow_cols, 2.0))
        if abs(seg_lat_rx - brow_lat_r[0]) < 0.06 * w:
            brow_lat_r = (min(brow_lat_r[0], seg_lat_rx), brow_lat_r[1])
    if len(l_brow_cols) > 25:
        seg_lat_lx = float(mid_x_i + np.percentile(l_brow_cols, 98.0))
        if abs(seg_lat_lx - brow_lat_l[0]) < 0.06 * w:
            brow_lat_l = (max(brow_lat_l[0], seg_lat_lx), brow_lat_l[1])

    add_pt("brow_med_r", "Brow Medial (R)", brow_med_r, "brows")
    add_pt("brow_peak_r", "Brow Arch Peak (R)", brow_peak_r, "brows")
    add_pt("brow_lat_r", "Brow Lateral Tail (R)", brow_lat_r, "brows")
    add_pt("brow_inf_r", "Brow Inferior (R)", brow_inf_r, "brows")
    add_pt("brow_inf_lat_r", "Brow Lateral Inf (R)", brow_inf_lat_r, "brows")

    add_pt("brow_med_l", "Brow Medial (L)", brow_med_l, "brows")
    add_pt("brow_peak_l", "Brow Arch Peak (L)", brow_peak_l, "brows")
    add_pt("brow_lat_l", "Brow Lateral Tail (L)", brow_lat_l, "brows")
    add_pt("brow_inf_l", "Brow Inferior (L)", brow_inf_l, "brows")
    add_pt("brow_inf_lat_l", "Brow Lateral Inf (L)", brow_inf_lat_l, "brows")

    # Bizygomatic width (malar arch 234 / 454 blended with BiSeNet outer skin cheek contour, excluding ears)
    zygo_r_mp = mpxy(234)
    zygo_l_mp = mpxy(454)
    zygo_y = int(round(0.5 * (zygo_r_mp[1] + zygo_l_mp[1])))
    seg_zr, seg_zl, _ = _scan_skin_horizontal_span(
        seg, zygo_y, max(4, int(0.015 * h)), zygo_r_mp[0], zygo_l_mp[0]
    )
    zygo_r_xy = (
        (0.5 * zygo_r_mp[0] + 0.5 * seg_zr, zygo_r_mp[1])
        if seg_zr is not None and abs(seg_zr - zygo_r_mp[0]) < 0.05 * w
        else zygo_r_mp
    )
    zygo_l_xy = (
        (0.5 * zygo_l_mp[0] + 0.5 * seg_zl, zygo_l_mp[1])
        if seg_zl is not None and abs(seg_zl - zygo_l_mp[0]) < 0.05 * w
        else zygo_l_mp
    )
    add_pt("zygo_r", "Zygion / Cheekbone (R)", zygo_r_xy, "midface")
    add_pt("zygo_l", "Zygion / Cheekbone (L)", zygo_l_xy, "midface")

    # Bitemporal width (temple level between outer brow and supraorbital temple 54/21 & 284/251)
    temp_r_mp = mpmid(54, 162)
    temp_l_mp = mpmid(284, 389)
    temp_y = int(round(0.5 * (temp_r_mp[1] + temp_l_mp[1])))
    seg_tr, seg_tl, temp_occ = _scan_skin_horizontal_span(
        seg, temp_y, max(4, int(0.015 * h)), temp_r_mp[0], temp_l_mp[0]
    )
    if temp_occ:
        quality.occluded_regions.append("temples/bitemporal width (hair occlusion)")
    temp_r_xy = (
        (0.45 * temp_r_mp[0] + 0.55 * seg_tr, temp_r_mp[1])
        if (seg_tr is not None and not temp_occ and abs(seg_tr - temp_r_mp[0]) < 0.06 * w)
        else temp_r_mp
    )
    temp_l_xy = (
        (0.45 * temp_l_mp[0] + 0.55 * seg_tl, temp_l_mp[1])
        if (seg_tl is not None and not temp_occ and abs(seg_tl - temp_l_mp[0]) < 0.06 * w)
        else temp_l_mp
    )
    add_pt("temp_r", "Temple (R)", temp_r_xy, "upper_face", occluded=temp_occ)
    add_pt("temp_l", "Temple (L)", temp_l_xy, "upper_face", occluded=temp_occ)

    # Alar nasal width (MediaPipe outer alar 129/64 & 358/294 refined with BiSeNet CLS_NOSE lower third)
    alar_r_mp = mpxy(129)
    alar_l_mp = mpxy(358)
    nose_y0 = int(max(0, round(pronasale_xy[1] - 0.15 * mid_third_h)))
    nose_y1 = int(min(h, round(subnasale_xy[1] + 0.08 * mid_third_h)))
    nose_cols = np.where(seg[nose_y0:nose_y1, :] == CLS_NOSE)[1]
    if len(nose_cols) > 20:
        seg_ar = float(np.percentile(nose_cols, 1.5))
        seg_al = float(np.percentile(nose_cols, 98.5))
        alar_r_xy = (
            0.5 * alar_r_mp[0] + 0.5 * seg_ar if abs(seg_ar - alar_r_mp[0]) < 0.04 * w else alar_r_mp[0],
            alar_r_mp[1],
        )
        alar_l_xy = (
            0.5 * alar_l_mp[0] + 0.5 * seg_al if abs(seg_al - alar_l_mp[0]) < 0.04 * w else alar_l_mp[0],
            alar_l_mp[1],
        )
    else:
        alar_r_xy, alar_l_xy = alar_r_mp, alar_l_mp
    add_pt("alar_r", "Alar Wing (R)", alar_r_xy, "nose")
    add_pt("alar_l", "Alar Wing (L)", alar_l_xy, "nose")

    # Mouth commissures (61 & 291)
    add_pt("cheilion_r", "Cheilion / Mouth Corner (R)", mpxy(61), "lips")
    add_pt("cheilion_l", "Cheilion / Mouth Corner (L)", mpxy(291), "lips")

    # Bigonial width & chin pad corners
    # MediaPipe 58/172 (R) and 288/397 (L) bracket the frontal gonial angle
    gonion_r_mp = mpmid(58, 172)
    gonion_l_mp = mpmid(288, 397)
    gon_y = int(round(0.5 * (gonion_r_mp[1] + gonion_l_mp[1])))
    seg_gr, seg_gl, _ = _scan_skin_horizontal_span(
        seg, gon_y, max(4, int(0.015 * h)), gonion_r_mp[0], gonion_l_mp[0]
    )
    gonion_r_xy = (
        (0.5 * gonion_r_mp[0] + 0.5 * seg_gr, gonion_r_mp[1])
        if seg_gr is not None and abs(seg_gr - gonion_r_mp[0]) < 0.05 * w
        else gonion_r_mp
    )
    gonion_l_xy = (
        (0.5 * gonion_l_mp[0] + 0.5 * seg_gl, gonion_l_mp[1])
        if seg_gl is not None and abs(seg_gl - gonion_l_mp[0]) < 0.05 * w
        else gonion_l_mp
    )
    add_pt("gonion_r", "Gonion (R)", gonion_r_xy, "jaw")
    add_pt("gonion_l", "Gonion (L)", gonion_l_xy, "jaw")

    # Lateral mental tubercles / chin corners (176/148 R, 400/377 L)
    chin_r_xy = mpmid(148, 176)
    chin_l_xy = mpmid(377, 400)
    add_pt("chin_r", "Chin Pad Corner (R)", chin_r_xy, "jaw")
    add_pt("chin_l", "Chin Pad Corner (L)", chin_l_xy, "jaw")

    # Neck Width from BiSeNet CLS_NECK below gonion/menton
    neck_y0 = int(min(h - 2, round(0.5 * (gon_y + menton_xy[1]))))
    neck_y1 = int(min(h, round(menton_xy[1] + 0.45 * mid_third_h)))
    neck_occ = True
    neck_r_xy = (gonion_r_xy[0] + 10.0, min(float(h - 4), menton_xy[1] + 15.0))
    neck_l_xy = (gonion_l_xy[0] - 10.0, min(float(h - 4), menton_xy[1] + 15.0))
    if neck_y1 > neck_y0 + 4:
        neck_band = seg[neck_y0:neck_y1, :] == CLS_NECK
        row_counts = neck_band.sum(axis=1)
        valid_rows = np.where(row_counts > 0.25 * (gonion_l_xy[0] - gonion_r_xy[0]))[0]
        if len(valid_rows) >= 4:
            # Sample upper-mid neck rows (avoids trapezius flare at bottom)
            pick_rows = valid_rows[: max(4, len(valid_rows) // 2)]
            lefts, rights, ys = [], [], []
            for r_idx in pick_rows:
                xs = np.where(neck_band[r_idx])[0]
                if len(xs) > 10:
                    lefts.append(float(xs[0]))
                    rights.append(float(xs[-1]))
                    ys.append(float(neck_y0 + r_idx))
            if lefts:
                ny_med = float(np.median(ys))
                # Check if high collar cloth occludes neck sides
                cloth_band = seg[max(0, int(ny_med) - 4) : min(h, int(ny_med) + 5), :] == CLS_CLOTH
                if cloth_band[:, int(gonion_r_xy[0]) : int(gonion_l_xy[0])].mean() < 0.25:
                    neck_r_xy = (float(np.median(lefts)), ny_med)
                    neck_l_xy = (float(np.median(rights)), ny_med)
                    neck_occ = False

    if neck_occ:
        quality.occluded_regions.append("neck width (clothing/crop/shadow)")
    add_pt("neck_r", "Neck Border (R)", neck_r_xy, "neck", occluded=neck_occ)
    add_pt("neck_l", "Neck Border (L)", neck_l_xy, "neck", occluded=neck_occ)

    # Ears from BiSeNet CLS_L_EAR / CLS_R_EAR
    ear_mask = (seg == CLS_L_EAR) | (seg == CLS_R_EAR)
    r_ear_yx = np.argwhere(ear_mask[:, :mid_x_i])
    l_ear_yx = np.argwhere(ear_mask[:, mid_x_i:])
    ears_occ = len(r_ear_yx) < 40 and len(l_ear_yx) < 40
    if ears_occ:
        quality.occluded_regions.append("ears (obscured by hair or framing)")
        add_pt("ear_outer_r", "Ear Outer (R)", (zygo_r_xy[0] - 12.0, zygo_r_xy[1]), "ears", occluded=True)
        add_pt("ear_outer_l", "Ear Outer (L)", (zygo_l_xy[0] + 12.0, zygo_l_xy[1]), "ears", occluded=True)
    else:
        if len(r_ear_yx) >= 40:
            ey, ex = r_ear_yx[:, 0], r_ear_yx[:, 1]
            min_idx = int(np.argmin(ex))
            add_pt("ear_outer_r", "Ear Outer (R)", (float(ex[min_idx]), float(ey[min_idx])), "ears")
            add_pt("ear_top_r", "Ear Superior (R)", (float(np.median(ex)), float(np.min(ey))), "ears")
            add_pt("ear_bot_r", "Ear Inferior (R)", (float(np.median(ex)), float(np.max(ey))), "ears")
        else:
            add_pt("ear_outer_r", "Ear Outer (R)", (zygo_r_xy[0] - 12.0, zygo_r_xy[1]), "ears", occluded=True)

        if len(l_ear_yx) >= 40:
            ey, ex = l_ear_yx[:, 0], l_ear_yx[:, 1] + mid_x_i
            max_idx = int(np.argmax(ex))
            add_pt("ear_outer_l", "Ear Outer (L)", (float(ex[max_idx]), float(ey[max_idx])), "ears")
            add_pt("ear_top_l", "Ear Superior (L)", (float(np.median(ex)), float(np.min(ey))), "ears")
            add_pt("ear_bot_l", "Ear Inferior (L)", (float(np.median(ex)), float(np.max(ey))), "ears")
        else:
            add_pt("ear_outer_l", "Ear Outer (L)", (zygo_l_xy[0] + 12.0, zygo_l_xy[1]), "ears", occluded=True)

    # Close-up selfie focal-length distortion heuristic:
    # Wide-angle close cameras inflate alar-to-bizygomatic (>0.29) and IPD-to-zygo (>0.505) simultaneously
    bizygo_px = max(1.0, zygo_l_xy[0] - zygo_r_xy[0])
    alar_px = alar_l_xy[0] - alar_r_xy[0]
    ipd_px = math.hypot(l_iris_c[0] - r_iris_c[0], l_iris_c[1] - r_iris_c[1])
    if (alar_px / bizygo_px) > 0.295 and (ipd_px / bizygo_px) > 0.495:
        quality.focal_distortion_warning = (
            "Likely short focal distance (<1 m selfie perspective distortion) inflating central nasal/IPD ratios relative to bizygomatic width"
        )

    for w_msg in quality.pose_warnings + quality.expression_warnings:
        quality.photo_limitations.append(w_msg)
    if quality.focal_distortion_warning:
        quality.photo_limitations.append(quality.focal_distortion_warning)
    if quality.occluded_regions:
        quality.photo_limitations.append(
            "Occluded frontal landmarks: " + ", ".join(quality.occluded_regions)
        )

    lm_set = LandmarkSet(view="front", image_width=w, image_height=h, facing="front", points=pts)
    colorimetry = _extract_colorimetry_signals(bgr_image, seg, lm_set)
    return lm_set, quality, colorimetry, seg


def _extract_colorimetry_signals(
    bgr: np.ndarray, seg: np.ndarray, lm: LandmarkSet
) -> ColorimetrySignals:
    """Compute deterministic CIELAB skin, eye, lip, brow, hair, and contour shadow signals."""
    h, w = bgr.shape[:2]
    lab_cv = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Convert OpenCV 8-bit LAB [0..255] to standard CIE L* [0..100], a* [-128..127], b* [-128..127]
    L = lab_cv[:, :, 0] * (100.0 / 255.0)
    A = lab_cv[:, :, 1] - 128.0
    B = lab_cv[:, :, 2] - 128.0

    sig = ColorimetrySignals()
    skin_mask = seg == CLS_SKIN
    # Focus on cheek + forehead core skin (above stomion to avoid heavy beard shadow skewing base skin tone)
    stom = lm.pt("stomion_upper")
    upper_skin_mask = skin_mask.copy()
    if stom is not None:
        upper_skin_mask[int(min(h, stom.y)) :, :] = False
    active_skin = upper_skin_mask if upper_skin_mask.sum() > 200 else skin_mask

    if active_skin.sum() > 100:
        sL = L[active_skin]
        sA = A[active_skin]
        sB = B[active_skin]
        sig.skin_L = round(float(np.median(sL)), 2)
        sig.skin_a = round(float(np.median(sA)), 2)
        sig.skin_b = round(float(np.median(sB)), 2)
        sig.skin_ita_deg = round(
            float(math.degrees(math.atan2(sig.skin_L - 50.0, max(0.5, sig.skin_b)))), 2
        )
        sig.skin_L_std = round(float(np.std(sL)), 2)
        sig.skin_a_std = round(float(np.std(sA)), 2)

        # Erythema / blemish local redness spikes relative to smooth local background
        a_blur = cv2.GaussianBlur(A, (21, 21), 0)
        a_diff = (A - a_blur)[active_skin]
        sig.blemish_outlier_pct = round(float((a_diff > 4.2).mean() * 100.0), 2)

        # Micro-texture Laplacian roughness on L channel
        l_blur = cv2.GaussianBlur(L, (3, 3), 0)
        lap = np.abs(cv2.Laplacian(l_blur, cv2.CV_32F, ksize=3))
        sig.skin_laplacian_roughness = round(float(np.median(lap[active_skin])), 2)

        # Stubble / lower-third follicle shadow (lower third skin L* drop vs midface cheek skin L*)
        if stom is not None:
            lower_skin = skin_mask.copy()
            lower_skin[: int(max(0, stom.y)), :] = False
            if lower_skin.sum() > 100:
                sig.stubble_delta_L = round(
                    float(sig.skin_L - float(np.median(L[lower_skin]))), 2
                )

    # Nasolabial & cheek ogee & jaw border shadow gradients
    sobel_x = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(sobel_x, sobel_y)

    alar_r, alar_l = lm.pt("alar_r"), lm.pt("alar_l")
    cheil_r, cheil_l = lm.pt("cheilion_r"), lm.pt("cheilion_l")
    if alar_r and alar_l and cheil_r and cheil_l:
        y0 = int(max(0, min(alar_r.y, alar_l.y)))
        y1 = int(min(h, max(cheil_r.y, cheil_l.y)))
        rx0, rx1 = int(max(0, cheil_r.x - 10)), int(min(w, alar_r.x + 4))
        lx0, lx1 = int(max(0, alar_l.x - 4)), int(min(w, cheil_l.x + 10))
        patches = []
        if y1 > y0 + 2 and rx1 > rx0 + 2:
            patches.append(grad_mag[y0:y1, rx0:rx1])
        if y1 > y0 + 2 and lx1 > lx0 + 2:
            patches.append(grad_mag[y0:y1, lx0:lx1])
        if patches:
            vals = np.concatenate([p.ravel() for p in patches])
            sig.nasolabial_fold_gradient = round(float(np.percentile(vals, 85)), 2)

    # Cheek ogee sub-zygomatic gradient & lower jaw border gradient
    zygo_r, zygo_l = lm.pt("zygo_r"), lm.pt("zygo_l")
    gon_r, gon_l = lm.pt("gonion_r"), lm.pt("gonion_l")
    if zygo_r and gon_r and zygo_l and gon_l:
        cy0 = int(max(0, 0.5 * (zygo_r.y + zygo_l.y)))
        cy1 = int(min(h, 0.5 * (gon_r.y + gon_l.y)))
        cx0 = int(max(0, zygo_r.x + 0.1 * (zygo_l.x - zygo_r.x)))
        cx1 = int(min(w, zygo_r.x + 0.32 * (zygo_l.x - zygo_r.x)))
        if cy1 > cy0 + 4 and cx1 > cx0 + 4:
            sig.cheek_ogee_gradient = round(float(np.mean(grad_mag[cy0:cy1, cx0:cx1])), 2)

        ment = lm.pt("menton")
        if ment:
            jy0 = int(max(0, min(gon_r.y, gon_l.y)))
            jy1 = int(min(h, ment.y + 6))
            if jy1 > jy0 + 4:
                sig.lower_jaw_shadow_gradient = round(
                    float(
                        np.percentile(
                            grad_mag[jy0:jy1, int(max(0, gon_r.x)) : int(min(w, gon_l.x))], 85
                        )
                    ),
                    2,
                )

    # Periorbital darkening & tear trough gradient below lower eyelids
    ll_r, ll_l = lm.pt("lower_lid_r"), lm.pt("lower_lid_l")
    exo_r, endo_r = lm.pt("exo_r"), lm.pt("endo_r")
    if ll_r and exo_r and endo_r:
        ew = max(6.0, abs(endo_r.x - exo_r.x))
        py0 = int(min(h - 2, ll_r.y + 2))
        py1 = int(min(h, ll_r.y + 0.45 * ew))
        px0 = int(max(0, min(exo_r.x, endo_r.x)))
        px1 = int(min(w, max(exo_r.x, endo_r.x)))
        if py1 > py0 + 2 and px1 > px0 + 2:
            peri_L = float(np.median(L[py0:py1, px0:px1]))
            sig.periorbital_delta_L = round(max(0.0, sig.skin_L - peri_L), 2)
            sig.tear_trough_gradient = round(float(np.percentile(grad_mag[py0:py1, px0:px1], 80)), 2)

    # Iris lightness & chroma (annulus between 38% and 82% of iris radius to exclude black pupil & limbal ring)
    ic_r, im_r, il_r = lm.pt("iris_center_r"), lm.pt("iris_med_r"), lm.pt("iris_lat_r")
    ic_l, im_l, il_l = lm.pt("iris_center_l"), lm.pt("iris_med_l"), lm.pt("iris_lat_l")
    yy, xx = np.ogrid[:h, :w]
    iris_annulus = np.zeros((h, w), dtype=bool)
    for ic, im, il in ((ic_r, im_r, il_r), (ic_l, im_l, il_l)):
        if ic and im and il:
            rad = max(2.5, 0.5 * abs(im.x - il.x))
            dist2 = (xx - ic.x) ** 2 + (yy - ic.y) ** 2
            iris_annulus |= (dist2 >= (0.38 * rad) ** 2) & (dist2 <= (0.82 * rad) ** 2)
    # Restrict to open eye mask if available
    eye_mask = (seg == CLS_L_EYE) | (seg == CLS_R_EYE)
    iris_final = (iris_annulus & eye_mask) if (iris_annulus & eye_mask).sum() >= 12 else iris_annulus
    if iris_final.sum() >= 8:
        sig.iris_L = round(float(np.percentile(L[iris_final], 65)), 2)
        sig.iris_chroma = round(
            float(np.median(np.hypot(A[iris_final], B[iris_final]))), 2
        )

    # Sclera whiteness (eye pixels outside 1.05 * iris radius)
    if eye_mask.sum() > 20:
        iris_full = np.zeros((h, w), dtype=bool)
        for ic, im, il in ((ic_r, im_r, il_r), (ic_l, im_l, il_l)):
            if ic and im and il:
                rad = max(2.5, 0.52 * abs(im.x - il.x))
                iris_full |= ((xx - ic.x) ** 2 + (yy - ic.y) ** 2) <= rad**2
        sclera_mask = eye_mask & (~iris_full)
        if sclera_mask.sum() >= 10:
            # Exclude upper lash shadow by taking brighter 70% of sclera pixels
            sc_L = L[sclera_mask]
            bright_keep = sc_L >= np.percentile(sc_L, 30)
            sig.sclera_L = round(float(np.median(sc_L[bright_keep])), 2)
            sig.sclera_a = round(float(np.median(A[sclera_mask][bright_keep])), 2)
            sig.sclera_b = round(float(np.median(B[sclera_mask][bright_keep])), 2)

    # Lips colour & smoothness
    lip_mask = (seg == CLS_U_LIP) | (seg == CLS_L_LIP)
    if lip_mask.sum() > 40:
        sig.lip_delta_a = round(float(np.median(A[lip_mask])) - sig.skin_a, 2)
        sig.lip_smoothness_std = round(float(np.std(L[lip_mask])), 2)

    # Eyebrow, eyelash, hair contrast & unibrow glabellar density
    brow_mask = (seg == CLS_L_BROW) | (seg == CLS_R_BROW)
    if brow_mask.sum() > 30:
        brow_L = float(np.percentile(L[brow_mask], 35))
        sig.brow_contrast_delta_L = round(sig.skin_L - brow_L, 2)

    ul_r = lm.pt("upper_lid_r")
    if ul_r and exo_r and endo_r:
        lx0 = int(max(0, min(exo_r.x, endo_r.x)))
        lx1 = int(min(w, max(exo_r.x, endo_r.x)))
        ly0 = int(max(0, ul_r.y - 4))
        ly1 = int(min(h, ul_r.y + 4))
        if ly1 > ly0 and lx1 > lx0:
            lash_L = float(np.percentile(L[ly0:ly1, lx0:lx1], 15))
            sig.lash_contrast_delta_L = round(sig.skin_L - lash_L, 2)

    hair_mask = seg == CLS_HAIR
    if hair_mask.sum() > 100:
        sig.hair_L = round(float(np.percentile(L[hair_mask], 40)), 2)

    bm_r, bm_l = lm.pt("brow_med_r"), lm.pt("brow_med_l")
    if bm_r and bm_l and bm_l.x > bm_r.x + 6:
        gx0 = int(max(0, bm_r.x + 0.2 * (bm_l.x - bm_r.x)))
        gx1 = int(min(w, bm_r.x + 0.8 * (bm_l.x - bm_r.x)))
        gy0 = int(max(0, min(bm_r.y, bm_l.y) - 6))
        gy1 = int(min(h, max(bm_r.y, bm_l.y) + 6))
        if gy1 > gy0 and gx1 > gx0:
            glab_brows = float(brow_mask[gy0:gy1, gx0:gx1].mean())
            glab_dark = float((L[gy0:gy1, gx0:gx1] < sig.skin_L - 14.0).mean())
            sig.glabellar_brow_fraction = round(max(glab_brows, 0.5 * glab_dark), 3)

    # Anterior nostril show (very dark pixels inside lower nasal base between alar wings)
    prn, sn = lm.pt("pronasale_front"), lm.pt("subnasale")
    if alar_r and alar_l and prn and sn:
        nx0 = int(max(0, alar_r.x + 0.12 * (alar_l.x - alar_r.x)))
        nx1 = int(min(w, alar_r.x + 0.88 * (alar_l.x - alar_r.x)))
        ny0 = int(max(0, min(prn.y, sn.y) - 2))
        ny1 = int(min(h, max(prn.y, sn.y) + 4))
        if ny1 > ny0 + 1 and nx1 > nx0 + 4:
            patch_L = L[ny0:ny1, nx0:nx1]
            sig.nostril_dark_fraction = round(
                float((patch_L < min(26.0, sig.skin_L - 28.0)).mean()), 3
            )

    return sig
