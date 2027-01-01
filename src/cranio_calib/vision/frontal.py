"""Frontal view 3D-pose-compensated landmark extraction, silhouette refinement, and CIELAB/3D signals."""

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
    CLS_MOUTH,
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
        min_face_detection_confidence=0.30,
        min_face_presence_confidence=0.30,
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


def _scan_skin_horizontal_span_per_side(
    seg: np.ndarray,
    y_center: int,
    half_band: int,
    mid_x: float,
    x_right_ref: float,
    x_left_ref: float,
) -> tuple[float | None, float | None, bool, bool]:
    """
    Scan outer facial skin boundaries (strictly excluding ears, hair, neck, cloth)
    independently on subject-right (img-left < mid_x) and subject-left (img-right > mid_x).
    Returns (right_side_x, left_side_x, right_hair_occ, left_hair_occ).
    """
    h, w = seg.shape
    y0 = max(0, y_center - half_band)
    y1 = min(h, y_center + half_band + 1)
    if y1 <= y0:
        return None, None, True, True

    band = seg[y0:y1, :]
    face_fg = np.isin(
        band,
        [
            CLS_SKIN,
            CLS_NOSE,
            CLS_L_BROW,
            CLS_R_BROW,
            CLS_L_EYE,
            CLS_R_EYE,
            CLS_U_LIP,
            CLS_L_LIP,
            CLS_MOUTH,
        ],
    )
    col_frac = face_fg.mean(axis=0)
    mid_i = int(np.clip(round(mid_x), 4, w - 5))

    r_cols = np.where(col_frac[:mid_i] >= 0.30)[0]
    l_cols = np.where(col_frac[mid_i:] >= 0.30)[0] + mid_i
    rx = float(r_cols[0]) if len(r_cols) >= 4 else None
    lx = float(l_cols[-1]) if len(l_cols) >= 4 else None

    hair_band = (band == CLS_HAIR) | (band == CLS_HAT)
    ref_span = max(20.0, x_left_ref - x_right_ref)
    pad = max(4, int(0.035 * ref_span))

    r_occ = True
    if rx is not None:
        # Hair occludes right cheek/temple if hair sits right outside rx AND pushes rx well inside ref
        r_occ = bool(
            rx > x_right_ref + 0.55 * pad
            and hair_band[:, max(0, int(rx) - pad) : int(rx) + 2].mean() > 0.32
        )

    l_occ = True
    if lx is not None:
        l_occ = bool(
            lx < x_left_ref - 0.55 * pad
            and hair_band[:, max(0, int(lx) - 1) : min(w, int(lx) + pad + 1)].mean() > 0.32
        )

    return rx, lx, r_occ, l_occ


def _refine_inferior_limbus_y(
    L_img: np.ndarray,
    ic: tuple[float, float],
    rad: float,
    ll: tuple[float, float],
    exo: tuple[float, float],
    endo: tuple[float, float],
    geom_inf_y: float,
) -> float:
    """
    Photometrically detect visible inferior white sclera between the dark iris limbal ring
    and the lower eyelid margin (fixing MediaPipe's fixed-circle iris radius masking real sclera show).
    """
    h, w = L_img.shape
    if rad < 4.0 or ll[1] <= ic[1] + 2.0:
        return geom_inf_y

    # Sample local sclera brightness from lateral & medial white corners
    lat_sx = int(np.clip(round(0.55 * exo[0] + 0.45 * ic[0]), 2, w - 3))
    lat_sy = int(np.clip(round(0.5 * (exo[1] + ic[1])), 2, h - 3))
    med_sx = int(np.clip(round(0.45 * endo[0] + 0.55 * ic[0]), 2, w - 3))
    med_sy = int(np.clip(round(0.5 * (endo[1] + ic[1])), 2, h - 3))
    sc_patches = np.concatenate(
        [
            L_img[lat_sy - 1 : lat_sy + 2, lat_sx - 1 : lat_sx + 2].ravel(),
            L_img[med_sy - 1 : med_sy + 2, med_sx - 1 : med_sx + 2].ravel(),
        ]
    )
    sc_ref_L = float(np.percentile(sc_patches, 75)) if len(sc_patches) else 65.0

    x0 = int(np.clip(round(ic[0] - 0.22 * rad), 1, w - 2))
    x1 = int(np.clip(round(ic[0] + 0.22 * rad) + 1, x0 + 1, w - 1))
    y_start = int(np.clip(round(ic[1] + 0.32 * rad), 1, h - 3))
    y_end = int(np.clip(math.floor(ll[1]), y_start + 1, h - 2))
    if y_end - y_start < 3:
        return geom_inf_y

    prof = L_img[y_start : y_end + 1, x0:x1].mean(axis=1)
    # Dark limbal minimum must sit in upper-mid portion, followed by bright sclera jump before lower lid
    min_idx = int(np.argmin(prof[:-1])) if len(prof) > 2 else 0
    limbus_L = float(prof[min_idx])
    after = prof[min_idx + 1 :]
    if len(after) == 0:
        return geom_inf_y

    max_after = float(np.max(after))
    # Require clear dark-limbus -> white-sclera contrast step (>= 14 L* units and close to local sclera L*)
    if (max_after - limbus_L) >= 14.5 and max_after >= max(42.0, 0.80 * sc_ref_L):
        thresh = limbus_L + 0.48 * (max_after - limbus_L)
        for offset, val in enumerate(after, start=1):
            if float(val) >= thresh:
                prev_v = float(prof[min_idx + offset - 1])
                frac = (thresh - prev_v) / max(1e-3, float(val) - prev_v)
                limbus_y = float(y_start + min_idx + offset - 1) + float(np.clip(frac, 0.0, 1.0))
                return min(geom_inf_y, limbus_y)

    return geom_inf_y


def extract_frontal_analysis(
    bgr_image: np.ndarray,
    iris_diameter_mm: float = 11.85,
    seg_override: np.ndarray | None = None,
) -> tuple[LandmarkSet | None, PhotoQualityReport, ColorimetrySignals, np.ndarray]:
    """
    Run MediaPipe 478 (2D + 3D canonical pose matrix) + BiSeNet 19-class semantic parsing
    on the frontal reference image.
    """
    h, w = bgr_image.shape[:2]
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    detector = _cached_face_landmarker()
    res = detector.detect(mp_img)
    seg = seg_override.copy() if seg_override is not None else parse_face_semantics(bgr_image)

    quality = PhotoQualityReport(front_detected=bool(res.face_landmarks))
    if not res.face_landmarks:
        quality.photo_limitations.append("No frontal face detected by MediaPipe Face Landmarker")
        return None, quality, ColorimetrySignals(), seg

    lms = res.face_landmarks[0]

    # Coarse-to-fine CelebAMask-HQ Head+Neck ROI re-parse on zoomed-out / half-body frontal portraits
    mp_xs = [float(p.x * w) for p in lms]
    mp_ys = [float(p.y * h) for p in lms]
    mp_x0, mp_x1 = min(mp_xs), max(mp_xs)
    mp_y0, mp_y1 = min(mp_ys), max(mp_ys)
    mp_dx, mp_dy = max(20.0, mp_x1 - mp_x0), max(20.0, mp_y1 - mp_y0)
    if seg_override is None and (mp_dx * mp_dy) < 0.26 * float(h * w) and min(h, w) >= 240:
        roi_w = min(w, int(round(2.25 * max(mp_dx, mp_dy))))
        roi_h = min(h, int(round(2.35 * max(mp_dx, mp_dy))))
        cx_f = 0.5 * (mp_x0 + mp_x1)
        cy_f = 0.5 * (mp_y0 + mp_y1) + 0.04 * mp_dy
        rx0 = int(np.clip(round(cx_f - 0.5 * roi_w), 0, max(0, w - roi_w)))
        ry0 = int(np.clip(round(cy_f - 0.5 * roi_h), 0, max(0, h - roi_h)))
        rx1, ry1 = min(w, rx0 + roi_w), min(h, ry0 + roi_h)
        if (rx1 - rx0) >= 140 and (ry1 - ry0) >= 140:
            seg_roi = parse_face_semantics(bgr_image[ry0:ry1, rx0:rx1])
            if (seg_roi == CLS_SKIN).sum() >= 400:
                seg[ry0:ry1, rx0:rx1] = seg_roi

    def mpxy(idx: int) -> tuple[float, float]:
        return (float(lms[idx].x * w), float(lms[idx].y * h))

    def mpmid(i1: int, i2: int) -> tuple[float, float]:
        x1, y1 = mpxy(i1)
        x2, y2 = mpxy(i2)
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    # Head pose & 3D canonical pose-de-rotated coordinates (0° yaw, 0° pitch, 0° roll)
    pts3_raw = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], dtype=np.float64)
    if res.facial_transformation_matrixes:
        mat4 = np.array(res.facial_transformation_matrixes[0], dtype=np.float64)
        yaw, pitch, roll = _euler_from_matrix(mat4)
        quality.yaw_deg = yaw
        quality.pitch_deg = pitch
        quality.roll_deg = roll
        rot3 = mat4[:3, :3]
        pts3_canon = (pts3_raw - pts3_raw[168]) @ rot3.T
        if abs(yaw) > 6.0:
            quality.pose_warnings.append(f"Frontal head yaw is {yaw:+.1f}° (auto-compensated in 3D)")
        if abs(pitch) > 8.0:
            quality.pose_warnings.append(
                f"Frontal head pitch is {pitch:+.1f}° (auto-compensated via 3D pose matrix)"
            )
        if abs(roll) > 5.0:
            quality.pose_warnings.append(
                f"Head roll is {roll:+.1f}° (auto-corrected via inter-canthal axes)"
            )
    else:
        pts3_canon = pts3_raw - pts3_raw[168]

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

    # Core midline points:
    # - glabella (MP 9) aligns with superior/central brow line for Facial Thirds (Diagram d_07)
    # - mid_brow (inferior-central supraorbital brow line) aligns with FWHR Top (Diagram d_09 & male FWHR standard)
    glabella_xy = mpxy(9)
    brow_fwhr_r = (
        0.35 * mpxy(52)[0] + 0.65 * mpxy(65)[0],
        0.35 * mpxy(52)[1] + 0.65 * mpxy(65)[1],
    )
    brow_fwhr_l = (
        0.35 * mpxy(282)[0] + 0.65 * mpxy(295)[0],
        0.35 * mpxy(282)[1] + 0.65 * mpxy(295)[1],
    )
    mid_brow_xy = (
        0.5 * (brow_fwhr_r[0] + brow_fwhr_l[0]),
        0.5 * (brow_fwhr_r[1] + brow_fwhr_l[1]),
    )
    nasion_xy = mpxy(168)
    pronasale_xy = mpxy(4)
    subnasale_xy = mpxy(2)

    # Upper lip vermilion top: per Thread 3 diagrams (d_09, d_11, d_14, d_17, d_18, d_21),
    # horizontal upper-lip boundary sits tangent to the Cupid's bow peaks (37/267), NOT down in central dip (0)!
    cupid_valley_xy = mpxy(0)
    cupid_r_xy = mpxy(37)
    cupid_l_xy = mpxy(267)
    cupid_peak_y = 0.5 * (cupid_r_xy[1] + cupid_l_xy[1])
    # Refine upper vermilion border with BiSeNet CLS_U_LIP if clean
    mid_x_i = int(np.clip(round(subnasale_xy[0]), 6, w - 7))
    ulip_mid_rows = np.where(seg[:, max(0, mid_x_i - 8) : min(w, mid_x_i + 9)] == CLS_U_LIP)[0]
    if len(ulip_mid_rows) > 12:
        seg_ulip_top = float(np.percentile(ulip_mid_rows, 5))
        if abs(seg_ulip_top - cupid_peak_y) < 0.025 * h:
            cupid_peak_y = 0.65 * cupid_peak_y + 0.35 * seg_ulip_top
    lab_sup_xy = (cupid_valley_xy[0], min(cupid_valley_xy[1], cupid_peak_y))

    stom_up_xy = mpxy(13)
    stom_lo_xy = mpxy(14)
    lab_inf_mp = mpxy(17)
    llip_mid_rows = np.where(seg[:, max(0, mid_x_i - 8) : min(w, mid_x_i + 9)] == CLS_L_LIP)[0]
    if len(llip_mid_rows) > 12:
        seg_llip_bot = float(np.percentile(llip_mid_rows, 95))
        if abs(seg_llip_bot - lab_inf_mp[1]) < 0.025 * h:
            lab_inf_xy = (lab_inf_mp[0], 0.6 * lab_inf_mp[1] + 0.4 * seg_llip_bot)
        else:
            lab_inf_xy = lab_inf_mp
    else:
        lab_inf_xy = lab_inf_mp

    menton_mp = mpxy(152)
    ment_x_i = int(np.clip(round(menton_mp[0]), 4, w - 5))
    menton_xy = menton_mp
    skin_mid_rows = np.where(seg[:, ment_x_i - 3 : ment_x_i + 4] == CLS_SKIN)[0]
    if len(skin_mid_rows) > 0:
        seg_bottom_y = float(np.percentile(skin_mid_rows, 99.5))
        if abs(seg_bottom_y - menton_mp[1]) <= 0.065 * h:
            menton_xy = (menton_mp[0], 0.50 * menton_mp[1] + 0.50 * seg_bottom_y)

    # Multi-Ray Forehead Hairline Scanner (15 parallel upward rays across inter-canthal forehead band):
    # Prevents a single loose curl/strand from falsely marking the entire upper third occluded!
    vx = glabella_xy[0] - subnasale_xy[0]
    vy = glabella_xy[1] - subnasale_xy[1]
    vnorm = max(1e-6, math.hypot(vx, vy))
    ux, uy = vx / vnorm, vy / vnorm
    px_perp, py_perp = -uy, ux
    mid_third_h = math.hypot(subnasale_xy[0] - glabella_xy[0], subnasale_xy[1] - glabella_xy[1])

    endo_r_mp, endo_l_mp = mpxy(133), mpxy(362)
    forehead_half_span = max(8.0, 0.55 * math.hypot(endo_l_mp[0] - endo_r_mp[0], endo_l_mp[1] - endo_r_mp[1]))
    ray_reaches: list[float] = []
    ray_saw_hair = 0
    ray_hat_hits = 0
    ray_border_early = 0
    max_scan = int(mid_third_h * 1.75)

    for offset_frac in np.linspace(-1.0, 1.0, 15):
        ox = glabella_xy[0] + px_perp * (offset_frac * forehead_half_span)
        oy = glabella_xy[1] + py_perp * (offset_frac * forehead_half_span)
        last_reach: float | None = None
        for step in range(4, max(10, max_scan), 2):
            sx = int(round(ox + ux * step))
            sy = int(round(oy + uy * step))
            if sx < 2 or sx >= w - 2 or sy < 1 or sy >= h - 1:
                if step < mid_third_h * 0.82:
                    ray_border_early += 1
                break
            patch = seg[max(0, sy - 1) : min(h, sy + 2), max(0, sx - 1) : min(w, sx + 2)]
            skin_frac = float((patch == CLS_SKIN).mean())
            hair_frac = float((patch == CLS_HAIR).mean())
            hat_frac = float((patch == CLS_HAT).mean())
            if hat_frac > 0.35:
                ray_hat_hits += 1
                break
            if skin_frac >= 0.45:
                last_reach = float(step)
            elif hair_frac >= 0.35:
                ray_saw_hair += 1
                if last_reach is not None:
                    break
        if last_reach is not None:
            ray_reaches.append(last_reach)

    trichion_occluded = False
    trichion_xy = (glabella_xy[0] + ux * mid_third_h, glabella_xy[1] + uy * mid_third_h)
    if ray_hat_hits >= 4:
        trichion_occluded = True
        quality.occluded_regions.append("hairline (hat/headwear)")
    elif ray_border_early >= 8:
        trichion_occluded = True
        quality.occluded_regions.append("hairline/trichion (cropped out of top frame)")
    elif len(ray_reaches) >= 3:
        # 80th percentile ignores localized stray curls while detecting full fringe/bangs (<0.56 * mid_third_h)
        p80_reach = float(np.percentile(ray_reaches, 80))
        trichion_xy = (glabella_xy[0] + ux * p80_reach, glabella_xy[1] + uy * p80_reach)
        if ray_saw_hair >= 5 and p80_reach < 0.56 * mid_third_h:
            trichion_occluded = True
            quality.occluded_regions.append("hairline/trichion (covered by full fringe/bangs)")
    else:
        trichion_xy = mpxy(10)
        trichion_occluded = True
        quality.occluded_regions.append("hairline/trichion")

    add_pt("trichion", "Trichion (Hairline)", trichion_xy, "midline", occluded=trichion_occluded)
    add_pt("glabella", "Glabella", glabella_xy, "midline")
    add_pt("mid_brow", "Mid-Brow (FWHR Top)", mid_brow_xy, "midline")
    add_pt("nasion", "Nasion", nasion_xy, "midline")
    add_pt("pronasale_front", "Pronasale (Tip)", pronasale_xy, "nose")
    add_pt("subnasale", "Subnasale", subnasale_xy, "nose")
    add_pt("labiale_superius", "Labiale Superius (Vermilion Top)", lab_sup_xy, "lips")
    add_pt("cupid_valley", "Cupid's Bow Central Dip", cupid_valley_xy, "lips")
    add_pt("cupid_peak_r", "Cupid Peak (R)", cupid_r_xy, "lips")
    add_pt("cupid_peak_l", "Cupid Peak (L)", cupid_l_xy, "lips")
    add_pt("stomion_upper", "Stomion (Upper)", stom_up_xy, "lips")
    add_pt("stomion_lower", "Stomion (Lower)", stom_lo_xy, "lips")
    add_pt("labiale_inferius", "Labiale Inferius", lab_inf_xy, "lips")
    add_pt("menton", "Menton", menton_xy, "jaw")

    # CIELAB L* image for photometric limbus & brow refinement
    lab_full = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_full = lab_full[:, :, 0] * (100.0 / 255.0)

    # Iris landmarks + Photometric Inferior Limbus Refinement (fixes real sclera show detection!)
    r_iris_pts = [mpxy(i) for i in (469, 470, 471, 472)]
    l_iris_pts = [mpxy(i) for i in (474, 475, 476, 477)]
    r_iris_c = mpxy(468)
    l_iris_c = mpxy(473)
    r_xs, r_ys = [p[0] for p in r_iris_pts], [p[1] for p in r_iris_pts]
    l_xs, l_ys = [p[0] for p in l_iris_pts], [p[1] for p in l_iris_pts]

    exo_r_xy, endo_r_xy = mpxy(33), mpxy(133)
    exo_l_xy, endo_l_xy = mpxy(263), mpxy(362)
    ul_r_xy, ll_r_xy = mpxy(159), mpxy(145)
    ul_l_xy, ll_l_xy = mpxy(386), mpxy(374)

    r_rad = 0.5 * (max(r_xs) - min(r_xs))
    l_rad = 0.5 * (max(l_xs) - min(l_xs))
    r_inf_y = _refine_inferior_limbus_y(
        L_full, r_iris_c, r_rad, ll_r_xy, exo_r_xy, endo_r_xy, max(r_ys)
    )
    l_inf_y = _refine_inferior_limbus_y(
        L_full, l_iris_c, l_rad, ll_l_xy, exo_l_xy, endo_l_xy, max(l_ys)
    )

    add_pt("iris_center_r", "Iris Center (R)", r_iris_c, "eyes")
    add_pt("iris_lat_r", "Iris Lateral (R)", (min(r_xs), r_iris_c[1]), "eyes")
    add_pt("iris_med_r", "Iris Medial (R)", (max(r_xs), r_iris_c[1]), "eyes")
    add_pt("iris_sup_r", "Iris Superior (R)", (r_iris_c[0], min(r_ys)), "eyes")
    add_pt("iris_inf_r", "Iris Inferior Limbus (R)", (r_iris_c[0], r_inf_y), "eyes")

    add_pt("iris_center_l", "Iris Center (L)", l_iris_c, "eyes")
    add_pt("iris_med_l", "Iris Medial (L)", (min(l_xs), l_iris_c[1]), "eyes")
    add_pt("iris_lat_l", "Iris Lateral (L)", (max(l_xs), l_iris_c[1]), "eyes")
    add_pt("iris_sup_l", "Iris Superior (L)", (l_iris_c[0], min(l_ys)), "eyes")
    add_pt("iris_inf_l", "Iris Inferior Limbus (L)", (l_iris_c[0], l_inf_y), "eyes")

    hvid_px = 0.5 * ((max(r_xs) - min(r_xs)) + (max(l_xs) - min(l_xs)))
    quality.iris_diameter_px = round(hvid_px, 2)
    quality.mm_per_px = round(iris_diameter_mm / max(1.0, hvid_px), 5)

    # Canthi & Eyelids
    add_pt("exo_r", "Lateral Canthus (R)", exo_r_xy, "eyes")
    add_pt("endo_r", "Medial Canthus (R)", endo_r_xy, "eyes")
    add_pt("upper_lid_r", "Upper Eyelid (R)", ul_r_xy, "eyes")
    add_pt("lower_lid_r", "Lower Eyelid (R)", ll_r_xy, "eyes")
    add_pt("upper_lid_med_r", "Medial Upper Lid (R)", mpxy(157), "eyes")
    add_pt("lower_lid_med_r", "Medial Lower Lid (R)", mpxy(154), "eyes")
    add_pt("upper_lid_lat_r", "Lateral Upper Lid (R)", mpxy(161), "eyes")

    add_pt("exo_l", "Lateral Canthus (L)", exo_l_xy, "eyes")
    add_pt("endo_l", "Medial Canthus (L)", endo_l_xy, "eyes")
    add_pt("upper_lid_l", "Upper Eyelid (L)", ul_l_xy, "eyes")
    add_pt("lower_lid_l", "Lower Eyelid (L)", ll_l_xy, "eyes")
    add_pt("upper_lid_med_l", "Medial Upper Lid (L)", mpxy(384), "eyes")
    add_pt("lower_lid_med_l", "Medial Lower Lid (L)", mpxy(381), "eyes")
    add_pt("upper_lid_lat_l", "Lateral Upper Lid (L)", mpxy(388), "eyes")

    # Eyebrows:
    # - brow_inf_r/l: inferior medial-central brow margin (Diagram d_18 Eyebrow Setness!)
    # - brow_med_r/l -> brow_peak_r/l: medial origin to outer-third arch apex (Diagram d_22 Eyebrow Tilt!)
    brow_mask = (seg == CLS_L_BROW) | (seg == CLS_R_BROW)
    brow_med_r = (0.35 * mpxy(107)[0] + 0.65 * mpxy(55)[0], 0.55 * mpxy(107)[1] + 0.45 * mpxy(55)[1])
    brow_peak_r = (0.55 * mpxy(70)[0] + 0.45 * mpxy(63)[0], 0.45 * mpxy(105)[1] + 0.55 * mpxy(63)[1])
    brow_lat_r = mpmid(46, 70)
    brow_inf_r = mpmid(55, 65)
    brow_inf_lat_r = mpmid(52, 53)

    brow_med_l = (0.35 * mpxy(336)[0] + 0.65 * mpxy(285)[0], 0.55 * mpxy(336)[1] + 0.45 * mpxy(285)[1])
    brow_peak_l = (0.55 * mpxy(300)[0] + 0.45 * mpxy(293)[0], 0.45 * mpxy(334)[1] + 0.55 * mpxy(293)[1])
    brow_lat_l = mpmid(276, 300)
    brow_inf_l = mpmid(285, 295)
    brow_inf_lat_l = mpmid(282, 283)

    # Refine inferior medial-central brow margin & outer brow tail from BiSeNet brow mask
    eye_mid_x = int(np.clip(round(0.5 * (endo_r_xy[0] + endo_l_xy[0])), 6, w - 7))
    r_med_x0 = int(max(0, round(r_iris_c[0])))
    r_med_x1 = int(min(eye_mid_x, round(endo_r_xy[0] + 4)))
    if r_med_x1 > r_med_x0 + 3:
        by_r = np.where(brow_mask[: int(ul_r_xy[1] + 2), r_med_x0:r_med_x1])[0]
        if len(by_r) >= 10:
            seg_bi_ry = float(np.percentile(by_r, 94))
            if abs(seg_bi_ry - brow_inf_r[1]) < 0.03 * h:
                brow_inf_r = (brow_inf_r[0], max(brow_inf_r[1], seg_bi_ry))

    l_med_x0 = int(max(eye_mid_x, round(endo_l_xy[0] - 4)))
    l_med_x1 = int(min(w, round(l_iris_c[0])))
    if l_med_x1 > l_med_x0 + 3:
        by_l = np.where(brow_mask[: int(ul_l_xy[1] + 2), l_med_x0:l_med_x1])[0]
        if len(by_l) >= 10:
            seg_bi_ly = float(np.percentile(by_l, 94))
            if abs(seg_bi_ly - brow_inf_l[1]) < 0.03 * h:
                brow_inf_l = (brow_inf_l[0], max(brow_inf_l[1], seg_bi_ly))

    r_brow_cols = np.where(brow_mask[:, :eye_mid_x])[1]
    l_brow_cols = np.where(brow_mask[:, eye_mid_x:])[1]
    if len(r_brow_cols) > 25:
        seg_lat_rx = float(np.percentile(r_brow_cols, 2.0))
        if abs(seg_lat_rx - brow_lat_r[0]) < 0.06 * w:
            brow_lat_r = (min(brow_lat_r[0], seg_lat_rx), brow_lat_r[1])
    if len(l_brow_cols) > 25:
        seg_lat_lx = float(eye_mid_x + np.percentile(l_brow_cols, 98.0))
        if abs(seg_lat_lx - brow_lat_l[0]) < 0.06 * w:
            brow_lat_l = (max(brow_lat_l[0], seg_lat_lx), brow_lat_l[1])

    add_pt("brow_med_r", "Brow Medial (R)", brow_med_r, "brows")
    add_pt("brow_peak_r", "Brow Arch Peak (R)", brow_peak_r, "brows")
    add_pt("brow_lat_r", "Brow Lateral Tail (R)", brow_lat_r, "brows")
    add_pt("brow_inf_r", "Brow Inferior Medial (R)", brow_inf_r, "brows")
    add_pt("brow_inf_lat_r", "Brow Lateral Inf (R)", brow_inf_lat_r, "brows")

    add_pt("brow_med_l", "Brow Medial (L)", brow_med_l, "brows")
    add_pt("brow_peak_l", "Brow Arch Peak (L)", brow_peak_l, "brows")
    add_pt("brow_lat_l", "Brow Lateral Tail (L)", brow_lat_l, "brows")
    add_pt("brow_inf_l", "Brow Inferior Medial (L)", brow_inf_l, "brows")
    add_pt("brow_inf_lat_l", "Brow Lateral Inf (L)", brow_inf_lat_l, "brows")

    # Bizygomatic Width & True Malar Apex Height (Diagram d_06, d_09, d_11, d_12):
    # Anatomically, zygomatic arches sit in the upper half of the midface (between lower eyelid
    # and mid-nasal bridge, NEVER down at nostril/buccal level!).
    mp_zr_env = min(mpxy(234)[0], mpxy(127)[0], mpxy(93)[0])
    mp_zl_env = max(mpxy(454)[0], mpxy(356)[0], mpxy(323)[0])
    pupil_y_avg = 0.5 * (r_iris_c[1] + l_iris_c[1])
    mid_p2l = max(16.0, lab_sup_xy[1] - pupil_y_avg)
    zygo_scan_y0 = int(max(2, round(pupil_y_avg + 0.08 * mid_p2l)))
    zygo_scan_y1 = int(min(h - 3, round(pupil_y_avg + 0.52 * mid_p2l)))

    row_widths: list[tuple[float, int, float, float]] = []
    for yy in range(zygo_scan_y0, max(zygo_scan_y0 + 3, zygo_scan_y1), 2):
        rx, lx, rocc, locc = _scan_skin_horizontal_span_per_side(
            seg, yy, 2, float(eye_mid_x), mp_zr_env, mp_zl_env
        )
        # Never shrink inside MediaPipe's bony zygomatic arch when sideburn hair shadows 2–4 px of temple/cheek!
        eff_r = (
            min(rx, mp_zr_env)
            if (rx is not None and not rocc and abs(rx - mp_zr_env) < 0.12 * w)
            else (
                rx
                if (rx is not None and not rocc and abs(rx - mp_zr_env) < 0.04 * w)
                else mp_zr_env
            )
        )
        eff_l = (
            max(lx, mp_zl_env)
            if (lx is not None and not locc and abs(lx - mp_zl_env) < 0.12 * w)
            else (
                lx
                if (lx is not None and not locc and abs(lx - mp_zl_env) < 0.04 * w)
                else mp_zl_env
            )
        )
        row_widths.append((eff_l - eff_r, yy, eff_r, eff_l))

    if row_widths:
        max_zygo_w = max(rw[0] for rw in row_widths)
        # Also inspect lower-cheek width (0.52..0.82 of pupil_to_lip): if lower cheek is even wider than upper malar
        # (chubby/low-set cheeks), shift effective malar setness apex downward proportionally!
        low_cheek_y = int(min(h - 4, round(pupil_y_avg + 0.68 * mid_p2l)))
        lc_r, lc_l, lcrocc, lclocc = _scan_skin_horizontal_span_per_side(
            seg, low_cheek_y, 2, float(eye_mid_x), mp_zr_env, mp_zl_env
        )
        low_cheek_w = (
            (lc_l - lc_r)
            if (lc_r is not None and lc_l is not None and not (lcrocc or lclocc))
            else 0.0
        )
        near_peak_rows = [rw for rw in row_widths if rw[0] >= 0.990 * max_zygo_w]
        apex_y = float(np.median([rw[1] for rw in near_peak_rows]))
        if low_cheek_w > 0.985 * max_zygo_w:
            # Low-set / buccal-heavy midface pulls prominence apex lower
            apex_y = 0.55 * apex_y + 0.45 * float(low_cheek_y)
        best_rw = min(near_peak_rows, key=lambda rw: abs(rw[1] - apex_y))
        zygo_r_xy = (best_rw[2], apex_y)
        zygo_l_xy = (best_rw[3], apex_y)
    else:
        zygo_r_xy = mpxy(234)
        zygo_l_xy = mpxy(454)

    add_pt("zygo_r", "Zygion / Cheekbone (R)", zygo_r_xy, "midface")
    add_pt("zygo_l", "Zygion / Cheekbone (L)", zygo_l_xy, "midface")

    # Bitemporal width (supraorbital temple level)
    temp_r_mp = mpmid(54, 162)
    temp_l_mp = mpmid(284, 389)
    temp_y = int(round(0.5 * (temp_r_mp[1] + temp_l_mp[1])))
    seg_tr, seg_tl, trocc, tlocc = _scan_skin_horizontal_span_per_side(
        seg, temp_y, max(3, int(0.014 * h)), float(eye_mid_x), temp_r_mp[0], temp_l_mp[0]
    )
    temp_occ = trocc and tlocc
    if temp_occ:
        quality.occluded_regions.append("temples/bitemporal width (hair occlusion)")
    # If one temple is clean and the other has slight hair, mirror clean temple half-width across midline!
    if (not trocc) and seg_tr is not None and abs(seg_tr - temp_r_mp[0]) < 0.11 * w:
        tr_x = seg_tr
    else:
        tr_x = temp_r_mp[0]
    if (not tlocc) and seg_tl is not None and abs(seg_tl - temp_l_mp[0]) < 0.11 * w:
        tl_x = seg_tl
    else:
        tl_x = temp_l_mp[0]
    if (not trocc) and tlocc and seg_tr is not None:
        tl_x = float(eye_mid_x) + (float(eye_mid_x) - tr_x)
    elif (not tlocc) and trocc and seg_tl is not None:
        tr_x = float(eye_mid_x) - (tl_x - float(eye_mid_x))

    add_pt("temp_r", "Temple (R)", (tr_x, temp_r_mp[1]), "upper_face", occluded=temp_occ)
    add_pt("temp_l", "Temple (L)", (tl_x, temp_l_mp[1]), "upper_face", occluded=temp_occ)

    # Alar Nasal Wings (MP 98/327 + BiSeNet CLS_NOSE, NOT MP 129/358 which sits out in cheek sulcus!)
    alar_r_mp = mpxy(98)
    alar_l_mp = mpxy(327)
    sill_r_mp = mpxy(240)
    sill_l_mp = mpxy(460)
    nose_y0 = int(max(0, round(pronasale_xy[1] - 0.10 * mid_third_h)))
    nose_y1 = int(min(h, round(subnasale_xy[1] + 0.04 * mid_third_h)))
    nose_cols = np.where(seg[nose_y0:nose_y1, :] == CLS_NOSE)[1]
    if len(nose_cols) > 25:
        seg_ar = float(np.percentile(nose_cols, 2.5))
        seg_al = float(np.percentile(nose_cols, 97.5))
        ar_x = (
            0.55 * alar_r_mp[0] + 0.45 * seg_ar
            if abs(seg_ar - alar_r_mp[0]) < 0.03 * w
            else alar_r_mp[0]
        )
        al_x = (
            0.55 * alar_l_mp[0] + 0.45 * seg_al
            if abs(seg_al - alar_l_mp[0]) < 0.03 * w
            else alar_l_mp[0]
        )
        alar_r_xy = (ar_x, alar_r_mp[1])
        alar_l_xy = (al_x, alar_l_mp[1])
    else:
        alar_r_xy, alar_l_xy = alar_r_mp, alar_l_mp

    add_pt("alar_r", "Alar Wing (R)", alar_r_xy, "nose")
    add_pt("alar_l", "Alar Wing (L)", alar_l_xy, "nose")
    add_pt("alar_sill_r", "Nasal Base Sill (R)", sill_r_mp, "nose")
    add_pt("alar_sill_l", "Nasal Base Sill (L)", sill_l_mp, "nose")

    # Mouth commissures (61 & 291)
    cheil_r_xy, cheil_l_xy = mpxy(61), mpxy(291)
    add_pt("cheilion_r", "Cheilion / Mouth Corner (R)", cheil_r_xy, "lips")
    add_pt("cheilion_l", "Cheilion / Mouth Corner (L)", cheil_l_xy, "lips")

    # Bigonial Width & Frontal Gonial Corners (Diagram d_10, d_13, d_15):
    # Trace true outer lower-face skin contour between stomion level and mid-chin level
    # to capture genuine bigonial flare vs tapered narrow jaws (without MediaPipe 50% template collapse!)
    low_third_h = max(16.0, menton_xy[1] - subnasale_xy[1])
    gon_r_mp = (0.62 * mpxy(58)[0] + 0.38 * mpxy(172)[0], 0.55 * mpxy(58)[1] + 0.45 * mpxy(172)[1])
    gon_l_mp = (0.62 * mpxy(288)[0] + 0.38 * mpxy(397)[0], 0.55 * mpxy(288)[1] + 0.45 * mpxy(397)[1])
    chin_r_mp = mpmid(148, 176)
    chin_l_mp = mpmid(377, 400)

    stom_y = 0.5 * (stom_up_xy[1] + stom_lo_xy[1])
    gon_band_y0 = int(max(zygo_r_xy[1] + 8, round(stom_y - 0.12 * low_third_h)))
    gon_band_y1 = int(min(h - 4, round(lab_inf_xy[1] + 0.36 * low_third_h)))

    # Locate outer gonial corner maximizing perpendicular distance from Zygion -> ChinCorner chord
    def _find_gonial_corner(is_right: bool) -> tuple[float, float]:
        z_pt = np.array(zygo_r_xy if is_right else zygo_l_xy)
        c_pt = np.array(chin_r_mp if is_right else chin_l_mp)
        mp_fb = gon_r_mp if is_right else gon_l_mp
        chord = c_pt - z_pt
        clen = max(1e-6, float(np.linalg.norm(chord)))
        # Outward lateral normal (-x for right side / img-left; +x for left side / img-right)
        out_n = (
            np.array([-chord[1], chord[0]]) / clen
            if not is_right
            else np.array([chord[1], -chord[0]]) / clen
        )
        if (is_right and out_n[0] > 0) or ((not is_right) and out_n[0] < 0):
            out_n = -out_n

        best_pt = mp_fb
        best_d = -1e9
        found_clean = False
        for yy in range(gon_band_y0, max(gon_band_y0 + 2, gon_band_y1), 2):
            rx, lx, rocc, locc = _scan_skin_horizontal_span_per_side(
                seg, yy, 2, float(ment_x_i), gon_r_mp[0], gon_l_mp[0]
            )
            sx = rx if is_right else lx
            occ = rocc if is_right else locc
            # Hair BEHIND the outer jaw (where sx extends at least as wide as mp_fb) is background hair, NOT jaw occlusion!
            reaches_mp = (sx is not None) and (
                (sx <= mp_fb[0] + 3.0) if is_right else (sx >= mp_fb[0] - 3.0)
            )
            if sx is not None and ((not occ) or reaches_mp) and abs(sx - mp_fb[0]) < 0.12 * w:
                cand = np.array([sx, float(yy)])
                d_out = float(np.dot(cand - z_pt, out_n))
                if d_out > best_d:
                    best_d = d_out
                    best_pt = (float(sx), float(yy))
                    found_clean = True
        return best_pt if found_clean else mp_fb

    gonion_r_xy = _find_gonial_corner(is_right=True)
    gonion_l_xy = _find_gonial_corner(is_right=False)
    # Harmonize gonial sampling height if one side had hair shadow shifting its row vertically by >0.18*low_third_h
    if abs(gonion_r_xy[1] - gonion_l_xy[1]) > 0.16 * low_third_h:
        g_y_sync = int(round(min(gonion_r_xy[1], gonion_l_xy[1])))
        sr, sl, _, _ = _scan_skin_horizontal_span_per_side(
            seg, g_y_sync, 2, float(ment_x_i), gon_r_mp[0], gon_l_mp[0]
        )
        if sr is not None and abs(sr - gon_r_mp[0]) < 0.12 * w:
            gonion_r_xy = (sr, float(g_y_sync))
        if sl is not None and abs(sl - gon_l_mp[0]) < 0.12 * w:
            gonion_l_xy = (sl, float(g_y_sync))
    add_pt("gonion_r", "Gonion (R)", gonion_r_xy, "jaw")
    add_pt("gonion_l", "Gonion (L)", gonion_l_xy, "jaw")

    # Refine parasymphyseal chin corners (chin_r / chin_l) with clean BiSeNet chin edge
    chin_y = int(round(0.5 * (chin_r_mp[1] + chin_l_mp[1])))
    cr_seg, cl_seg, crocc, clocc = _scan_skin_horizontal_span_per_side(
        seg, chin_y, 2, float(ment_x_i), chin_r_mp[0], chin_l_mp[0]
    )
    chin_r_xy = (
        (cr_seg, float(chin_y))
        if (cr_seg is not None and not crocc and abs(cr_seg - chin_r_mp[0]) < 0.06 * w)
        else chin_r_mp
    )
    chin_l_xy = (
        (cl_seg, float(chin_y))
        if (cl_seg is not None and not clocc and abs(cl_seg - chin_l_mp[0]) < 0.06 * w)
        else chin_l_mp
    )
    add_pt("chin_r", "Chin Pad Corner (R)", chin_r_xy, "jaw")
    add_pt("chin_l", "Chin Pad Corner (L)", chin_l_xy, "jaw")

    # Upper-Cervical Neck Width (Diagram d_15: bare neck right below gonion/menton, above collar CLS_CLOTH!)
    gon_y_avg = 0.5 * (gonion_r_xy[1] + gonion_l_xy[1])
    neck_y0 = int(min(h - 3, round(0.30 * gon_y_avg + 0.70 * menton_xy[1])))
    neck_y1 = int(min(h, round(menton_xy[1] + 0.42 * mid_third_h)))
    neck_occ = True
    neck_r_xy = (gonion_r_xy[0] + 10.0, min(float(h - 4), menton_xy[1] + 14.0))
    neck_l_xy = (gonion_l_xy[0] - 10.0, min(float(h - 4), menton_xy[1] + 14.0))

    # Turtleneck / high-collar check: if clothing covers >=32% of the sub-mental zone right below menton,
    # the cervical neck is occluded by a turtleneck/scarf (do not mistake lower jaw flanks for neck!)
    sub_ment_y0 = int(min(h - 2, round(menton_xy[1] + 3)))
    sub_ment_y1 = int(min(h, round(menton_xy[1] + 0.24 * mid_third_h)))
    sub_ment_x0 = int(max(0, round(chin_r_xy[0])))
    sub_ment_x1 = int(min(w, max(sub_ment_x0 + 4, round(chin_l_xy[0]))))
    turtleneck_occ = (
        sub_ment_y1 > sub_ment_y0 + 2
        and float((seg[sub_ment_y0:sub_ment_y1, sub_ment_x0:sub_ment_x1] == CLS_CLOTH).mean()) >= 0.32
    )

    if (not turtleneck_occ) and neck_y1 > neck_y0 + 4:
        # Above menton, the chin (CLS_SKIN) sits in the middle while bare neck (CLS_NECK) flanks both sides!
        # Trim dark collar/shadow blur (e.g. rolled black turtleneck rim) from BiSeNet's stride-8 CLS_NECK edge
        skin_mask_main = seg == CLS_SKIN
        skin_med_L = float(np.median(L_full[skin_mask_main])) if skin_mask_main.sum() >= 100 else 55.0
        neck_L_ok = L_full[neck_y0:neck_y1, :] >= max(16.0, 0.36 * skin_med_L)
        neck_only = (seg[neck_y0:neck_y1, :] == CLS_NECK) & neck_L_ok
        neck_or_chin = neck_only | ((seg[neck_y0:neck_y1, :] == CLS_SKIN) & neck_L_ok)
        lefts, rights, ys_n = [], [], []
        for r_rel in range(neck_y1 - neck_y0):
            r_abs = neck_y0 + r_rel
            # Require genuine CLS_NECK pixels on BOTH left and right flanks of midline!
            l_flank = np.where(neck_only[r_rel, :ment_x_i])[0]
            r_flank = np.where(neck_only[r_rel, ment_x_i:])[0] + ment_x_i
            if len(l_flank) >= 5 and len(r_flank) >= 5:
                lx_n = float(l_flank[0])
                rx_n = float(r_flank[-1])
                if (rx_n - lx_n) > 0.55 * max(20.0, gonion_l_xy[0] - gonion_r_xy[0]):
                    # Only treat neck as occluded by clothing when cloth covers the front/central neck (turtleneck/scarf),
                    # NOT when open V-collar lapels frame the outer edges of bare neck skin!
                    cloth_row = seg[r_abs, :] == CLS_CLOTH
                    center_cloth = cloth_row[int(lx_n + 4) : max(int(lx_n + 5), int(rx_n - 4))].mean()
                    if center_cloth < 0.25:
                        lefts.append(lx_n)
                        rights.append(rx_n)
                        ys_n.append(float(r_abs))
            elif r_abs > menton_xy[1] + 3:
                xs_all = np.where(neck_or_chin[r_rel])[0]
                if len(xs_all) > 0.55 * max(20.0, gonion_l_xy[0] - gonion_r_xy[0]):
                    cloth_row = seg[r_abs, :] == CLS_CLOTH
                    if (
                        cloth_row[max(0, int(xs_all[0]) - 4) : int(xs_all[0]) + 1].mean() <= 0.5
                        and cloth_row[int(xs_all[-1]) : min(w, int(xs_all[-1]) + 5)].mean() <= 0.5
                    ):
                        lefts.append(float(xs_all[0]))
                        rights.append(float(xs_all[-1]))
                        ys_n.append(float(r_abs))
        if len(lefts) >= 2:
            pick_n = max(2, len(lefts) // 2)
            ny_med = float(np.median(ys_n[:pick_n]))
            neck_r_xy = (float(np.median(lefts[:pick_n])), ny_med)
            neck_l_xy = (float(np.median(rights[:pick_n])), ny_med)
            neck_occ = False

    if neck_occ:
        quality.occluded_regions.append("neck width (high collar/crop/shadow)")
    add_pt("neck_r", "Neck Border (R)", neck_r_xy, "neck", occluded=neck_occ)
    add_pt("neck_l", "Neck Border (L)", neck_l_xy, "neck", occluded=neck_occ)

    # Ears from BiSeNet CLS_L_EAR / CLS_R_EAR (strictly bounded to upper/mid-head ear band)
    ear_mask = (seg == CLS_L_EAR) | (seg == CLS_R_EAR)
    ear_y0 = max(0, int(brow_peak_r[1] - 0.15 * mid_third_h))
    ear_y1 = min(h, int(stom_y + 0.10 * mid_third_h))
    ear_band = np.zeros_like(ear_mask)
    ear_band[ear_y0:ear_y1, :] = ear_mask[ear_y0:ear_y1, :]
    r_ear_yx = np.argwhere(ear_band[:, :eye_mid_x])
    l_ear_yx = np.argwhere(ear_band[:, eye_mid_x:])
    ears_occ = len(r_ear_yx) < 35 and len(l_ear_yx) < 35
    if ears_occ:
        quality.occluded_regions.append("ears (obscured by hair or framing)")
        add_pt("ear_outer_r", "Ear Outer (R)", (zygo_r_xy[0] - 12.0, zygo_r_xy[1]), "ears", occluded=True)
        add_pt("ear_outer_l", "Ear Outer (L)", (zygo_l_xy[0] + 12.0, zygo_l_xy[1]), "ears", occluded=True)
    else:
        if len(r_ear_yx) >= 35:
            ey, ex = r_ear_yx[:, 0], r_ear_yx[:, 1]
            min_idx = int(np.argmin(ex))
            add_pt("ear_outer_r", "Ear Outer (R)", (float(ex[min_idx]), float(ey[min_idx])), "ears")
            add_pt("ear_top_r", "Ear Superior (R)", (float(np.median(ex)), float(np.min(ey))), "ears")
            add_pt("ear_bot_r", "Ear Inferior (R)", (float(np.median(ex)), float(np.max(ey))), "ears")
        else:
            add_pt("ear_outer_r", "Ear Outer (R)", (zygo_r_xy[0] - 12.0, zygo_r_xy[1]), "ears", occluded=True)

        if len(l_ear_yx) >= 35:
            ey, ex = l_ear_yx[:, 0], l_ear_yx[:, 1] + eye_mid_x
            max_idx = int(np.argmax(ex))
            add_pt("ear_outer_l", "Ear Outer (L)", (float(ex[max_idx]), float(ey[max_idx])), "ears")
            add_pt("ear_top_l", "Ear Superior (L)", (float(np.median(ex)), float(np.min(ey))), "ears")
            add_pt("ear_bot_l", "Ear Inferior (L)", (float(np.median(ex)), float(np.max(ey))), "ears")
        else:
            add_pt("ear_outer_l", "Ear Outer (L)", (zygo_l_xy[0] + 12.0, zygo_l_xy[1]), "ears", occluded=True)

    # Close-up wide-angle selfie distortion heuristic
    bizygo_px = max(1.0, zygo_l_xy[0] - zygo_r_xy[0])
    alar_px = alar_l_xy[0] - alar_r_xy[0]
    ipd_px = math.hypot(l_iris_c[0] - r_iris_c[0], l_iris_c[1] - r_iris_c[1])
    if (alar_px / bizygo_px) > 0.285 and (ipd_px / bizygo_px) > 0.495:
        quality.focal_distortion_warning = (
            "Likely short focal distance (<1 m selfie perspective distortion) inflating central nasal/IPD ratios relative to bizygomatic width"
        )

    heuristic_lm = LandmarkSet(view="front", image_width=w, image_height=h, facing="front", points=pts)
    if seg_override is None:
        from cranio_calib.vision.neural_refine import maybe_refine_frontal_landmarks

        lm_set = maybe_refine_frontal_landmarks(bgr_image, heuristic_lm, quality, seg)
    else:
        lm_set = heuristic_lm

    for w_msg in quality.pose_warnings + quality.expression_warnings:
        quality.photo_limitations.append(w_msg)
    if quality.focal_distortion_warning:
        quality.photo_limitations.append(quality.focal_distortion_warning)
    if quality.occluded_regions:
        quality.photo_limitations.append(
            "Occluded frontal landmarks: " + ", ".join(quality.occluded_regions)
        )

    colorimetry = _extract_colorimetry_and_3d_signals(bgr_image, seg, lm_set, pts3_canon)
    return lm_set, quality, colorimetry, seg


def _extract_colorimetry_and_3d_signals(
    bgr: np.ndarray,
    seg: np.ndarray,
    lm: LandmarkSet,
    pts3_canon: np.ndarray,
) -> ColorimetrySignals:
    """
    Compute resolution-normalized CIELAB skin/spot/mole/colouring signals AND
    3D pose-invariant orbital depth, midface projection, sub-malar concavity, and mandibular definition.
    """
    h, w = bgr.shape[:2]
    lab_cv = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab_cv[:, :, 0] * (100.0 / 255.0)
    A = lab_cv[:, :, 1] - 128.0
    B = lab_cv[:, :, 2] - 128.0

    sig = ColorimetrySignals()
    skin_mask = seg == CLS_SKIN
    stom = lm.pt("stomion_upper")
    ic_r, ic_l = lm.pt("iris_center_r"), lm.pt("iris_center_l")
    ipd_px = (
        math.hypot(ic_l.x - ic_r.x, ic_l.y - ic_r.y)
        if (ic_r and ic_l)
        else max(40.0, 0.28 * w)
    )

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
        # Illumination-invariant chromatic uniformity: strip smooth low-frequency lighting shadow first!
        k_illum = max(15, int(round(0.45 * ipd_px)) | 1)
        L_smooth_illum = cv2.GaussianBlur(L, (k_illum, k_illum), 0)
        A_smooth_illum = cv2.GaussianBlur(A, (k_illum, k_illum), 0)
        sig.skin_L_std = round(float(np.std((L - L_smooth_illum)[active_skin])), 2)
        sig.skin_a_std = round(float(np.std((A - A_smooth_illum)[active_skin])), 2)

        # Resolution-normalized skin patch (canonical IPD = 110 px) for scale-invariant blemish, mole & texture!
        norm_scale = 110.0 / max(16.0, ipd_px)
        nw = max(48, int(round(w * norm_scale)))
        nh = max(48, int(round(h * norm_scale)))
        L_n = cv2.resize(L, (nw, nh), interpolation=cv2.INTER_LINEAR)
        A_n = cv2.resize(A, (nw, nh), interpolation=cv2.INTER_LINEAR)
        sk_n = (
            cv2.resize(active_skin.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
            > 0
        )
        # Erode skin mask by 3px so hair/brow/nostril/lip edges never trigger false spots!
        sk_n_inner = cv2.erode(sk_n.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if sk_n_inner.sum() > 150:
            a_bg_n = cv2.GaussianBlur(A_n, (19, 19), 0)
            a_spike = A_n - a_bg_n
            # Active acne/erythema = localized redness spike (+Δa* > 3.6)
            sig.blemish_outlier_pct = round(
                float((a_spike[sk_n_inner] > 3.6).mean() * 100.0), 2
            )

            # Distinct dark pigment moles = compact localized -ΔL* spots (>10.5 L* darker than 15x15 local skin, without diffuse area)
            l_bg_n = cv2.GaussianBlur(L_n, (17, 17), 0)
            dark_spot = ((l_bg_n - L_n) > 10.5) & sk_n_inner & ((a_spike) < 5.5)
            n_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(
                dark_spot.astype(np.uint8), connectivity=8
            )
            moles = 0
            for cid in range(1, n_cc):
                area = int(cc_stats[cid, cv2.CC_STAT_AREA])
                cw_s = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
                ch_s = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
                # Compact round/oval spot (2..55 px at IPD=110 scale, aspect < 2.6)
                if 2 <= area <= 55 and max(cw_s, ch_s) <= 2.6 * max(1, min(cw_s, ch_s)):
                    moles += 1
            sig.mole_spot_count = float(moles)

            # Micro-texture Laplacian roughness at canonical IPD=110px scale
            l_den = cv2.GaussianBlur(L_n, (3, 3), 0)
            lap_n = np.abs(cv2.Laplacian(l_den, cv2.CV_32F, ksize=3))
            sig.skin_laplacian_roughness = round(float(np.median(lap_n[sk_n_inner])), 2)

        # Lower-third stubble / terminal follicle shadow
        if stom is not None:
            lower_skin = skin_mask.copy()
            lower_skin[: int(max(0, stom.y)), :] = False
            if lower_skin.sum() > 100:
                sig.stubble_delta_L = round(
                    float(sig.skin_L - float(np.median(L[lower_skin]))), 2
                )

    # Resolution-normalized gradient field for folds, tear trough, and mandibular/malar contours
    norm_s = 110.0 / max(16.0, ipd_px)
    nw2, nh2 = max(48, int(round(w * norm_s))), max(48, int(round(h * norm_s)))
    L_n2 = cv2.GaussianBlur(cv2.resize(L, (nw2, nh2), interpolation=cv2.INTER_LINEAR), (3, 3), 0)
    gx2 = cv2.Sobel(L_n2, cv2.CV_32F, 1, 0, ksize=3)
    gy2 = cv2.Sobel(L_n2, cv2.CV_32F, 0, 1, ksize=3)
    grad_n2 = np.hypot(gx2, gy2)

    alar_r, alar_l = lm.pt("alar_r"), lm.pt("alar_l")
    cheil_r, cheil_l = lm.pt("cheilion_r"), lm.pt("cheilion_l")
    if alar_r and alar_l and cheil_r and cheil_l:
        # Sample nasolabial fold crease strictly OUTSIDE nasal wing and ABOVE oral corner (avoiding nostril/lip edges!)
        y0 = int(max(0, round((min(alar_r.y, alar_l.y) + 4) * norm_s)))
        y1 = int(min(nh2, round((max(cheil_r.y, cheil_l.y) - 3) * norm_s)))
        rx0 = int(max(0, round((cheil_r.x - 4) * norm_s)))
        rx1 = int(min(nw2, round((alar_r.x - 3) * norm_s)))
        lx0 = int(max(0, round((alar_l.x + 3) * norm_s)))
        lx1 = int(min(nw2, round((cheil_l.x + 4) * norm_s)))
        patches = []
        if y1 > y0 + 2 and rx1 > rx0 + 2:
            patches.append(grad_n2[y0:y1, rx0:rx1])
        if y1 > y0 + 2 and lx1 > lx0 + 2:
            patches.append(grad_n2[y0:y1, lx0:lx1])
        if patches:
            vals = np.concatenate([p.ravel() for p in patches])
            sig.nasolabial_fold_gradient = round(float(np.percentile(vals, 82)), 2)

    # Infraorbital periorbital darkening & tear trough (compare tear-trough band vs adjacent mid-cheek skin on same side to cancel studio side-lighting!)
    ll_r, ll_l = lm.pt("lower_lid_r"), lm.pt("lower_lid_l")
    exo_r, endo_r = lm.pt("exo_r"), lm.pt("endo_r")
    exo_l, endo_l = lm.pt("exo_l"), lm.pt("endo_l")
    peri_deltas, tt_grads = [], []
    for ll_p, ex_p, en_p in ((ll_r, exo_r, endo_r), (ll_l, exo_l, endo_l)):
        if ll_p and ex_p and en_p:
            ew = max(6.0, abs(en_p.x - ex_p.x))
            py0 = int(min(h - 3, round(ll_p.y + 0.10 * ew)))
            py1 = int(min(h - 1, round(ll_p.y + 0.42 * ew)))
            cy0 = int(min(h - 2, round(ll_p.y + 0.52 * ew)))
            cy1 = int(min(h, round(ll_p.y + 0.92 * ew)))
            px0 = int(max(0, round(min(ex_p.x, en_p.x) + 0.12 * ew)))
            px1 = int(min(w, round(max(ex_p.x, en_p.x) - 0.10 * ew)))
            if py1 > py0 + 1 and cy1 > cy0 + 1 and px1 > px0 + 2:
                peri_L = float(np.median(L[py0:py1, px0:px1]))
                cheek_ref_L = float(np.median(L[cy0:cy1, px0:px1]))
                peri_a = float(np.median(A[py0:py1, px0:px1])) - float(np.median(A[cy0:cy1, px0:px1]))
                # Vascular/pigment dark circle combines L* drop vs immediate lower cheek + reddish/violaceous Δa*
                peri_deltas.append(max(0.0, (cheek_ref_L - peri_L) + 0.45 * max(0.0, peri_a)))
            npy0, npy1 = int(round(py0 * norm_s)), int(min(nh2, round(py1 * norm_s)))
            npx0, npx1 = int(round(px0 * norm_s)), int(min(nw2, round(px1 * norm_s)))
            if npy1 > npy0 + 1 and npx1 > npx0 + 2:
                tt_grads.append(float(np.percentile(grad_n2[npy0:npy1, npx0:npx1], 78)))
    if peri_deltas:
        sig.periorbital_delta_L = round(float(np.mean(peri_deltas)), 2)
    if tt_grads:
        sig.tear_trough_gradient = round(float(np.mean(tt_grads)), 2)

    # Sclera Whiteness & Sclera-White-Balanced Iris Coolness / Lightness!
    # Sampling strictly inside medial & lateral scleral white triangles (excluding pink lacrimal caruncle & lash shadow)
    im_r, il_r = lm.pt("iris_med_r"), lm.pt("iris_lat_r")
    im_l, il_l = lm.pt("iris_med_l"), lm.pt("iris_lat_l")
    yy, xx = np.ogrid[:h, :w]
    eye_mask = (seg == CLS_L_EYE) | (seg == CLS_R_EYE)

    sc_pixels_L, sc_pixels_a, sc_pixels_b = [], [], []
    sc_rgb_samples = []
    for ic, im, il, ex_p, en_p, ul_p, ll_p in (
        (ic_r, im_r, il_r, exo_r, endo_r, lm.pt("upper_lid_r"), ll_r),
        (ic_l, im_l, il_l, exo_l, endo_l, lm.pt("upper_lid_l"), ll_l),
    ):
        if ic and im and il and ex_p and en_p and ul_p and ll_p:
            rad = max(2.5, 0.5 * abs(im.x - il.x))
            ew = max(6.0, abs(en_p.x - ex_p.x))
            x_min_e = min(ex_p.x, en_p.x) + 0.14 * ew
            x_max_e = max(ex_p.x, en_p.x) - 0.16 * ew
            y_min_e = ul_p.y + 0.25 * max(2.0, ll_p.y - ul_p.y)
            y_max_e = ll_p.y - 0.10 * max(2.0, ll_p.y - ul_p.y)
            box_m = (
                (xx >= x_min_e)
                & (xx <= x_max_e)
                & (yy >= y_min_e)
                & (yy <= y_max_e)
                & (((xx - ic.x) ** 2 + (yy - ic.y) ** 2) >= (1.08 * rad) ** 2)
            )
            if (box_m & eye_mask).sum() >= 6:
                box_m = box_m & eye_mask
            if box_m.sum() >= 6:
                s_l = L[box_m]
                keep = s_l >= np.percentile(s_l, 45)
                sc_pixels_L.append(s_l[keep])
                sc_pixels_a.append(A[box_m][keep])
                sc_pixels_b.append(B[box_m][keep])
                sc_rgb_samples.append(bgr[box_m][keep].astype(np.float32))

    sclera_wb_bgr = np.array([200.0, 200.0, 200.0], dtype=np.float32)
    if sc_pixels_L:
        all_sL = np.concatenate(sc_pixels_L)
        all_sa = np.concatenate(sc_pixels_a)
        all_sb = np.concatenate(sc_pixels_b)
        all_srgb = np.concatenate(sc_rgb_samples, axis=0)
        sig.sclera_L = round(float(np.median(all_sL)), 2)
        sig.sclera_a = round(float(np.median(all_sa)), 2)
        sig.sclera_b = round(float(np.median(all_sb)), 2)
        sclera_wb_bgr = np.maximum(40.0, np.median(all_srgb, axis=0))
        # Relative sclera brightness vs cheek skin L* cancels dim photo exposure!
        rel_bright = sig.sclera_L - sig.skin_L
        # White-balance excess redness/yellowness relative to overall scene warmth (skin_b / skin_a)
        net_red = max(0.0, sig.sclera_a - max(2.0, 0.35 * sig.skin_a))
        net_yel = max(0.0, sig.sclera_b - max(3.0, 0.45 * sig.skin_b))
        sig.sclera_whiteness_index = round(
            float(np.clip(78.0 + 0.8 * rel_bright - 2.6 * net_red - 2.0 * net_yel, 10.0, 99.0)),
            2,
        )

    # Iris lightness & sclera-white-balanced coolness (distinguishes blue/green/grey eyes even in dim indoor light!)
    iris_ann = np.zeros((h, w), dtype=bool)
    for ic, im, il, ll_p in ((ic_r, im_r, il_r, ll_r), (ic_l, im_l, il_l, ll_l)):
        if ic and im and il:
            rad = max(2.5, 0.5 * abs(im.x - il.x))
            dist2 = (xx - ic.x) ** 2 + (yy - ic.y) ** 2
            max_y = (ll_p.y - 1.0) if ll_p else (ic.y + 0.85 * rad)
            # Sample lower/lateral unshadowed iris annulus (avoids upper eyelash shadow & central black pupil)
            iris_ann |= (
                (dist2 >= (0.38 * rad) ** 2)
                & (dist2 <= (0.80 * rad) ** 2)
                & (yy >= ic.y - 0.18 * rad)
                & (yy <= max_y)
            )
    if iris_ann.sum() >= 8:
        i_bgr = bgr[iris_ann].astype(np.float32)
        # Remove specular white corneal glint (>92nd percentile brightness) if enough pixels
        i_lum = i_bgr.mean(axis=1)
        if len(i_lum) > 16:
            glint_mask = i_lum <= np.percentile(i_lum, 90)
            i_bgr = i_bgr[glint_mask]
            i_L_vals = L[iris_ann][glint_mask]
            i_A_vals = A[iris_ann][glint_mask]
            i_B_vals = B[iris_ann][glint_mask]
        else:
            i_L_vals, i_A_vals, i_B_vals = L[iris_ann], A[iris_ann], B[iris_ann]

        sig.iris_L = round(float(np.percentile(i_L_vals, 65)), 2)
        sig.iris_chroma = round(float(np.median(np.hypot(i_A_vals, i_B_vals))), 2)
        # White-balance iris BGR against scene illuminant (70% sclera WB + 30% neutral skin-highlight WB)
        wb_B = float(sclera_wb_bgr[0])
        wb_G = float(sclera_wb_bgr[1])
        wb_R = float(sclera_wb_bgr[2])
        nB = np.median(i_bgr[:, 0]) / max(30.0, wb_B)
        nG = np.median(i_bgr[:, 1]) / max(30.0, wb_G)
        nR = np.median(i_bgr[:, 2]) / max(30.0, wb_R)
        # Blue/green/grey/ice-hazel irises have (0.55*nG + 0.45*nB) >= 0.86 * nR; dark brown melanin has nR >> nG > nB!
        cool_ratio = (0.52 * nG + 0.48 * nB - 0.84 * nR) / max(0.05, nR + nG + nB)
        rel_iris_L = (sig.iris_L / max(35.0, sig.skin_L)) * 50.0
        sig.iris_coolness_index = round(float(100.0 * cool_ratio + 0.45 * (rel_iris_L - 25.0)), 2)

    # Lips colour & smoothness (strip smooth lip shading gradient before measuring chapping/fissure std!)
    lip_mask = (seg == CLS_U_LIP) | (seg == CLS_L_LIP)
    if lip_mask.sum() > 40:
        sig.lip_delta_a = round(float(np.median(A[lip_mask])) - sig.skin_a, 2)
        L_lip_hi = L - cv2.GaussianBlur(L, (11, 11), 0)
        sig.lip_smoothness_std = round(float(np.std(L_lip_hi[lip_mask])), 2)

    # Eyebrow, eyelash, hair contrast & glabellar unibrow density
    brow_mask = (seg == CLS_L_BROW) | (seg == CLS_R_BROW)
    if brow_mask.sum() > 30:
        brow_L = float(np.percentile(L[brow_mask], 30))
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
        sig.hair_L = round(float(np.percentile(L[hair_mask], 38)), 2)

    bm_r, bm_l = lm.pt("brow_med_r"), lm.pt("brow_med_l")
    if bm_r and bm_l and bm_l.x > bm_r.x + 6:
        gx0 = int(max(0, bm_r.x + 0.22 * (bm_l.x - bm_r.x)))
        gx1 = int(min(w, bm_r.x + 0.78 * (bm_l.x - bm_r.x)))
        gy0 = int(max(0, min(bm_r.y, bm_l.y) - 5))
        gy1 = int(min(h, max(bm_r.y, bm_l.y) + 5))
        if gy1 > gy0 and gx1 > gx0:
            glab_brows = float(brow_mask[gy0:gy1, gx0:gx1].mean())
            glab_dark = float((L[gy0:gy1, gx0:gx1] < sig.skin_L - 16.0).mean())
            sig.glabellar_brow_fraction = round(max(glab_brows, 0.5 * glab_dark), 3)

    # Anterior nostril show
    prn, sn = lm.pt("pronasale_front"), lm.pt("subnasale")
    if alar_r and alar_l and prn and sn:
        nx0 = int(max(0, alar_r.x + 0.12 * (alar_l.x - alar_r.x)))
        nx1 = int(min(w, alar_r.x + 0.88 * (alar_l.x - alar_r.x)))
        ny0 = int(max(0, min(prn.y, sn.y) - 1))
        ny1 = int(min(h, max(prn.y, sn.y) + 3))
        if ny1 > ny0 + 1 and nx1 > nx0 + 4:
            patch_L = L[ny0:ny1, nx0:nx1]
            sig.nostril_dark_fraction = round(
                float((patch_L < min(24.0, sig.skin_L - 32.0)).mean()), 3
            )

    # ==================== 3D & SILHOUETTE ANGULARITY / DIMORPHISM SIGNALS ====================
    # Pose-de-rotated canonical 3D landmarks pts3_canon:
    # X = transverse, Y = vertical, Z = anterior-posterior depth (more negative Z = more anterior!)
    c_biz_w = max(
        20.0,
        float(
            max(
                pts3_canon[454, 0] - pts3_canon[234, 0],
                pts3_canon[356, 0] - pts3_canon[127, 0],
            )
        ),
    )
    z_brow = float(0.4 * pts3_canon[9, 2] + 0.3 * (pts3_canon[107, 2] + pts3_canon[336, 2]) * 0.5 + 0.3 * (pts3_canon[65, 2] + pts3_canon[295, 2]) * 0.5)
    z_eye = float(0.5 * (pts3_canon[159, 2] + pts3_canon[386, 2]))
    # Positive orbital_depth_3d_pct = deep-set globe behind projecting supraorbital brow ridge!
    sig.orbital_depth_3d_pct = round(((z_eye - z_brow) / c_biz_w) * 100.0, 2)

    z_trag = float(0.5 * (pts3_canon[234, 2] + pts3_canon[454, 2]))
    z_malar = float(0.5 * (pts3_canon[116, 2] + pts3_canon[345, 2]))
    z_maxilla = float(0.5 * pts3_canon[2, 2] + 0.5 * z_malar)
    sig.midface_projection_3d_pct = round(((z_trag - z_maxilla) / c_biz_w) * 100.0, 2)

    z_buccal = float(0.5 * (pts3_canon[207, 2] + pts3_canon[427, 2]))
    sig.submalar_concavity_3d_pct = round(((z_buccal - z_malar) / c_biz_w) * 100.0, 2)

    # Silhouette sub-zygomatic concavity vs chubby/bloated jowl convexity + gonial corner sharpness
    zygo_r, zygo_l = lm.pt("zygo_r"), lm.pt("zygo_l")
    gon_r, gon_l = lm.pt("gonion_r"), lm.pt("gonion_l")
    chin_r, chin_l = lm.pt("chin_r"), lm.pt("chin_l")
    ment = lm.pt("menton")

    if zygo_r and zygo_l and gon_r and gon_l and chin_r and chin_l and ment:
        biz_px = max(20.0, zygo_l.x - zygo_r.x)

        # 1. Measure actual lower-cheek silhouette bulge vs Zygion -> ChinCorner straight chord:
        # Positive = concave/lean sub-malar taper; Negative = bloated convex buccal/jowl bulge!
        mid_cheek_y = int(round(0.45 * (0.5 * (zygo_r.y + zygo_l.y)) + 0.55 * (0.5 * (gon_r.y + gon_l.y))))
        mc_r, mc_l, mcrocc, mclocc = _scan_skin_horizontal_span_per_side(
            seg, mid_cheek_y, 3, ment.x, gon_r.x, gon_l.x
        )
        t_interp = (mid_cheek_y - 0.5 * (zygo_r.y + zygo_l.y)) / max(
            10.0, 0.5 * (chin_r.y + chin_l.y) - 0.5 * (zygo_r.y + zygo_l.y)
        )
        t_interp = float(np.clip(t_interp, 0.1, 0.9))
        chord_w = (1.0 - t_interp) * biz_px + t_interp * max(10.0, chin_l.x - chin_r.x)
        if mc_r is not None and mc_l is not None and not (mcrocc and mclocc):
            actual_mc_w = mc_l - mc_r
            # Positive when cheek indents leanly inside zygion->chin taper; negative when fat cheeks bow outward
            sig.cheek_silhouette_concavity_pct = round(((chord_w - actual_mc_w) / biz_px) * 100.0, 2)

        # 2. Frontal Gonial Corner Angular Inflection (180° - interior angle of Zygion -> Gonion -> ChinCorner)
        def _corner_turn(z_p, g_p, c_p) -> float:
            v1 = (g_p.x - z_p.x, g_p.y - z_p.y)
            v2 = (c_p.x - g_p.x, c_p.y - g_p.y)
            n1, n2 = max(1e-5, math.hypot(*v1)), max(1e-5, math.hypot(*v2))
            cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
            return math.degrees(math.acos(cos_a))

        turn_deg = 0.5 * (_corner_turn(zygo_r, gon_r, chin_r) + _corner_turn(zygo_l, gon_l, chin_l))

        # 3. Directional Normal Luminance Contrast strictly across left & right inferior mandibular borders
        # (Skin 5px ABOVE jaw border minus submental shadow 6px BELOW jaw border — immune to messy beard/chin noise!)
        border_diffs: list[float] = []
        border_grads: list[float] = []
        for g_p, c_p in ((gon_r, chin_r), (gon_l, chin_l)):
            for frac in np.linspace(0.18, 0.85, 9):
                bx = g_p.x + frac * (c_p.x - g_p.x)
                by = g_p.y + frac * (c_p.y - g_p.y)
                # Inward-upward normal (toward jaw skin) vs outward-downward normal (into submental neck shadow)
                dx_seg, dy_seg = c_p.x - g_p.x, c_p.y - g_p.y
                slen = max(1.0, math.hypot(dx_seg, dy_seg))
                nx, ny = -dy_seg / slen, dx_seg / slen
                if ny < 0:
                    nx, ny = -nx, -ny  # (nx, ny) points downward-outward into submental zone
                step_px = max(2.5, 0.035 * ipd_px)
                in_x = int(np.clip(round(bx - nx * step_px), 1, w - 2))
                in_y = int(np.clip(round(by - ny * step_px), 1, h - 2))
                out_x = int(np.clip(round(bx + nx * step_px * 1.3), 1, w - 2))
                out_y = int(np.clip(round(by + ny * step_px * 1.3), 1, h - 2))
                # Exclude high dark shirt collar pixels so a black shirt doesn't fake a razor jawline on a double chin!
                if seg[out_y, out_x] != CLS_CLOTH:
                    border_diffs.append(float(L[in_y, in_x] - L[out_y, out_x]))
                nbx = int(np.clip(round(bx * norm_s), 1, nw2 - 2))
                nby = int(np.clip(round(by * norm_s), 1, nh2 - 2))
                border_grads.append(float(grad_n2[nby, nbx]))

        if border_diffs:
            sig.mandibular_border_contrast = round(float(np.percentile(border_diffs, 70)), 2)
        if border_grads:
            sig.lower_jaw_shadow_gradient = round(float(np.percentile(border_grads, 75)), 2)

        # 4. Low-frequency Malar-to-Buccal Ogee Shading (bright malar highlight minus oblique sub-malar hollow,
        # computed on heavily smoothed L* so wrinkles/acne NEVER fake hollow cheeks!)
        k_ogee = max(9, int(round(0.22 * ipd_px)) | 1)
        L_macro = cv2.GaussianBlur(L, (k_ogee, k_ogee), 0)
        ogee_vals: list[float] = []
        for sign_s, z_p, g_p, c_p in ((-1.0, zygo_r, gon_r, cheil_r), (1.0, zygo_l, gon_l, cheil_l)):
            if c_p is None:
                continue
            # Upper malar prominence point (inward from zygion beneath outer eye)
            mx = int(np.clip(round(z_p.x - sign_s * 0.14 * biz_px), 2, w - 3))
            my = int(np.clip(round(z_p.y + 0.04 * biz_px), 2, h - 3))
            # Sub-malar buccal hollow point (midway between malar, gonion, and oral commissure)
            hx = int(np.clip(round(0.38 * z_p.x + 0.32 * g_p.x + 0.30 * c_p.x), 2, w - 3))
            hy = int(np.clip(round(0.30 * z_p.y + 0.40 * g_p.y + 0.30 * c_p.y), 2, h - 3))
            ogee_vals.append(max(0.0, float(L_macro[my, mx] - L_macro[hy, hx])))
        if ogee_vals:
            sig.cheek_ogee_gradient = round(float(np.mean(ogee_vals)), 2)

        # Composite gonial corner sharpness & lower-midface leanness scores (0..100 scale)
        # Penalizes obtuse/bloated jaw taper (small turn_deg, negative cheek concavity) and rewards sharp mandibular definition
        sig.gonial_corner_sharpness = round(
            float(
                np.clip(
                    1.35 * turn_deg
                    + 1.40 * max(-4.0, sig.mandibular_border_contrast)
                    + 0.90 * sig.lower_jaw_shadow_gradient,
                    5.0,
                    98.0,
                )
            ),
            2,
        )
        sig.submental_leanness_index = round(
            float(
                np.clip(
                    34.0
                    + 3.2 * sig.cheek_silhouette_concavity_pct
                    + 1.8 * sig.cheek_ogee_gradient
                    + 1.1 * max(-5.0, sig.mandibular_border_contrast)
                    + 0.55 * (turn_deg - 20.0),
                    5.0,
                    98.0,
                )
            ),
            2,
        )

    return sig
