"""Lateral side-profile silhouette and cephalometric landmark extractor."""

from __future__ import annotations

import cv2
import numpy as np

from cranio_calib.vision.schemas import LandmarkPoint, LandmarkSet, PhotoQualityReport
from cranio_calib.vision.segmentation import (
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


def _smooth_1d(arr: np.ndarray, ksize: int = 9) -> np.ndarray:
    k = max(3, ksize | 1)
    pad = k // 2
    padded = np.pad(arr.astype(np.float64), (pad, pad), mode="edge")
    kernel = np.hanning(k + 2)[1:-1]
    kernel /= kernel.sum()
    return np.convolve(padded, kernel, mode="valid")


def extract_profile_analysis(
    bgr_image: np.ndarray, quality: PhotoQualityReport
) -> tuple[LandmarkSet | None, np.ndarray]:
    """
    Extract 15 classical lateral cephalometric profile landmarks from a side-profile photo
    using BiSeNet semantic masks (skin, nose, u_lip, l_lip, brow, ear, neck) and anterior
    silhouette curvature tracing.
    """
    h, w = bgr_image.shape[:2]
    quality.side_provided = True
    seg = parse_face_semantics(bgr_image)

    face_mask = np.isin(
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
        ],
    )
    nose_mask = seg == CLS_NOSE
    ulip_mask = seg == CLS_U_LIP
    llip_mask = seg == CLS_L_LIP
    ear_mask = (seg == CLS_L_EAR) | (seg == CLS_R_EAR)
    brow_mask = (seg == CLS_L_BROW) | (seg == CLS_R_BROW)
    eye_mask = (seg == CLS_L_EYE) | (seg == CLS_R_EYE)
    hair_mask = seg == 17  # CLS_HAIR

    # Fallback skin segmentation in YCrCb space if BiSeNet misses extreme/grayscale 90° profile crops
    if face_mask.sum() < 500:
        ycrcb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2YCrCb)
        cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
        skin_ycrcb = (cr >= 130) & (cr <= 178) & (cb >= 75) & (cb <= 130)
        if skin_ycrcb.sum() >= 500:
            face_mask = skin_ycrcb
        else:
            # Foreground Otsu fallback relative to border background luminance
            gray_bg = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
            border_val = float(
                np.median(
                    np.concatenate([gray_bg[0, :], gray_bg[:, 0], gray_bg[:, -1]])
                )
            )
            diff_bg = np.abs(gray_bg.astype(np.float32) - border_val)
            face_mask = diff_bg > max(14.0, float(np.percentile(diff_bg, 55)))

    if face_mask.sum() < 300:
        quality.side_detected = False
        quality.photo_limitations.append(
            "Side profile silhouette could not be segmented cleanly; side metrics assigned neutral fallback"
        )
        return None, seg

    # Keep largest connected component of face_mask so stray background fragments don't corrupt profile edge
    num_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(
        face_mask.astype(np.uint8), connectivity=8
    )
    if num_cc > 1:
        best_cc = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        face_mask = cc_labels == best_cc

    face_yx = np.argwhere(face_mask)
    face_cx = float(np.mean(face_yx[:, 1]))
    y_top = int(np.min(face_yx[:, 0]))
    y_bot = int(np.max(face_yx[:, 0]))
    face_h = max(20, y_bot - y_top)

    # Multi-signal facing direction vote (+ = facing right, - = facing left)
    # Works reliably even when BiSeNet assigns 0 pixels to CLS_NOSE on strict 90° lateral profiles!
    nose_yx = np.argwhere(nose_mask & face_mask)
    if len(nose_yx) < 15:
        nose_yx = np.argwhere(nose_mask)

    dir_vote = 0.0
    if len(nose_yx) >= 15:
        dir_vote += 3.0 * np.sign(float(np.mean(nose_yx[:, 1])) - face_cx)

    ant_feats = ulip_mask | llip_mask | eye_mask | brow_mask
    if ant_feats.sum() >= 20:
        dir_vote += 2.0 * np.sign(float(np.mean(np.argwhere(ant_feats)[:, 1])) - face_cx)

    post_feats = hair_mask | ear_mask
    if post_feats.sum() >= 40:
        # Hair and ear sit posteriorly (opposite the facing direction)
        dir_vote -= 1.5 * np.sign(float(np.mean(np.argwhere(post_feats)[:, 1])) - face_cx)

    if abs(dir_vote) < 0.5:
        # Silhouette nasal protrusion comparison between right edge and left edge in midface band
        mid_y0 = y_top + int(0.28 * face_h)
        mid_y1 = y_top + int(0.68 * face_h)
        right_xs, left_xs = [], []
        for yy in range(mid_y0, min(y_bot, mid_y1)):
            xs = np.where(face_mask[yy])[0]
            if len(xs) > 4:
                right_xs.append(float(xs[-1]))
                left_xs.append(float(xs[0]))
        if right_xs:
            r_prom = max(right_xs) - np.median(right_xs)
            l_prom = np.median(left_xs) - min(left_xs)
            dir_vote += 1.0 if r_prom >= l_prom else -1.0

    facing_right = dir_vote >= 0.0
    sign = 1.0 if facing_right else -1.0
    facing_label = "right" if facing_right else "left"

    # Build anterior profile curve x_ant[y] for y in [y_top..y_bot]
    ys = np.arange(y_top, y_bot + 1)
    x_ant = np.zeros(len(ys), dtype=np.float64)
    valid = np.zeros(len(ys), dtype=bool)
    for idx, y in enumerate(ys):
        xs = np.where(face_mask[y])[0]
        if len(xs) > 0:
            x_ant[idx] = float(xs[-1] if facing_right else xs[0])
            valid[idx] = True

    if valid.sum() < 20:
        quality.side_detected = False
        return None, seg

    # Interpolate any 1-pixel gaps; keep both crisp (3px) and smooth curves
    valid_idx = np.where(valid)[0]
    x_ant = np.interp(np.arange(len(ys)), valid_idx, x_ant[valid_idx])
    x_crisp = _smooth_1d(x_ant, ksize=3)
    x_smooth = _smooth_1d(x_ant, ksize=max(5, int(0.015 * face_h) | 1))

    # Signed anterior projection: larger value always means FURTHER FORWARD anteriorly
    proj = sign * x_smooth

    def pt_on_curve(y_val: int | float, crisp: bool = False) -> tuple[float, float]:
        yi = int(np.clip(round(y_val), y_top, y_bot))
        curve = x_crisp if crisp else x_smooth
        return (float(curve[yi - y_top]), float(yi))

    # 1. Pronasale (nasal tip): maximum anterior projection within nose vertical range
    # Falls back to midface anatomical band [25%..66% of face_h] when BiSeNet merges 90° profile nose into CLS_SKIN!
    if len(nose_yx) >= 20:
        ny_min = int(np.percentile(nose_yx[:, 0], 5))
        ny_max = int(np.percentile(nose_yx[:, 0], 98))
    else:
        ny_min = y_top + int(0.26 * face_h)
        ny_max = y_top + int(0.65 * face_h)
        if eye_mask.sum() > 15:
            ny_min = max(ny_min, int(np.median(np.argwhere(eye_mask)[:, 0])))
        if ulip_mask.sum() > 15:
            ny_max = min(ny_max, int(np.percentile(np.argwhere(ulip_mask)[:, 0], 15)) - 2)
        ny_max = max(ny_min + 6, ny_max)
    prn_slice = slice(max(0, ny_min - y_top), min(len(ys), ny_max - y_top + 1))
    prn_rel = int(np.argmax(proj[prn_slice]))
    y_pronasale = int(ys[prn_slice.start + prn_rel])
    p_pronasale = pt_on_curve(y_pronasale, crisp=True)

    # 2. Glabella (supraorbital prominence at eyebrow level) & Superior Forehead
    if brow_mask.sum() > 20:
        brow_ys = np.argwhere(brow_mask)[:, 0]
        by_top = int(np.percentile(brow_ys, 10))
        by_bot = int(np.percentile(brow_ys, 85))
        glab_y0 = max(y_top + int(0.05 * face_h), by_top - int(0.03 * face_h))
        glab_y1 = max(glab_y0 + 3, by_bot)
    else:
        glab_y0 = max(y_top + int(0.16 * face_h), int(y_pronasale - 0.28 * face_h))
        glab_y1 = max(glab_y0 + 4, int(y_pronasale - 0.18 * face_h))

    # Pick glabella as maximum anterior prominence relative to forehead->nasion trend inside brow band
    glab_slice = slice(max(0, glab_y0 - y_top), min(len(ys), glab_y1 - y_top + 1))
    y_glabella = (
        int(ys[glab_slice.start + int(np.argmax(proj[glab_slice]))])
        if glab_slice.stop > glab_slice.start
        else glab_y0
    )
    p_glabella = pt_on_curve(y_glabella)
    y_forehead_sup = max(y_top + int(0.05 * face_h), int(y_glabella - 0.10 * face_h))

    # 3. Nasion (radix): deepest posterior concavity relative to the Glabella -> Pronasale chord!
    # Anatomically bounded between glabella (brow) and mid-upper nose (around eye vertical band)
    nas_y0 = min(y_pronasale - 6, y_glabella + 3)
    if eye_mask.sum() > 15:
        ey_bot = int(np.percentile(np.argwhere(eye_mask)[:, 0], 95))
        nas_y1 = min(int(y_pronasale - 0.05 * face_h), max(nas_y0 + 4, ey_bot + int(0.03 * face_h)))
    else:
        nas_y1 = max(nas_y0 + 4, int(y_glabella + 0.55 * (y_pronasale - y_glabella)))

    p_gl_arr = np.array(p_glabella)
    p_pr_arr = np.array(p_pronasale)
    gp_chord = p_pr_arr - p_gl_arr
    gp_len = max(1e-6, float(np.linalg.norm(gp_chord)))
    # Posterior inward normal relative to Glabella -> Pronasale chord
    inward_normal = (
        np.array([-gp_chord[1], gp_chord[0]]) / gp_len
        if facing_right
        else np.array([gp_chord[1], -gp_chord[0]]) / gp_len
    )
    best_nas_y = int(round(0.5 * (nas_y0 + nas_y1)))
    best_nas_depth = -1e9
    for cy in range(nas_y0, nas_y1 + 1):
        pc = np.array(pt_on_curve(cy, crisp=True))
        d_in = float(np.dot(pc - p_gl_arr, inward_normal))
        if d_in > best_nas_depth:
            best_nas_depth = d_in
            best_nas_y = cy
    y_nasion = best_nas_y

    # 4. Dorsum midpoint along nasal bridge
    y_dorsum = int(round(0.5 * (y_nasion + y_pronasale)))

    # 5. Upper & Lower Lip apices + Stomion + Subnasale (using crisp curve so subnasale corner isn't rounded)
    if ulip_mask.sum() > 15 and llip_mask.sum() > 15:
        uy = np.argwhere(ulip_mask)[:, 0]
        ly = np.argwhere(llip_mask)[:, 0]
        y_ulip_top = int(np.percentile(uy, 8))
        y_lab_sup = int(np.clip(round(np.percentile(uy, 50)), y_pronasale + 5, y_bot - 10))
        y_stomion = int(np.clip(round(0.5 * (np.percentile(uy, 92) + np.percentile(ly, 8))), y_lab_sup + 2, y_bot - 8))
        y_lab_inf = int(np.clip(round(np.percentile(ly, 50)), y_stomion + 2, y_bot - 6))
        y_llip_bot = int(np.percentile(ly, 92))
    else:
        y_ulip_top = int(y_pronasale + 0.08 * face_h)
        y_lab_sup = int(y_pronasale + 0.13 * face_h)
        y_stomion = int(y_pronasale + 0.17 * face_h)
        y_lab_inf = int(y_pronasale + 0.21 * face_h)
        y_llip_bot = int(y_pronasale + 0.25 * face_h)

    # Subnasale: deepest inward corner vertex between pronasale and upper vermilion border using crisp contour
    sn_y0 = min(y_bot - 6, max(y_pronasale + 2, ny_max - int(0.025 * face_h)))
    sn_y1 = max(sn_y0 + 3, min(y_bot - 4, y_ulip_top + 2))
    p_ls = np.array(pt_on_curve(y_lab_sup, crisp=True))
    best_sn_y = int(round(0.5 * (sn_y0 + sn_y1)))
    best_depth = -1e9
    chord = p_ls - p_pr_arr
    chord_len = max(1e-6, float(np.linalg.norm(chord)))
    sn_normal = (
        np.array([-chord[1], chord[0]]) / chord_len
        if facing_right
        else np.array([chord[1], -chord[0]]) / chord_len
    )
    for cy in range(sn_y0, sn_y1 + 1):
        pc = np.array(pt_on_curve(cy, crisp=True))
        depth = float(np.dot(pc - p_pr_arr, sn_normal))
        if depth > best_depth:
            best_depth = depth
            best_sn_y = cy
    y_subnasale = best_sn_y
    p_subnasale = pt_on_curve(y_subnasale, crisp=True)

    # Columella tangent point along under-nose border (near anterior third of pronasale..subnasale)
    columella_xy = pt_on_curve(0.35 * y_pronasale + 0.65 * y_subnasale, crisp=True)

    # 6. Supramentale (B-point concavity), Pogonion (anterior chin apex), Menton (inferior chin)
    sm_y0 = min(y_bot - 6, max(y_lab_inf + 2, y_llip_bot - 2))
    sm_y1 = min(y_bot - 4, int(sm_y0 + 0.14 * face_h))
    sm_slice = slice(max(0, sm_y0 - y_top), min(len(ys), sm_y1 - y_top + 1))
    y_supramentale = (
        ys[sm_slice.start + int(np.argmin(proj[sm_slice]))]
        if sm_slice.stop > sm_slice.start
        else sm_y0
    )

    pog_y0 = min(y_bot - 3, int(y_supramentale + 2))
    pog_y1 = min(y_bot, int(y_bot - 0.02 * face_h))
    pog_slice = slice(max(0, pog_y0 - y_top), min(len(ys), max(pog_y0 - y_top + 1, pog_y1 - y_top + 1)))
    y_pogonion = (
        ys[pog_slice.start + int(np.argmax(proj[pog_slice]))]
        if pog_slice.stop > pog_slice.start
        else int(0.5 * (y_supramentale + y_bot))
    )
    p_pogonion = pt_on_curve(y_pogonion)

    # Menton: lowest inferior point of the anterior chin pad (within ~0.07*face_h behind pogonion, avoiding neck junction)
    chin_band_x0 = int(p_pogonion[0] - (0.07 * face_h if facing_right else 0.015 * face_h))
    chin_band_x1 = int(p_pogonion[0] + (0.015 * face_h if facing_right else 0.07 * face_h))
    chin_band_x0 = max(0, chin_band_x0)
    chin_band_x1 = min(w, max(chin_band_x0 + 6, chin_band_x1))
    chin_yx = np.argwhere(face_mask[int(y_pogonion) :, chin_band_x0:chin_band_x1])
    if len(chin_yx) > 5:
        max_cy = int(np.max(chin_yx[:, 0]))
        xs_at_bot = chin_yx[chin_yx[:, 0] >= max_cy - 1, 1] + chin_band_x0
        menton_xy = (float(np.median(xs_at_bot)), float(int(y_pogonion) + max_cy))
    else:
        menton_xy = (p_pogonion[0] - sign * 0.03 * face_h, float(y_bot))

    # 7. Posterior Ramus (Articulare / Tragus base) and Gonion (mandibular corner)
    # Use ear mask (anterior-inferior ear insertion = tragus/condyle region) + skin/neck jaw shadow boundary
    if ear_mask.sum() > 40:
        ear_yx = np.argwhere(ear_mask)
        ear_ant_x = float(np.percentile(ear_yx[:, 1], 92 if facing_right else 8))
        ear_inf_y = float(np.percentile(ear_yx[:, 0], 78))
        articulare_xy = (ear_ant_x, ear_inf_y)
    else:
        # Fallback anatomical prior relative to eye/nasion-to-pronasale depth
        depth_est = abs(p_pronasale[0] - pt_on_curve(y_nasion)[0]) * 3.6
        articulare_xy = (p_subnasale[0] - sign * max(0.28 * face_h, depth_est), float(y_pronasale))

    # Trace lower/posterior skin-to-neck/bg contour between articulare_xy and menton_xy to locate Gonion
    # Gonion maximizes perpendicular corner distance from the chord connecting articulare_xy -> menton_xy!
    p_art = np.array(articulare_xy)
    p_men = np.array(menton_xy)
    gon_y0 = int(max(0, min(h - 2, round(p_art[1] + 0.15 * (p_men[1] - p_art[1])))))
    gon_y1 = int(max(gon_y0 + 4, min(h - 1, round(p_men[1] - 2))))

    # Also compute grayscale gradient inside jaw zone so sharp jaw shadow over neck helps refine gonion
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)

    jaw_pts: list[np.ndarray] = []
    for yy in range(gon_y0, gon_y1 + 1):
        xs = np.where(face_mask[yy])[0]
        if len(xs) > 4:
            post_x = float(xs[0] if facing_right else xs[-1])
            # Don't go behind articulare by huge hair/neck bleed
            if facing_right:
                post_x = max(post_x, p_art[0] - 0.08 * face_h)
            else:
                post_x = min(post_x, p_art[0] + 0.08 * face_h)
            jaw_pts.append(np.array([post_x, float(yy)]))

    chord_am = p_men - p_art
    am_len = max(1e-6, float(np.linalg.norm(chord_am)))
    # Unit normal pointing posterior-inferiorly (toward the gonial corner)
    if facing_right:
        # articulare is top-left, menton is bottom-right -> posterior-inferior normal is (-dy, dx)
        normal = np.array([-chord_am[1], chord_am[0]]) / am_len
    else:
        normal = np.array([chord_am[1], -chord_am[0]]) / am_len

    best_gon = p_art + np.array([0.0, 0.62 * max(20.0, p_men[1] - p_art[1])])
    best_score = -1e9
    for jp in jaw_pts:
        dist_corner = float(np.dot(jp - p_art, normal))
        ix, iy = int(np.clip(jp[0], 1, w - 2)), int(np.clip(jp[1], 1, h - 2))
        edge_bonus = 0.08 * float(gmag[iy, ix])
        score = dist_corner + edge_bonus
        if score > best_score:
            best_score = score
            best_gon = jp

    gonion_side_xy = (float(best_gon[0]), float(best_gon[1]))
    quality.side_detected = True

    pts: dict[str, LandmarkPoint] = {}

    def add_pt(pid: str, label: str, xy: tuple[float, float], group: str) -> None:
        pts[pid] = LandmarkPoint(
            id=pid,
            label=label,
            x=round(float(xy[0]), 2),
            y=round(float(xy[1]), 2),
            group=group,
        )

    add_pt("forehead_sup", "Superior Forehead", pt_on_curve(y_forehead_sup), "upper_profile")
    add_pt("glabella_side", "Glabella (Profile)", p_glabella, "upper_profile")
    add_pt("nasion_side", "Nasion / Radix (Profile)", pt_on_curve(y_nasion, crisp=True), "nose_profile")
    add_pt("dorsum_side", "Mid-Dorsum (Profile)", pt_on_curve(y_dorsum, crisp=True), "nose_profile")
    add_pt("pronasale_side", "Pronasale / Tip (Profile)", p_pronasale, "nose_profile")
    add_pt("columella_side", "Columella", columella_xy, "nose_profile")
    add_pt("subnasale_side", "Subnasale (Profile)", p_subnasale, "nose_profile")
    add_pt("labiale_superius_side", "Labiale Superius (Profile)", pt_on_curve(y_lab_sup, crisp=True), "lips_profile")
    add_pt("stomion_side", "Stomion (Profile)", pt_on_curve(y_stomion), "lips_profile")
    add_pt("labiale_inferius_side", "Labiale Inferius (Profile)", pt_on_curve(y_lab_inf), "lips_profile")
    add_pt("supramentale_side", "Supramentale / B-Point", pt_on_curve(y_supramentale), "chin_profile")
    add_pt("pogonion_side", "Pogonion (Profile)", p_pogonion, "chin_profile")
    add_pt("menton_side", "Menton (Profile)", menton_xy, "jaw_profile")
    add_pt("gonion_side", "Gonion (Profile)", gonion_side_xy, "jaw_profile")
    add_pt("articulare_side", "Articulare / Ramus Top", articulare_xy, "jaw_profile")

    # 8. Frankfort Horizontal Plane reference points (Porion near upper tragus -> Orbitale below eye)
    if ear_mask.sum() > 40:
        ear_yx = np.argwhere(ear_mask)
        porion_xy = (
            float(np.percentile(ear_yx[:, 1], 88 if facing_right else 12)),
            float(np.percentile(ear_yx[:, 0], 38)),
        )
    else:
        porion_xy = (articulare_xy[0], articulare_xy[1] - 0.05 * face_h)

    if eye_mask.sum() > 15:
        eye_yx = np.argwhere(eye_mask)
        orbitale_xy = (
            float(np.percentile(eye_yx[:, 1], 75 if facing_right else 25)),
            float(np.percentile(eye_yx[:, 0], 98) + 0.018 * face_h),
        )
    else:
        orbitale_xy = (
            p_glabella[0] - sign * 0.04 * face_h,
            float(y_nasion + 0.22 * (y_pronasale - y_nasion)),
        )

    add_pt("porion_side", "Porion (Frankfort Rear)", porion_xy, "frankfort")
    add_pt("orbitale_side", "Orbitale (Frankfort Front)", orbitale_xy, "frankfort")

    return (
        LandmarkSet(
            view="side",
            image_width=w,
            image_height=h,
            facing=facing_label,
            points=pts,
        ),
        seg,
    )
