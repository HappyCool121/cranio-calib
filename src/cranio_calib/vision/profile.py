"""Lateral side-profile silhouette and sub-pixel CIELAB cephalometric landmark extractor."""

from __future__ import annotations

import math

import cv2
import mediapipe as mp
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from cranio_calib.vision.frontal import _cached_face_landmarker
from cranio_calib.vision.schemas import LandmarkPoint, LandmarkSet, PhotoQualityReport
from cranio_calib.vision.segmentation import (
    CLS_HAIR,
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


def _median_1d(arr: np.ndarray, ksize: int = 5) -> np.ndarray:
    k = max(3, ksize | 1)
    pad = k // 2
    padded = np.pad(arr.astype(np.float64), (pad, pad), mode="edge")
    return np.median(sliding_window_view(padded, k), axis=-1)


def _suppress_annotation_guide_lines(bgr: np.ndarray) -> np.ndarray:
    """
    Inpaint thin 1–4 px artificial horizontal/vertical reference lines (e.g., Frankfort
    horizontal lines drawn on clinical/guide profile photos) so they do not split BiSeNet masks.
    """
    h, w = bgr.shape[:2]
    clean = bgr.copy()
    med = cv2.medianBlur(clean, 9)
    diff = np.abs(clean.astype(np.int16) - med.astype(np.int16)).max(axis=2)

    # Horizontal annotation lines spanning >40% of image width
    for sr in np.where((diff > 22).mean(axis=1) > 0.40)[0]:
        y0, y1 = max(0, int(sr) - 2), min(h, int(sr) + 3)
        clean[y0:y1, :] = med[y0:y1, :]

    # Vertical annotation lines spanning >40% of image height
    for sc in np.where((diff > 22).mean(axis=0) > 0.40)[0]:
        x0, x1 = max(0, int(sc) - 2), min(w, int(sc) + 3)
        clean[:, x0:x1] = med[:, x0:x1]

    return clean


def _clamp_orbital_notches(
    x_curve: np.ndarray, sign: float, y_top: int, y_glab_est: int, y_prn_est: int
) -> np.ndarray:
    """
    Prevent dark eyebrow tips or protruding eyelashes from causing sharp 4–10 px spikes
    in the supraorbital/radix band without flattening the anatomical Nasion concavity.
    """
    out = x_curve.copy()
    i0 = max(0, y_glab_est - 8 - y_top)
    i1 = min(len(out), max(i0 + 8, y_prn_est - 6 - y_top))
    if i1 - i0 >= 9:
        band_med = _median_1d(out[i0:i1], ksize=11)
        out[i0:i1] = _smooth_1d(band_med, ksize=5)
    return out


def extract_profile_analysis(
    bgr_image: np.ndarray, quality: PhotoQualityReport
) -> tuple[LandmarkSet | None, np.ndarray]:
    """
    Extract 17 classical lateral cephalometric profile landmarks from a side-profile photo
    using BiSeNet semantic masks, CIELAB sub-pixel dermal contour refinement (eliminating CNN
    stride bridging across Nasion & Subnasale concavities), anatomical ramus/ear priors, and
    optional MediaPipe near-profile fusion.
    """
    h, w = bgr_image.shape[:2]
    quality.side_provided = True

    bgr_clean = _suppress_annotation_guide_lines(bgr_image)
    seg = parse_face_semantics(bgr_clean)

    # Optional MediaPipe near-profile prior (fires on ~60–82° profiles, None on strict 90° profiles)
    mp_lms = None
    try:
        rgb_s = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2RGB)
        mp_res = _cached_face_landmarker().detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_s)
        )
        if mp_res.face_landmarks:
            mp_lms = mp_res.face_landmarks[0]
    except Exception:  # noqa: BLE001
        mp_lms = None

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
    ear_raw = (seg == CLS_L_EAR) | (seg == CLS_R_EAR)
    brow_mask = (seg == CLS_L_BROW) | (seg == CLS_R_BROW)
    eye_mask = (seg == CLS_L_EYE) | (seg == CLS_R_EYE)
    hair_mask = seg == CLS_HAIR

    # Ignore pure-white or pure-black rotated corner padding wedges
    b_ch, g_ch, r_ch = bgr_clean[:, :, 0], bgr_clean[:, :, 1], bgr_clean[:, :, 2]
    pad_corner = ((b_ch > 246) & (g_ch > 246) & (r_ch > 246)) | (
        (b_ch < 4) & (g_ch < 4) & (r_ch < 4)
    )
    face_mask = face_mask & (~pad_corner)

    # Fallback skin segmentation in YCrCb / Otsu space if BiSeNet misses extreme/grayscale 90° crops
    if face_mask.sum() < 500:
        ycrcb = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2YCrCb)
        cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
        skin_ycrcb = (cr >= 130) & (cr <= 178) & (cb >= 75) & (cb <= 130) & (~pad_corner)
        if skin_ycrcb.sum() >= 500:
            face_mask = skin_ycrcb
        else:
            gray_bg = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2GRAY)
            valid_bg = gray_bg[~pad_corner] if (~pad_corner).sum() > 100 else gray_bg.ravel()
            border_val = float(np.percentile(valid_bg, 25))
            diff_bg = np.abs(gray_bg.astype(np.float32) - border_val)
            face_mask = (diff_bg > max(14.0, float(np.percentile(diff_bg, 55)))) & (~pad_corner)

    if face_mask.sum() < 300:
        quality.side_detected = False
        quality.photo_limitations.append(
            "Side profile silhouette could not be segmented cleanly; side metrics assigned neutral fallback"
        )
        return None, seg

    # Largest connected component of face_mask
    num_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(
        face_mask.astype(np.uint8), connectivity=8
    )
    if num_cc > 1:
        best_cc = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        face_mask = cc_labels == best_cc

    nose_mask = nose_mask & face_mask
    ulip_mask = ulip_mask & face_mask
    llip_mask = llip_mask & face_mask
    brow_mask = brow_mask & face_mask
    eye_mask = eye_mask & face_mask

    face_yx = np.argwhere(face_mask)
    face_cx = float(np.mean(face_yx[:, 1]))
    y_top = int(np.min(face_yx[:, 0]))
    y_bot = int(np.max(face_yx[:, 0]))
    face_h = max(20, y_bot - y_top)

    # Multi-signal facing direction vote (+ = facing right, - = facing left)
    nose_yx = np.argwhere(nose_mask)
    if len(nose_yx) < 15:
        nose_yx = np.argwhere(seg == CLS_NOSE)

    dir_vote = 0.0
    if len(nose_yx) >= 15:
        dir_vote += 3.0 * np.sign(float(np.mean(nose_yx[:, 1])) - face_cx)

    ant_feats = ulip_mask | llip_mask | eye_mask | brow_mask
    if ant_feats.sum() >= 20:
        dir_vote += 2.0 * np.sign(float(np.mean(np.argwhere(ant_feats)[:, 1])) - face_cx)

    post_feats = hair_mask | ear_raw
    if post_feats.sum() >= 40:
        dir_vote -= 1.5 * np.sign(float(np.mean(np.argwhere(post_feats)[:, 1])) - face_cx)

    if abs(dir_vote) < 0.5:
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

    # Coarse BiSeNet anterior profile curve x_coarse[y]
    ys = np.arange(y_top, y_bot + 1)
    x_coarse = np.zeros(len(ys), dtype=np.float64)
    valid = np.zeros(len(ys), dtype=bool)
    for idx, y in enumerate(ys):
        xs = np.where(face_mask[y])[0]
        if len(xs) > 0:
            x_coarse[idx] = float(xs[-1] if facing_right else xs[0])
            valid[idx] = True

    if valid.sum() < 20:
        quality.side_detected = False
        return None, seg

    valid_idx = np.where(valid)[0]
    x_coarse = np.interp(np.arange(len(ys)), valid_idx, x_coarse[valid_idx])

    # CIELAB sub-pixel dermal contour refinement:
    # Eliminates BiSeNet stride-8 bridging across Nasion & Subnasale concavities against low-contrast backgrounds
    lab = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2LAB).astype(np.float32)
    dermal_mask = np.isin(seg, [CLS_SKIN, CLS_NOSE, CLS_U_LIP, CLS_L_LIP, CLS_MOUTH])
    max_inward = max(20, int(0.095 * face_h))
    max_outward = max(10, int(0.035 * face_h))

    bg_samples: list[np.ndarray] = []
    skin_samples: list[np.ndarray] = []
    for idx in range(int(0.08 * len(ys)), int(0.88 * len(ys)), 3):
        yy = int(ys[idx])
        xc = int(round(x_coarse[idx]))
        for d_out in range(12, max_outward + 18, 3):
            bx = xc + int(sign * d_out)
            if (
                2 <= bx < w - 2
                and (not face_mask[yy, bx])
                and (not pad_corner[yy, bx])
                and (not hair_mask[yy, bx])
            ):
                bg_samples.append(lab[yy, bx])
        for d_in in range(int(0.04 * face_h), int(0.12 * face_h), 3):
            sx = xc - int(sign * d_in)
            if 2 <= sx < w - 2 and dermal_mask[yy, sx]:
                skin_samples.append(lab[yy, sx])

    x_refined = x_coarse.copy()
    if len(bg_samples) >= 20 and len(skin_samples) >= 20:
        bg_med = np.median(np.array(bg_samples), axis=0)
        sk_med = np.median(np.array(skin_samples), axis=0)
        if float(np.linalg.norm(sk_med - bg_med)) >= 13.5:
            # Also gather lip reference color so vermilion / stomion shadow isn't notched inward
            lip_only = ulip_mask | llip_mask
            lip_med = (
                np.median(lab[lip_only], axis=0) if lip_only.sum() >= 25 else sk_med
            )
            lip_y_lo = int(np.min(np.argwhere(lip_only)[:, 0])) - 3 if lip_only.sum() >= 25 else -1
            lip_y_hi = int(np.max(np.argwhere(lip_only)[:, 0])) + 3 if lip_only.sum() >= 25 else -1

            for idx, yy in enumerate(ys):
                xc = int(round(x_coarse[idx]))
                loc_s = []
                for dy in (-6, 0, 6):
                    y2 = int(np.clip(yy + dy, 0, h - 1))
                    for din in (
                        int(0.025 * face_h),
                        int(0.055 * face_h),
                        int(0.090 * face_h),
                    ):
                        sx = int(np.clip(xc - sign * din, 0, w - 1))
                        if dermal_mask[y2, sx]:
                            loc_s.append(lab[y2, sx])
                s_ref = (
                    0.65 * np.median(np.array(loc_s), axis=0) + 0.35 * sk_med
                    if len(loc_s) >= 3
                    else sk_med
                )
                in_lip_band = lip_y_lo <= yy <= lip_y_hi

                loc_b = []
                for dout in (10, 18, 26):
                    bx = int(np.clip(xc + sign * dout, 0, w - 1))
                    if (not pad_corner[yy, bx]) and (not dermal_mask[yy, bx]):
                        loc_b.append(lab[yy, bx])
                b_ref = (
                    0.5 * np.median(np.array(loc_b), axis=0) + 0.5 * bg_med
                    if len(loc_b) >= 2
                    else bg_med
                )
                if float(np.linalg.norm(s_ref - b_ref)) < 11.0:
                    continue

                found_x = None
                # Chromaticity-weighted CIELAB distance (weights a*, b* 1.8x vs L* 0.55x) so shadowed
                # warm skin under the columella/radix still matches dermal skin over neutral gray/dark backgrounds!
                ch_w = np.array([0.55, 1.80, 1.80], dtype=np.float32)
                for step in range(-8, max_inward + 1):
                    tx = int(xc - sign * step)
                    if tx < 2 or tx >= w - 2 or pad_corner[yy, tx]:
                        continue
                    d_sk = float(np.linalg.norm((lab[yy, tx] - s_ref) * ch_w))
                    if in_lip_band:
                        d_sk = min(d_sk, float(np.linalg.norm((lab[yy, tx] - lip_med) * ch_w)))
                    d_bg = float(np.linalg.norm((lab[yy, tx] - b_ref) * ch_w))
                    tx2 = int(np.clip(tx - sign * 2, 0, w - 1))
                    d_sk2 = float(np.linalg.norm((lab[yy, tx2] - s_ref) * ch_w))
                    if in_lip_band:
                        d_sk2 = min(d_sk2, float(np.linalg.norm((lab[yy, tx2] - lip_med) * ch_w)))
                    d_bg2 = float(np.linalg.norm((lab[yy, tx2] - b_ref) * ch_w))
                    if d_sk < 0.92 * d_bg and d_sk2 < 0.95 * d_bg2:
                        found_x = float(tx)
                        break
                if found_x is not None:
                    x_refined[idx] = found_x

    x_med = _median_1d(x_refined, ksize=5)

    # Initial Pronasale & Glabella vertical estimates so we can smooth any eyelash/brow spikes in orbital band
    proj_init = sign * _smooth_1d(x_med, ksize=5)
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
    y_prn_est = int(ys[prn_slice.start + int(np.argmax(proj_init[prn_slice]))])

    if brow_mask.sum() > 20:
        brow_ys = np.argwhere(brow_mask)[:, 0]
        glab_y0 = max(y_top + 8, int(np.percentile(brow_ys, 12)) - int(0.02 * face_h))
        glab_y1 = max(glab_y0 + 4, min(y_prn_est - 12, int(np.percentile(brow_ys, 88))))
    elif mp_lms is not None:
        glab_y0 = max(y_top + 8, int(min(mp_lms[9].y, mp_lms[105].y, mp_lms[334].y) * h))
        glab_y1 = max(glab_y0 + 4, min(y_prn_est - 12, int(max(mp_lms[9].y, mp_lms[55].y, mp_lms[285].y) * h)))
    else:
        glab_y0 = max(y_top + int(0.14 * face_h), int(y_prn_est - 0.28 * face_h))
        glab_y1 = max(glab_y0 + 4, int(y_prn_est - 0.18 * face_h))

    x_clean = _clamp_orbital_notches(x_med, sign, y_top, glab_y0, y_prn_est)
    x_crisp = _smooth_1d(x_clean, ksize=3)
    x_smooth = _smooth_1d(x_clean, ksize=max(5, int(0.015 * face_h) | 1))
    proj_crisp = sign * x_crisp
    proj_smooth = sign * x_smooth

    def pt_on_curve(y_val: int | float, crisp: bool = False) -> tuple[float, float]:
        yi = int(np.clip(round(y_val), y_top, y_bot))
        curve = x_crisp if crisp else x_smooth
        return (float(curve[yi - y_top]), float(yi))

    # 1. Pronasale (nasal tip)
    y_pronasale = int(ys[prn_slice.start + int(np.argmax(proj_crisp[prn_slice]))])
    p_pronasale = pt_on_curve(y_pronasale, crisp=True)

    # 2. Glabella & Superior Forehead
    glab_slice = slice(max(0, glab_y0 - y_top), min(len(ys), glab_y1 - y_top + 1))
    y_glabella = (
        int(ys[glab_slice.start + int(np.argmax(proj_smooth[glab_slice]))])
        if glab_slice.stop > glab_slice.start
        else glab_y0
    )
    p_glabella = pt_on_curve(y_glabella, crisp=False)
    y_forehead_sup = max(y_top + int(0.05 * face_h), int(y_glabella - 0.11 * face_h))

    # 3. Nasion (radix): deepest posterior concavity behind Glabella -> Pronasale chord
    nas_y0 = min(y_pronasale - 8, y_glabella + 4)
    nas_y1 = max(nas_y0 + 4, int(y_glabella + 0.60 * (y_pronasale - y_glabella)))
    p_gl_arr = np.array(p_glabella)
    p_pr_arr = np.array(p_pronasale)
    gp_chord = p_pr_arr - p_gl_arr
    gp_len = max(1e-6, float(np.linalg.norm(gp_chord)))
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

    # 4. Mid-Dorsum along straight nasal bridge (58% toward pronasale)
    y_dorsum = int(round(y_nasion + 0.58 * (y_pronasale - y_nasion)))

    # 5. Upper & Lower Lip apices + Stomion + Subnasale + Columella
    if ulip_mask.sum() > 15 and llip_mask.sum() > 15:
        uy = np.argwhere(ulip_mask)[:, 0]
        ly = np.argwhere(llip_mask)[:, 0]
        ul_sl = slice(
            max(0, int(np.percentile(uy, 12)) - y_top),
            min(len(ys), int(np.percentile(uy, 85)) - y_top + 1),
        )
        y_lab_sup = (
            int(ys[ul_sl.start + int(np.argmax(proj_crisp[ul_sl]))])
            if ul_sl.stop > ul_sl.start
            else int(np.median(uy))
        )
        y_lab_sup = int(np.clip(y_lab_sup, y_pronasale + 6, y_bot - 10))
        y_stomion = int(
            np.clip(
                round(0.5 * (np.percentile(uy, 92) + np.percentile(ly, 8))),
                y_lab_sup + 2,
                y_bot - 8,
            )
        )
        ll_sl = slice(
            max(0, int(np.percentile(ly, 12)) - y_top),
            min(len(ys), int(np.percentile(ly, 88)) - y_top + 1),
        )
        y_lab_inf = (
            int(ys[ll_sl.start + int(np.argmax(proj_crisp[ll_sl]))])
            if ll_sl.stop > ll_sl.start
            else int(np.median(ly))
        )
        y_lab_inf = int(np.clip(y_lab_inf, y_stomion + 2, y_bot - 6))
        y_llip_bot = int(np.percentile(ly, 92))
    else:
        y_lab_sup = int(y_pronasale + 0.13 * face_h)
        y_stomion = int(y_pronasale + 0.17 * face_h)
        y_lab_inf = int(y_pronasale + 0.21 * face_h)
        y_llip_bot = int(y_pronasale + 0.25 * face_h)

    p_ls = np.array(pt_on_curve(y_lab_sup, crisp=True))
    sn_y0 = min(y_bot - 8, y_pronasale + max(3, int(0.015 * face_h)))
    sn_y1 = max(sn_y0 + 3, min(y_bot - 6, y_lab_sup - max(3, int(0.012 * face_h))))
    chord_pl = p_ls - p_pr_arr
    chord_len = max(1e-6, float(np.linalg.norm(chord_pl)))
    sn_normal = (
        np.array([-chord_pl[1], chord_pl[0]]) / chord_len
        if facing_right
        else np.array([chord_pl[1], -chord_pl[0]]) / chord_len
    )
    best_sn_y = int(round(0.5 * (sn_y0 + sn_y1)))
    best_depth = -1e9
    for cy in range(sn_y0, sn_y1 + 1):
        pc = np.array(pt_on_curve(cy, crisp=True))
        depth = float(np.dot(pc - p_pr_arr, sn_normal))
        if depth > best_depth:
            best_depth = depth
            best_sn_y = cy
    y_subnasale = best_sn_y
    p_subnasale = pt_on_curve(y_subnasale, crisp=True)

    # Columella tangent point along straight underside of nose (45% from subnasale toward pronasale)
    columella_xy = pt_on_curve(0.45 * y_pronasale + 0.55 * y_subnasale, crisp=True)

    # 6. Supramentale (B-point concavity), Pogonion, and Menton (bounded strictly above neck!)
    sm_y0 = min(y_bot - 6, max(y_lab_inf + 3, y_llip_bot - 1))
    sm_y1 = min(y_bot - 4, int(y_lab_inf + 0.11 * face_h))
    sm_slice = slice(max(0, sm_y0 - y_top), min(len(ys), sm_y1 - y_top + 1))
    y_supramentale = (
        int(ys[sm_slice.start + int(np.argmin(proj_smooth[sm_slice]))])
        if sm_slice.stop > sm_slice.start
        else sm_y0
    )

    phil_side = max(12, y_lab_sup - y_subnasale)
    pog_y0 = min(y_bot - 3, int(y_supramentale + 3))
    pog_y1 = min(y_bot - 2, int(y_supramentale + max(2.2 * phil_side, 0.14 * face_h)))
    pog_slice = slice(
        max(0, pog_y0 - y_top), min(len(ys), max(pog_y0 - y_top + 1, pog_y1 - y_top + 1))
    )
    y_pogonion = (
        int(ys[pog_slice.start + int(np.argmax(proj_smooth[pog_slice]))])
        if pog_slice.stop > pog_slice.start
        else int(0.5 * (y_supramentale + pog_y1))
    )
    p_pogonion = pt_on_curve(y_pogonion, crisp=False)

    # Menton: lowest point of the anterior chin pad (never dropping down the neck!)
    me_max_y = min(y_bot, int(y_pogonion + max(0.95 * phil_side, 0.08 * face_h)))
    chin_band_x0 = int(p_pogonion[0] - (0.065 * face_h if facing_right else 0.015 * face_h))
    chin_band_x1 = int(p_pogonion[0] + (0.015 * face_h if facing_right else 0.065 * face_h))
    chin_band_x0 = max(0, chin_band_x0)
    chin_band_x1 = min(w, max(chin_band_x0 + 6, chin_band_x1))
    chin_yx = np.argwhere(
        ((seg == CLS_SKIN) & (~pad_corner))[int(y_pogonion) : me_max_y + 1, chin_band_x0:chin_band_x1]
    )
    if len(chin_yx) > 5:
        max_cy = int(np.max(chin_yx[:, 0]))
        xs_at_bot = chin_yx[chin_yx[:, 0] >= max_cy - 1, 1] + chin_band_x0
        menton_xy = (float(np.median(xs_at_bot)), float(int(y_pogonion) + max_cy))
    else:
        menton_xy = (
            p_pogonion[0] - sign * 0.032 * face_h,
            float(min(y_bot, int(y_pogonion + 0.045 * face_h))),
        )

    # 7. Strictly Anatomically-Bounded Ear / Tragus (Porion & Articulare) & Orbitale
    ear_anat = np.zeros_like(ear_raw)
    ey_lo = max(0, int(y_glabella - 0.08 * face_h))
    ey_hi = min(h, int(y_stomion + 0.06 * face_h))
    if facing_right:
        ex_hi = int(max(10, p_pronasale[0] - 0.34 * face_h))
        ear_anat[ey_lo:ey_hi, :ex_hi] = ear_raw[ey_lo:ey_hi, :ex_hi]
    else:
        ex_lo = int(min(w - 10, p_pronasale[0] + 0.34 * face_h))
        ear_anat[ey_lo:ey_hi, ex_lo:] = ear_raw[ey_lo:ey_hi, ex_lo:]

    if ear_anat.sum() >= 30:
        ear_yx = np.argwhere(ear_anat)
        porion_xy = (
            float(np.percentile(ear_yx[:, 1], 85 if facing_right else 15)),
            float(np.percentile(ear_yx[:, 0], 32)),
        )
        articulare_xy = (
            float(np.percentile(ear_yx[:, 1], 92 if facing_right else 8)),
            float(np.percentile(ear_yx[:, 0], 82)),
        )
    elif mp_lms is not None:
        tr_idx = 234 if facing_right else 454
        porion_xy = (float(mp_lms[tr_idx].x * w), float(mp_lms[tr_idx].y * h - 0.02 * face_h))
        articulare_xy = (float(mp_lms[tr_idx].x * w), float(mp_lms[tr_idx].y * h + 0.04 * face_h))
    else:
        p_na_xy = pt_on_curve(y_nasion, crisp=True)
        depth_est = max(0.36 * face_h, abs(p_pronasale[0] - p_na_xy[0]) * 3.8)
        porion_xy = (p_subnasale[0] - sign * depth_est, float(y_nasion + 0.55 * (y_pronasale - y_nasion)))
        articulare_xy = (porion_xy[0], float(y_pronasale + 0.30 * (y_subnasale - y_pronasale)))

    if eye_mask.sum() > 15:
        eye_yx = np.argwhere(eye_mask)
        orbitale_xy = (
            float(np.percentile(eye_yx[:, 1], 78 if facing_right else 22)),
            float(np.percentile(eye_yx[:, 0], 98) + 0.018 * face_h),
        )
    elif mp_lms is not None:
        e_idx = 145 if facing_right else 374
        orbitale_xy = (float(mp_lms[e_idx].x * w), float(mp_lms[e_idx].y * h + 0.015 * face_h))
    else:
        p_na_xy = pt_on_curve(y_nasion, crisp=True)
        orbitale_xy = (
            p_na_xy[0] - sign * 0.04 * face_h,
            float(y_nasion + 0.28 * (y_pronasale - y_nasion)),
        )

    # Frankfort Horizontal vectors
    fdx = orbitale_xy[0] - porion_xy[0]
    fdy = orbitale_xy[1] - porion_xy[1]
    flen = max(1e-6, math.hypot(fdx, fdy))
    fh_ant = (fdx / flen, fdy / flen)
    fh_dn = (-fh_ant[1] * sign, fh_ant[0] * sign)

    # 8. Gonion (Profile) inside strict anatomical posterior-ramus corridor
    p_art = np.array(articulare_xy)
    p_men = np.array(menton_xy)
    mand_depth = max(30.0, float(np.dot(p_men - p_art, fh_ant)))
    mand_drop = max(25.0, float(np.dot(p_men - p_art, fh_dn)))

    gray = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.GaussianBlur(np.hypot(gx, gy), (7, 7), 0)

    skin_clean = (seg == CLS_SKIN) & (~pad_corner)
    jaw_pts: list[np.ndarray] = []
    y_j0 = int(max(0, min(h - 2, round(p_art[1] + 4))))
    y_j1 = int(max(y_j0 + 4, min(h - 1, round(p_men[1] + 2))))
    x_a, x_m = int(round(p_art[0])), int(round(p_men[0]))
    x_lo = max(0, min(x_a, x_m) - int(0.03 * face_h))
    x_hi = min(w - 1, max(x_a, x_m))

    for cx in range(x_lo, x_hi + 1, 2):
        ys_col = np.where(skin_clean[y_j0 : y_j1 + 1, cx])[0]
        if len(ys_col) > 3:
            jaw_pts.append(np.array([float(cx), float(y_j0 + int(ys_col[-1]))]))
    for ry in range(y_j0, y_j1 + 1, 2):
        xs_row = np.where(skin_clean[ry, x_lo : x_hi + 1])[0]
        if len(xs_row) > 3:
            jaw_pts.append(
                np.array([float(x_lo + int(xs_row[0] if facing_right else xs_row[-1])), float(ry)])
            )

    for d_dn in np.linspace(0.22 * mand_drop, 0.80 * mand_drop, 18):
        for d_an in np.linspace(-0.04 * mand_depth, 0.26 * mand_depth, 14):
            cand = p_art + d_dn * np.array(fh_dn) + d_an * np.array(fh_ant)
            ix, iy = int(round(cand[0])), int(round(cand[1]))
            if 2 <= ix < w - 2 and 2 <= iy < h - 2:
                patch = seg[max(0, iy - 8) : min(h, iy + 9), max(0, ix - 8) : min(w, ix + 9)]
                if (patch == CLS_SKIN).any() and np.isin(patch, [CLS_NECK, CLS_HAIR, 0]).any():
                    jaw_pts.append(cand)

    chord_am = p_men - p_art
    am_len = max(1e-6, float(np.linalg.norm(chord_am)))
    normal_am = (
        np.array([-chord_am[1], chord_am[0]]) / am_len
        if facing_right
        else np.array([chord_am[1], -chord_am[0]]) / am_len
    )

    best_gon = p_art + 0.46 * mand_drop * np.array(fh_dn) + 0.10 * mand_depth * np.array(fh_ant)
    best_score = -1e9
    for jp in jaw_pts:
        d_an = float(np.dot(jp - p_art, fh_ant))
        d_dn = float(np.dot(jp - p_art, fh_dn))
        if not (-0.06 * mand_depth <= d_an <= 0.26 * mand_depth):
            continue
        if not (0.20 * mand_drop <= d_dn <= 0.64 * mand_drop):
            continue
        dist_corner = float(np.dot(jp - p_art, normal_am))
        if dist_corner <= 0.0:
            continue
        ix, iy = int(np.clip(jp[0], 1, w - 2)), int(np.clip(jp[1], 1, h - 2))
        score = dist_corner + 0.35 * float(gmag[iy, ix])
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
    add_pt(
        "labiale_superius_side",
        "Labiale Superius (Profile)",
        pt_on_curve(y_lab_sup, crisp=True),
        "lips_profile",
    )
    add_pt("stomion_side", "Stomion (Profile)", pt_on_curve(y_stomion), "lips_profile")
    add_pt(
        "labiale_inferius_side",
        "Labiale Inferius (Profile)",
        pt_on_curve(y_lab_inf, crisp=True),
        "lips_profile",
    )
    add_pt("supramentale_side", "Supramentale / B-Point", pt_on_curve(y_supramentale), "chin_profile")
    add_pt("pogonion_side", "Pogonion (Profile)", p_pogonion, "chin_profile")
    add_pt("menton_side", "Menton (Profile)", menton_xy, "jaw_profile")
    add_pt("gonion_side", "Gonion (Profile)", gonion_side_xy, "jaw_profile")
    add_pt("articulare_side", "Articulare / Ramus Top", articulare_xy, "jaw_profile")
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
