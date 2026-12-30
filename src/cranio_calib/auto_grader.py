"""Deterministic Rule 1–5 auto-grader mapping CV anthropometry & CIELAB signals to 96 tiers."""

from __future__ import annotations

from cranio_calib.rubric import MetricSpec, RubricConfig, load_rubric
from cranio_calib.scoring import MetricRating
from cranio_calib.vision.schemas import VisionAnalysisResult


def _band_tier(
    val: float,
    ideal_lo: float,
    ideal_hi: float,
    step: float,
    num_tiers: int,
    borderline_pad: float = 0.10,
) -> int:
    """
    Map a measurement with an ideal interval [ideal_lo, ideal_hi] to Tier 1..num_tiers,
    calibrated strictly to Rule 2 (population median = mix of T4/T5 in HARM) and
    Rule 3 (Conservative Borderline Tie-Breaking: never round upward into T1/T2).
    """
    span = max(1e-6, ideal_hi - ideal_lo)
    inner_margin = borderline_pad * span
    if (ideal_lo + inner_margin) <= val <= (ideal_hi - inner_margin):
        return 1
    if ideal_lo <= val <= ideal_hi:
        return min(2, num_tiers)

    dev = (ideal_lo - val) if val < ideal_lo else (val - ideal_hi)
    ratio = dev / max(1e-6, step)
    if ratio < 0.65:
        tier = 2
    elif ratio < 1.50:
        tier = 3
    elif ratio < 2.65:
        tier = 4
    elif ratio < 4.00:
        tier = 5
    else:
        tier = 6 + int((ratio - 4.00) / 1.5)
    return max(2, min(num_tiers, tier))


def _upper_is_better_tier(val: float, thresholds: list[float]) -> int:
    """
    `thresholds` has length (num_tiers - 1), strictly descending.
    Rule 3 conservative tie-breaking: must strictly exceed threshold to earn better tier.
    """
    for idx, th in enumerate(thresholds, start=1):
        if val > th:
            return idx
    return len(thresholds) + 1


def _lower_is_better_tier(val: float, thresholds: list[float]) -> int:
    """
    `thresholds` has length (num_tiers - 1), strictly ascending.
    Rule 3 conservative tie-breaking: must be strictly below threshold to earn better tier.
    """
    for idx, th in enumerate(thresholds, start=1):
        if val < th:
            return idx
    return len(thresholds) + 1


# Step widths outside [ideal_lo, ideal_hi] for 6-tier HARM metrics (calibrated so 50th-percentile male ~ T4/T5)
HARM_STEP_BY_KEY: dict[str, float] = {
    "jaw_width_pct": 2.8,
    "eye_to_eyebrow_ratio": 0.18,
    "brow_ridge_inclination_deg": 4.5,
    "facial_thirds_max_dev_pct": 1.4,
    "nasofrontal_angle_deg": 5.5,
    "neck_width_pct": 3.5,
    "lower_third_total_pct": 1.8,
    "fwhr": 0.075,
    "eye_aspect_ratio": 0.24,
    "gonial_angle_deg": 3.5,
    "ramus_to_mandible_ratio": 0.06,
    "chin_to_bigonial_pct": 2.8,
    "chin_to_philtrum_ratio": 0.20,
    "lateral_canthal_tilt_deg": 1.6,
    "mouth_to_nose_ratio": 0.09,
    "esr_pct": 1.15,
    "midface_ratio": 0.032,
    "jaw_frontal_angle_deg": 3.5,
    "cheekbone_setness_pct": 8.0,
    "face_length_ratio": 0.035,
    "bizygomatic_prominence_score": 2.5,
    "nose_to_bizygo_ratio": 0.018,
    "eyebrow_tilt_deg": 2.8,
    "medial_canthal_angle_deg": 4.5,
    "bitemporal_width_pct": 3.2,
    "lower_third_sub_pct": 1.6,
}


def auto_grade_from_vision(
    vision: VisionAnalysisResult,
    rubric: RubricConfig | None = None,
) -> dict[str, MetricRating]:
    """
    Deterministically evaluate all 96 metrics from VisionAnalysisResult, applying:
    - Exact geometric tiering (`cv_exact`, `locked_by_cv=True`) for landmark-measured metrics
    - Quantitative CIELAB/gradient tiering (`cv_signal`) for skin/colouring/shadow metrics
    - Rule 4 neutral fallback (`occluded_fallback`) when required views or regions are missing/occluded
    """
    cfg = rubric or load_rubric()
    meas = vision.measurements
    col = vision.colorimetry
    side_ok = vision.quality.side_detected and (vision.side_landmarks is not None)
    front_ok = vision.quality.front_detected and (vision.front_landmarks is not None)

    ratings: dict[str, MetricRating] = {}

    for m in cfg.metrics:
        neutral_t = m.neutral_fallback_tier(cfg.pillars[m.pillar].neutral_tier)

        # Check view availability first (Rule 4)
        if not front_ok or (m.required_view == "side" and not side_ok):
            view_msg = "side profile missing/unverified" if m.required_view == "side" else "frontal face unverified"
            ratings[m.id] = MetricRating(
                metric_id=m.id,
                name=m.name,
                pillar=m.pillar,
                subsection=m.subsection,
                tier=neutral_t,
                points=m.points_for_tier(neutral_t),
                max_tier=m.num_tiers,
                source="occluded_fallback",
                occluded=True,
                locked_by_cv=False,
                justification=f"[OCCLUDED/UNVERIFIED] ({view_msg}); assigned population-average neutral Tier {neutral_t} per Rule 4.",
            )
            continue

        # Check measurement-linked metrics
        if m.measurement_key:
            mv = meas.get(m.measurement_key)
            if mv is None or mv.occluded or mv.value is None:
                ratings[m.id] = MetricRating(
                    metric_id=m.id,
                    name=m.name,
                    pillar=m.pillar,
                    subsection=m.subsection,
                    tier=neutral_t,
                    points=m.points_for_tier(neutral_t),
                    max_tier=m.num_tiers,
                    source="occluded_fallback",
                    occluded=True,
                    locked_by_cv=False,
                    justification=(
                        f"[OCCLUDED/UNVERIFIED] Landmark region for {m.name} is occluded "
                        f"({mv.notes or 'unverified'}); assigned neutral Tier {neutral_t}."
                    ),
                )
                continue

            tier, note = _grade_measured_metric(m, mv.value, mv.display, side_ok=side_ok)
            is_partial_both = (m.required_view == "both") and (not side_ok)
            ratings[m.id] = MetricRating(
                metric_id=m.id,
                name=m.name,
                pillar=m.pillar,
                subsection=m.subsection,
                tier=tier,
                points=m.points_for_tier(tier),
                max_tier=m.num_tiers,
                source="cv_signal" if is_partial_both else "cv_exact",
                occluded=False,
                locked_by_cv=not is_partial_both,
                measured_value=mv.value,
                measured_display=mv.display,
                justification=note,
            )
            continue

        # Colorimetric & soft-tissue contour signal metrics
        tier, src, occ, note = _grade_signal_or_morph_metric(m, vision, neutral_t, side_ok=side_ok)
        ratings[m.id] = MetricRating(
            metric_id=m.id,
            name=m.name,
            pillar=m.pillar,
            subsection=m.subsection,
            tier=tier,
            points=m.points_for_tier(tier),
            max_tier=m.num_tiers,
            source=src,  # type: ignore[arg-type]
            occluded=occ,
            locked_by_cv=False,
            justification=note,
        )

    return ratings


def _grade_measured_metric(
    m: MetricSpec, val: float, display: str, side_ok: bool
) -> tuple[int, str]:
    n = m.num_tiers
    # HARM metrics (or any metric with explicit ideal_range in YAML config!)
    if m.ideal_range is not None:
        lo, hi = m.ideal_range
        step = HARM_STEP_BY_KEY.get(m.measurement_key or "", max(0.05, 0.45 * (hi - lo)))
        tier = _band_tier(val, lo, hi, step=step, num_tiers=n)
        return (
            tier,
            f"[CV-EXACT] Measured {display} vs ideal {lo:g}–{hi:g}{m.unit or ''} ({m.ideal_anchor}).",
        )

    key = m.measurement_key or ""
    # MISC & DIMO & ANGU geometric metrics
    if key == "pfl_mm":
        tier = _upper_is_better_tier(val, [27.4, 26.4, 25.4, 24.4, 23.4, 22.4, 21.4][: n - 1])
    elif key == "sclera_show_ratio":
        tier = _lower_is_better_tier(val, [-0.005, 0.012, 0.025, 0.040, 0.058, 0.078, 0.100][: n - 1])
    elif key == "upper_eyelid_exposure_ratio":
        tier = _band_tier(val, 0.32, 0.72, step=0.16, num_tiers=n)
    elif key == "lateral_eyelid_exposure_ratio":
        tier = _lower_is_better_tier(val, [0.55, 0.72, 0.88, 1.05, 1.22, 1.40][: n - 1])
    elif key == "lower_lid_curvature":
        tier = _band_tier(val, 0.26, 0.44, step=0.06, num_tiers=n)
    elif key == "eyebrow_extension_ratio":
        tier = _upper_is_better_tier(val, [0.16, 0.08, 0.01, -0.05, -0.12, -0.20, -0.28][: n - 1])
    elif key == "scleral_triangle_balance":
        tier = _upper_is_better_tier(val, [0.84, 0.74, 0.65, 0.56, 0.47, 0.38, 0.28][: n - 1])
    elif key == "medial_canthal_angle_deg":
        tier = _band_tier(val, 26.0, 36.0, step=4.8, num_tiers=n)
    elif key == "jaw_width_pct":
        if m.pillar == "DIMO":
            # Higher outward gonial flare = higher androgenic masculinity
            tier = _upper_is_better_tier(val, [91.0, 88.0, 84.5, 80.5][: n - 1])
        else:
            tier = _band_tier(val, 87.5, 92.0, step=2.6, num_tiers=n)
    elif key == "chin_squareness_ratio":
        tier = _upper_is_better_tier(val, [2.85, 2.55, 2.25, 1.95, 1.70, 1.45][: n - 1])
    elif key == "chin_to_mouth_width_ratio":
        tier = _band_tier(val, 0.86, 1.04, step=0.08, num_tiers=n)
    elif key == "ramus_to_mandible_ratio":
        tier = _band_tier(val, 0.65, 0.76, step=0.055, num_tiers=n)
    elif key == "pogonion_offset_mm":
        tier = _band_tier(val, 0.0, 6.0, step=3.0, num_tiers=n)
    elif key == "gonial_angle_deg":
        tier = _band_tier(val, 115.0, 121.0, step=3.5, num_tiers=n)
    elif key == "mouth_to_nose_ratio":
        tier = _band_tier(val, 1.45, 1.60, step=0.08, num_tiers=n)
    elif key == "philtrum_mm":
        tier = _band_tier(val, 11.0, 14.0, step=1.3, num_tiers=n)
    elif key == "lip_upper_to_lower_ratio":
        tier = _band_tier(val, 1.18, 1.42, step=0.14, num_tiers=n)
    elif key == "lip_height_to_lower_third_pct":
        # CRITICAL POLARITY WARNING in DIMO: thinner-to-moderate taut male lips score higher in DIMO!
        tier = _band_tier(val, 18.0, 24.5, step=3.8, num_tiers=n)
    elif key == "commissure_tilt_deg":
        tier = _band_tier(val, 0.2, 4.5, step=2.0, num_tiers=n)
    elif key == "cupids_bow_depth_mm":
        tier = _upper_is_better_tier(val, [1.35, 0.95, 0.60, 0.30][: n - 1])
    elif key == "lip_gap_mm":
        tier = _lower_is_better_tier(val, [0.5, 1.2, 2.2, 3.5][: n - 1])
    elif key == "nose_to_bizygo_ratio":
        tier = _band_tier(val, 0.19, 0.21, step=0.018, num_tiers=n)
    elif key == "nasolabial_angle_deg":
        tier = _band_tier(val, 95.0, 105.0, step=4.5, num_tiers=n)
    elif key == "alar_to_intercanthal_ratio":
        tier = _band_tier(val, 0.94, 1.06, step=0.07, num_tiers=n)
    elif key == "dorsum_deviation_mm":
        tier = _lower_is_better_tier(val, [0.7, 1.3, 2.0, 3.0][: n - 1])
    elif key == "radix_step_mm":
        tier = _band_tier(val, 3.5, 6.8, step=1.2, num_tiers=n)
    elif key == "ear_protrusion_ratio":
        tier = _band_tier(val, 1.8, 6.5, step=2.2, num_tiers=n)
    elif key == "bilateral_symmetry_pct":
        tier = _upper_is_better_tier(val, [98.2, 97.2, 96.0, 94.6, 93.0, 91.0, 88.5][: n - 1])
    elif key == "facial_depth_ratio":
        tier = _upper_is_better_tier(val, [0.84, 0.79, 0.74, 0.69, 0.64, 0.59][: n - 1])
    elif key == "brow_ridge_inclination_deg":
        tier = _band_tier(val, 15.0, 25.0, step=4.0, num_tiers=n)
    elif key == "jaw_frontal_angle_deg":
        tier = _band_tier(val, 86.5, 92.5, step=3.5, num_tiers=n)
    elif key == "bitemporal_width_pct":
        # DIMO Narrowing upper third: narrower temples relative to bizygomatic (83–89%) scores higher
        tier = _band_tier(val, 82.0, 88.5, step=3.2, num_tiers=n)
    elif key == "bizygomatic_prominence_score":
        tier = _upper_is_better_tier(val, [12.0, 9.5, 7.0, 4.5][: n - 1])
    else:
        tier = min(4, n)

    tag = "[CV-SIGNAL]" if (m.required_view == "both" and not side_ok) else "[CV-EXACT]"
    return tier, f"{tag} Measured {display} against ideal anchor ({m.ideal_anchor})."


def _grade_signal_or_morph_metric(
    m: MetricSpec, vision: VisionAnalysisResult, neutral_t: int, side_ok: bool
) -> tuple[int, str, bool, str]:
    col = vision.colorimetry
    mid = m.id
    n = m.num_tiers

    # 1A. Skin CIELAB & texture signals
    if mid == "misc_1a_skin_clearness":
        t = _lower_is_better_tier(col.blemish_outlier_pct, [0.35, 0.85, 1.6, 2.8, 4.2, 6.0, 8.5])
        return t, "cv_signal", False, f"[CV-CIELAB] Local erythema/blemish outlier area = {col.blemish_outlier_pct:.2f}%."
    if mid == "misc_1a_hyperpigmentation":
        t = _lower_is_better_tier(col.skin_a_std, [1.8, 2.4, 3.1, 3.9, 4.8, 5.8, 7.0])
        return t, "cv_signal", False, f"[CV-CIELAB] Chromatic skin uniformity std(a*) = {col.skin_a_std:.2f}, std(L*) = {col.skin_L_std:.2f}."
    if mid == "misc_1a_moles":
        t = _lower_is_better_tier(col.blemish_outlier_pct, [0.25, 0.6, 1.2, 2.0, 3.2, 4.8, 6.5])
        return max(2, t), "cv_signal", False, f"[CV-CIELAB] Localized pigment/spot outlier fraction = {col.blemish_outlier_pct:.2f}% (conservative Rule 3 cap)."
    if mid == "misc_1a_skin_texture":
        t = _lower_is_better_tier(col.skin_laplacian_roughness, [1.8, 2.6, 3.6, 4.8, 6.2, 7.8, 9.5])
        return max(2, t), "cv_signal", False, f"[CV-CIELAB] Micro-surface Laplacian roughness = {col.skin_laplacian_roughness:.2f} (lower is smoother in MISC)."
    if mid == "misc_1a_facial_folds_wrinkles":
        t = _lower_is_better_tier(col.nasolabial_fold_gradient, [10.0, 14.5, 19.0, 24.0, 29.0, 35.0, 42.0])
        return max(2, t), "cv_signal", False, f"[CV-CIELAB] Nasolabial/midface fold gradient P85 = {col.nasolabial_fold_gradient:.1f}."

    # 1B & 1C Eye / Colouring signals
    if mid == "misc_1b_eyelashes":
        t = _upper_is_better_tier(col.lash_contrast_delta_L, [48.0, 40.0, 32.0, 25.0, 18.0, 12.0])
        return max(2, t), "cv_signal", False, f"[CV-CIELAB] Upper lid margin lash contrast ΔL* = {col.lash_contrast_delta_L:.1f}."
    if mid == "misc_1c_eyelash_visibility":
        t = _upper_is_better_tier(col.lash_contrast_delta_L, [46.0, 36.0, 27.0, 18.0])
        return max(2, t), "cv_signal", False, f"[CV-CIELAB] Lash-to-skin luminance contrast ΔL* = {col.lash_contrast_delta_L:.1f}."
    if mid == "misc_1b_periorbital_darkening":
        t = _lower_is_better_tier(col.periorbital_delta_L, [1.8, 3.5, 5.5, 7.8, 10.5, 13.5, 17.0])
        return max(2, t), "cv_signal", False, f"[CV-CIELAB] Infraorbital darkening ΔL* below cheek baseline = {col.periorbital_delta_L:.2f}."
    if mid == "misc_1b_under_eye_circles":
        t = _lower_is_better_tier(col.tear_trough_gradient, [11.0, 15.5, 20.0, 25.0, 30.0, 36.0, 43.0])
        return max(2, t), "cv_signal", False, f"[CV-CIELAB] Tear-trough gradient P80 = {col.tear_trough_gradient:.1f}."
    if mid in ("misc_1b_eye_colour", "misc_1c_eye_colour_contrast"):
        # T1: light high-L/high-chroma iris; T2: medium hazel/amber; T3: dark brown
        score_light = col.iris_L + 0.6 * col.iris_chroma
        t = 1 if score_light > 54.0 else (2 if score_light > 41.0 else 3)
        return t, "cv_signal", False, f"[CV-CIELAB] Annular iris lightness L* = {col.iris_L:.1f}, chroma C* = {col.iris_chroma:.1f}."
    if mid == "misc_1b_sclera_colour":
        red_yellow = max(0.0, col.sclera_a) + 0.7 * max(0.0, col.sclera_b)
        t = _lower_is_better_tier(red_yellow, [6.5, 11.0, 16.5])
        return t, "cv_signal", False, f"[CV-CIELAB] Sclera L* = {col.sclera_L:.1f}, redness a* = {col.sclera_a:.1f}, yellowness b* = {col.sclera_b:.1f}."
    if mid == "misc_1c_sclera_whiteness":
        red_yellow = max(0.0, col.sclera_a) + 0.7 * max(0.0, col.sclera_b)
        t = _lower_is_better_tier(red_yellow, [7.5, 14.0])
        return t, "cv_signal", False, f"[CV-CIELAB] Sclera brightness L* = {col.sclera_L:.1f}, chromaticity (a*={col.sclera_a:.1f}, b*={col.sclera_b:.1f})."
    if mid == "misc_1b_unibrow":
        t = _lower_is_better_tier(col.glabellar_brow_fraction, [0.015, 0.04, 0.08, 0.14, 0.22, 0.32, 0.45])
        return t, "cv_signal", False, f"[CV-CIELAB] Glabellar inter-brow hair density fraction = {col.glabellar_brow_fraction:.3f}."
    if mid == "misc_1c_skin_colour":
        # Ideal anchor: warm golden/tanned Fitzpatrick II-IV (ITA ~ 15°..42°, warm b* >= 14)
        t = _band_tier(col.skin_ita_deg, 14.0, 42.0, step=10.0, num_tiers=n)
        return t, "cv_signal", False, f"[CV-CIELAB] Skin L*={col.skin_L:.1f}, a*={col.skin_a:.1f}, b*={col.skin_b:.1f} (ITA={col.skin_ita_deg:.1f}°)."
    if mid == "misc_1c_lip_colour":
        t = _band_tier(col.lip_delta_a, 8.5, 16.5, step=3.2, num_tiers=n)
        return t, "cv_signal", False, f"[CV-CIELAB] Vermilion redness contrast Δa* over skin = {col.lip_delta_a:+.1f}."
    if mid == "misc_1e_lip_health":
        t = _lower_is_better_tier(col.lip_smoothness_std, [7.5, 10.5, 13.5, 16.5, 20.0, 24.0])
        return max(2, t), "cv_signal", False, f"[CV-CIELAB] Vermilion luminance texture std(L*) = {col.lip_smoothness_std:.1f}."
    if mid == "misc_1c_hair_colour":
        t = _lower_is_better_tier(col.hair_L, [26.0, 38.0, 52.0])
        return t, "cv_signal", False, f"[CV-CIELAB] Hair pigment lightness L* = {col.hair_L:.1f} (lower L* = richer dark frame contrast)."
    if mid == "misc_1c_eyebrow_colour":
        t = _upper_is_better_tier(col.brow_contrast_delta_L, [32.0, 22.0, 13.0])
        return t, "cv_signal", False, f"[CV-CIELAB] Brow-to-skin luminance contrast ΔL* = {col.brow_contrast_delta_L:.1f}."
    if mid == "misc_1f_nostril_show":
        t = _lower_is_better_tier(col.nostril_dark_fraction, [0.025, 0.055, 0.090, 0.13, 0.18, 0.25])
        return max(2, t), "cv_signal", False, f"[CV-CIELAB] Anterior dark nostril exposure fraction = {col.nostril_dark_fraction:.3f}."

    # DIMO opposite-polarity skin texture & facial hair signals
    if mid == "dimo_rough_skin_texture":
        # Opposite polarity to MISC: coarser mature dermis scores higher in DIMO
        t = _upper_is_better_tier(col.skin_laplacian_roughness, [5.8, 4.2, 2.8, 1.7])
        return t, "cv_signal", False, f"[CV-CIELAB] Dermal grain Laplacian index = {col.skin_laplacian_roughness:.2f} (DIMO androgenic polarity)."
    if mid == "dimo_facial_hair_development":
        t = _upper_is_better_tier(col.stubble_delta_L, [14.0, 8.5, 4.0, 0.8])
        return t, "cv_signal", False, f"[CV-CIELAB] Lower-third follicle/stubble shadow ΔL* = {col.stubble_delta_L:+.1f} vs midface."

    # ANGU & soft-tissue shadow proxies (capped conservatively around population average T3–T5; refine via VLM/manual)
    if mid in ("angu_mandible_visibility_front", "angu_gonion_sharpness", "angu_mandible_ramus_visibility"):
        t = _upper_is_better_tier(col.lower_jaw_shadow_gradient, [28.0, 22.0, 16.5, 12.0, 8.5, 5.5])
        t = max(3, min(n, t))
        return (
            t,
            "cv_signal",
            False,
            f"[CV-CONTOUR] Inferior mandibular border gradient P85 = {col.lower_jaw_shadow_gradient:.1f} (soft-tissue estimate; refine with VLM/inspector).",
        )
    if mid in ("angu_ogee_curve", "angu_cheekbone_visibility", "angu_lower_midface_fat", "dimo_buccal_fat_size"):
        t = _upper_is_better_tier(col.cheek_ogee_gradient, [15.0, 12.0, 9.2, 6.8, 4.8, 3.2][: n - 1])
        t = max(3, min(n, t))
        return (
            t,
            "cv_signal",
            False,
            f"[CV-CONTOUR] Sub-zygomatic malar shadow gradient = {col.cheek_ogee_gradient:.1f} (soft-tissue estimate; refine with VLM/inspector).",
        )

    # Pure 3D/morphological traits not fully decidable from 2D landmarks alone -> conservative population baseline
    return (
        neutral_t,
        "cv_fallback",
        False,
        f"[CV-BASELINE] Assigned conservative population-average Tier {neutral_t}; use Local MLX VLM or Grounded Prompt Packet for morphological grading.",
    )
