"""Deterministic Rule 1–5 auto-grader calibrated to source guide deviation tables & 3D/CIELAB signals."""

from __future__ import annotations

from cranio_calib.rubric import MetricSpec, RubricConfig, load_rubric
from cranio_calib.scoring import MetricRating
from cranio_calib.vision.schemas import VisionAnalysisResult


def _deviation_tier(
    val: float,
    ideal_lo: float,
    ideal_hi: float,
    dev_cutoffs: list[float],
    num_tiers: int,
    borderline_pad: float = 0.06,
) -> int:
    """
    Map a measurement against [ideal_lo, ideal_hi] using exact source-guide deviation cutoffs
    `[d_t2, d_t3, d_t4, d_t5, ...]`, honoring Rule 3 conservative borderline tie-breaking.
    """
    span = max(1e-6, ideal_hi - ideal_lo)
    pad = borderline_pad * span if ideal_lo > 0.0 else 0.0
    if (ideal_lo + pad) <= val <= (ideal_hi - pad):
        return 1
    if ideal_lo <= val <= ideal_hi:
        return min(2, num_tiers)

    dev = (ideal_lo - val) if val < ideal_lo else (val - ideal_hi)
    for tier_idx, cutoff in enumerate(dev_cutoffs, start=2):
        if dev <= cutoff:
            return min(num_tiers, tier_idx)
    return num_tiers


def _band_tier(
    val: float,
    ideal_lo: float,
    ideal_hi: float,
    step: float,
    num_tiers: int,
    borderline_pad: float = 0.08,
) -> int:
    cutoffs = [0.75 * step, 1.60 * step, 2.60 * step, 3.80 * step, 5.20 * step, 6.80 * step]
    return _deviation_tier(
        val, ideal_lo, ideal_hi, cutoffs[: max(1, num_tiers - 2)], num_tiers, borderline_pad
    )


def _upper_is_better_tier(val: float, thresholds: list[float]) -> int:
    """`thresholds` strictly descending; Rule 3: must strictly exceed threshold for better tier."""
    for idx, th in enumerate(thresholds, start=1):
        if val > th:
            return idx
    return len(thresholds) + 1


def _lower_is_better_tier(val: float, thresholds: list[float]) -> int:
    """`thresholds` strictly ascending; Rule 3: must be strictly below threshold for better tier."""
    for idx, th in enumerate(thresholds, start=1):
        if val < th:
            return idx
    return len(thresholds) + 1


# Published deviation cutoffs [T2_max_dev, T3_max_dev, T4_max_dev, T5_max_dev] from the source
# Frontal Facial Harmony Deviation Guide (Thread 3) & Definitive Facial Analysis Guide (Thread 1)
SOURCE_DEV_CUTOFFS_BY_KEY: dict[str, list[float]] = {
    "esr_pct": [0.60, 1.15, 1.70, 2.45],
    "fwhr": [0.075, 0.115, 0.155, 0.220],
    "facial_thirds_max_dev_pct": [1.4, 2.5, 3.7, 5.0],
    "jaw_frontal_angle_deg": [3.2, 5.8, 10.0, 15.5],
    "face_length_ratio": [0.050, 0.082, 0.110, 0.145],
    "jaw_width_pct": [2.8, 5.2, 7.6, 11.2],
    "chin_to_philtrum_ratio": [0.12, 0.26, 0.50, 0.90],
    "neck_width_pct": [3.5, 7.5, 12.0, 17.5],
    "mouth_to_nose_ratio": [0.045, 0.085, 0.125, 0.170],
    "midface_ratio": [0.025, 0.052, 0.085, 0.130],
    "eye_aspect_ratio": [0.16, 0.34, 0.52, 0.72],
    "eyebrow_tilt_deg": [2.4, 4.8, 7.5, 10.5],
    "bitemporal_width_pct": [3.0, 5.2, 8.2, 12.5],
    "lower_third_total_pct": [1.6, 3.0, 4.6, 6.5],
    "lower_third_sub_pct": [1.4, 2.7, 4.2, 6.0],
    "nose_to_bizygo_ratio": [0.013, 0.024, 0.036, 0.050],
    "medial_canthal_angle_deg": [3.8, 7.5, 11.5, 16.0],
    "chin_to_bigonial_pct": [2.4, 4.8, 7.5, 10.8],
    "bizygomatic_prominence_score": [2.2, 4.5, 7.0, 9.8],
    # Lateral profile cephalometric deviations (Farkas / Legan-Burstone / Powell-Humphreys)
    "nasofrontal_angle_deg": [5.0, 9.5, 14.5, 20.0],
    "gonial_angle_deg": [3.2, 6.5, 10.5, 15.0],
    "ramus_to_mandible_ratio": [0.055, 0.105, 0.155, 0.215],
    "brow_ridge_inclination_deg": [3.5, 7.0, 10.5, 14.5],
}


def auto_grade_from_vision(
    vision: VisionAnalysisResult,
    rubric: RubricConfig | None = None,
) -> dict[str, MetricRating]:
    """
    Deterministically evaluate all 96 metrics from VisionAnalysisResult, applying:
    - Exact source-guide geometric tiering (`cv_exact`, `locked_by_cv=True`) for landmark-measured metrics
    - Quantitative 3D-mesh + silhouette + CIELAB tiering (`cv_signal`) for angularity, dimorphism, skin & colouring
    - Rule 4 neutral fallback (`occluded_fallback`) when required views or regions are missing/occluded
    """
    cfg = rubric or load_rubric()
    meas = vision.measurements
    side_ok = vision.quality.side_detected and (vision.side_landmarks is not None)
    front_ok = vision.quality.front_detected and (vision.front_landmarks is not None)

    ratings: dict[str, MetricRating] = {}

    for m in cfg.metrics:
        neutral_t = m.neutral_fallback_tier(cfg.pillars[m.pillar].neutral_tier)

        # Check view availability first (Rule 4)
        if not front_ok or (m.required_view == "side" and not side_ok):
            view_msg = (
                "side profile missing/unverified"
                if m.required_view == "side"
                else "frontal face unverified"
            )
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
                    f"[OCCLUDED/UNVERIFIED] ({view_msg}); assigned population-average "
                    f"neutral Tier {neutral_t} per Rule 4."
                ),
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
                        f"({(mv.notes if mv is not None else '') or 'unverified'}); assigned neutral Tier {neutral_t}."
                    ),
                )
                continue

            tier, note = _grade_measured_metric(m, mv.value, mv.display, vision, side_ok=side_ok)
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

        # Colorimetric, 3D-depth, and soft-tissue contour metrics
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


def _effective_skeletal_jaw_width(raw_jaw_pct: float, vision: VisionAnalysisResult) -> float:
    """
    Discount apparent soft-tissue lower-face width when high obtuse Jaw Frontal Angle (>95°)
    and convex buccal fullness indicate soft-tissue jowl/cheek fat rather than bony gonial flare.
    """
    jfa_mv = vision.measurements.get("jaw_frontal_angle_deg")
    jfa = jfa_mv.value if (jfa_mv and jfa_mv.value is not None) else 90.0
    subm = vision.colorimetry.submalar_concavity_3d_pct
    bloat_deg = max(0.0, jfa - 94.5)
    fat_penalty = 0.42 * bloat_deg + 0.35 * max(0.0, -9.5 - subm)
    return raw_jaw_pct - fat_penalty


def _grade_measured_metric(
    m: MetricSpec,
    val: float,
    display: str,
    vision: VisionAnalysisResult,
    side_ok: bool,
) -> tuple[int, str]:
    n = m.num_tiers
    key = m.measurement_key or ""

    # Asymmetric source-guide tables (Thread 3 exact tier definitions!)
    if key == "cheekbone_setness_pct" and m.pillar == "HARM":
        # Thread 3 exact Cheekbone High Setness table: ≥81% T1, 76-80% T2, 70-75% T3, 66-69% T4, 60-65% T5, <60% T6
        lo_t1 = m.ideal_range[0] if m.ideal_range else 81.0
        tier = _upper_is_better_tier(val, [lo_t1, 75.0, 69.5, 65.0, 59.0][: n - 1])
        return (
            tier,
            f"[CV-EXACT] Measured {display} vs source cheekbone setness tiers (≥{lo_t1:g}% T1, 75–80% T2).",
        )

    if key == "eye_to_eyebrow_ratio" and m.pillar == "HARM":
        # Thread 3 exact Male Eyebrow Setness table: <0.66 T1, 0.66-0.95 T2, 0.96-1.20 T3, 1.21-1.50 T4, 1.51-1.80 T5, >1.80 T6
        hi_t1 = m.ideal_range[1] if m.ideal_range else 0.66
        tier = _lower_is_better_tier(val, [hi_t1, 0.95, 1.20, 1.50, 1.80][: n - 1])
        return (
            tier,
            f"[CV-EXACT] Measured {display} vs source male eyebrow setness tiers (<{hi_t1:g}× T1).",
        )

    if key == "lateral_canthal_tilt_deg" and m.pillar == "HARM":
        # Thread 3 + Thread 1 Male Canthal Tilt: +6..+8° T1, +4.2..+5.99° / +8.01..+9.5° T2, +2.1..+4.19° T3, 0..+2.09° T4, -2..0° T5, <-2° T6
        lo, hi = m.ideal_range if m.ideal_range else (6.0, 8.0)
        if lo <= val <= hi:
            tier = 1
        elif (lo - 1.8) <= val <= (hi + 1.5):
            tier = 2
        elif (lo - 3.9) <= val <= (hi + 3.5):
            tier = 3
        elif 0.0 <= val <= (hi + 5.5):
            tier = 4
        elif -2.0 <= val < 0.0:
            tier = 5
        else:
            tier = 6
        return (
            min(n, tier),
            f"[CV-EXACT] Measured {display} vs ideal +{lo:g}° to +{hi:g}° ({m.ideal_anchor}).",
        )

    if key == "eye_aspect_ratio" and m.pillar == "HARM":
        # Account for vertical scleral rounding when inferior sclera show exposes excessive vertical eye aperture
        ss_mv = vision.measurements.get("sclera_show_ratio")
        ss_v = max(0.0, ss_mv.value) if (ss_mv and ss_mv.value is not None) else 0.0
        eff_ear = val - 3.2 * ss_v
        lo, hi = m.ideal_range if m.ideal_range else (3.0, 3.7)
        tier = _deviation_tier(
            eff_ear, lo, hi, SOURCE_DEV_CUTOFFS_BY_KEY["eye_aspect_ratio"], num_tiers=n
        )
        return (
            tier,
            f"[CV-EXACT] Measured {display} vs ideal {lo:g}–{hi:g}× ({m.ideal_anchor}).",
        )

    if key == "jaw_width_pct" and m.pillar == "HARM":
        eff_jw = _effective_skeletal_jaw_width(val, vision)
        lo, hi = m.ideal_range if m.ideal_range else (87.5, 91.5)
        tier = _deviation_tier(
            eff_jw, lo, hi, SOURCE_DEV_CUTOFFS_BY_KEY["jaw_width_pct"], num_tiers=n
        )
        return (
            tier,
            f"[CV-EXACT] Measured {display} (skeletal-adjusted {eff_jw:.1f}%) vs ideal {lo:g}–{hi:g}%.",
        )

    # All other HARM metrics with explicit ideal_range in YAML config
    if m.ideal_range is not None:
        lo, hi = m.ideal_range
        cutoffs = SOURCE_DEV_CUTOFFS_BY_KEY.get(key)
        if cutoffs is not None:
            tier = _deviation_tier(val, lo, hi, cutoffs, num_tiers=n)
        else:
            step = max(0.05, 0.45 * (hi - lo))
            tier = _band_tier(val, lo, hi, step=step, num_tiers=n)
        return (
            tier,
            f"[CV-EXACT] Measured {display} vs ideal {lo:g}–{hi:g}{m.unit or ''} ({m.ideal_anchor}).",
        )

    # MISC, DIMO & ANGU geometric metrics
    if key == "pfl_mm":
        tier = _upper_is_better_tier(val, [26.8, 26.0, 25.2, 24.3, 23.4, 22.4, 21.4][: n - 1])
    elif key == "sclera_show_ratio":
        tier = _lower_is_better_tier(val, [0.008, 0.022, 0.038, 0.055, 0.075, 0.098, 0.125][: n - 1])
    elif key == "upper_eyelid_exposure_ratio":
        tier = _lower_is_better_tier(val, [0.24, 0.48, 0.72, 0.96, 1.22, 1.48, 1.75][: n - 1])
    elif key == "lateral_eyelid_exposure_ratio":
        tier = _lower_is_better_tier(val, [0.68, 1.22, 1.50, 1.78, 2.05, 2.35][: n - 1])
    elif key == "lower_lid_curvature":
        tier = _lower_is_better_tier(val, [0.30, 0.36, 0.41, 0.46, 0.53, 0.60, 0.68][: n - 1])
    elif key == "eyebrow_extension_ratio":
        # Requires BOTH horizontal extension past lateral canthus AND rich dark brow density (brow_contrast_delta_L)
        b_dens = (vision.colorimetry.brow_contrast_delta_L - 34.0) * 0.012
        b_set_pen = max(0.0, ((vision.measurements.get("eye_to_eyebrow_ratio").value or 0.7) - 0.85) * 0.25) if vision.measurements.get("eye_to_eyebrow_ratio") else 0.0
        b_score = val + b_dens - b_set_pen
        tier = _upper_is_better_tier(b_score, [0.52, 0.38, 0.25, 0.14, 0.03, -0.08, -0.20][: n - 1])
    elif key == "scleral_triangle_balance":
        tier = _upper_is_better_tier(val, [0.80, 0.66, 0.56, 0.47, 0.38, 0.30, 0.22][: n - 1])
    elif key == "medial_canthal_angle_deg":
        tier = _band_tier(val, 25.0, 37.5, step=5.2, num_tiers=n)
    elif key == "jaw_width_pct":
        eff_jw = _effective_skeletal_jaw_width(val, vision)
        # Also penalize if side profile reveals steep obtuse gonial angle (>125°)
        ga_mv = vision.measurements.get("gonial_angle_deg")
        if side_ok and ga_mv and ga_mv.value is not None and ga_mv.value > 124.0:
            eff_jw -= 0.40 * (ga_mv.value - 124.0)
        if m.pillar == "DIMO":
            tier = _upper_is_better_tier(eff_jw, [89.5, 85.5, 80.5, 76.0][: n - 1])
        else:
            tier = _upper_is_better_tier(eff_jw, [89.5, 86.0, 81.0, 77.0, 73.0, 69.0][: n - 1])
    elif key == "chin_squareness_ratio":
        # Combine frontal chin flatness/width with side pogonion projection if available
        eff_sq = val
        pg_mv = vision.measurements.get("pogonion_offset_mm")
        if side_ok and pg_mv and pg_mv.value is not None and pg_mv.value < -3.0:
            eff_sq += 0.035 * (pg_mv.value + 3.0)
        if m.pillar == "DIMO":
            tier = _upper_is_better_tier(eff_sq, [2.85, 2.55, 2.22, 1.80][: n - 1])
        else:
            tier = _upper_is_better_tier(eff_sq, [2.88, 2.62, 2.38, 2.05, 1.80, 1.55][: n - 1])
    elif key == "chin_to_mouth_width_ratio":
        tier = _band_tier(val, 0.88, 1.06, step=0.085, num_tiers=n)
    elif key == "ramus_to_mandible_ratio":
        tier = _deviation_tier(val, 0.65, 0.76, [0.05, 0.09, 0.13, 0.18, 0.24], num_tiers=n)
    elif key == "pogonion_offset_mm":
        tier = _deviation_tier(val, -2.0, 5.5, [3.8, 7.8, 12.5, 17.5, 23.0], num_tiers=n)
    elif key == "gonial_angle_deg":
        tier = _deviation_tier(val, 115.0, 122.0, [4.5, 9.0, 13.5, 18.0], num_tiers=n)
    elif key == "mouth_to_nose_ratio":
        tier = _deviation_tier(val, 1.44, 1.62, [0.06, 0.11, 0.16, 0.22, 0.29], num_tiers=n)
    elif key == "philtrum_mm":
        tier = _deviation_tier(val, 11.0, 13.8, [1.1, 2.2, 3.4, 4.8, 6.2], num_tiers=n)
    elif key == "lip_upper_to_lower_ratio":
        # MISC Lip fullness evaluates overall vermilion volume (% of lower third) + balanced U:L ratio!
        lt_mv = vision.measurements.get("lip_height_to_lower_third_pct")
        lt_v = lt_mv.value if (lt_mv and lt_mv.value is not None) else 26.0
        vol_tier = _deviation_tier(lt_v, 28.5, 34.5, [2.2, 4.2, 6.5, 9.0, 12.0], num_tiers=n)
        rat_tier = _deviation_tier(val, 1.18, 1.55, [0.15, 0.30, 0.48, 0.68, 0.90], num_tiers=n)
        tier = min(n, max(vol_tier, rat_tier))
    elif key == "lip_height_to_lower_third_pct":
        # CRITICAL POLARITY WARNING in DIMO: thinner-to-moderate taut masculine lips score higher in DIMO!
        tier = _deviation_tier(val, 19.0, 26.0, [2.8, 5.8, 9.5], num_tiers=n)
    elif key == "commissure_tilt_deg":
        tier = _deviation_tier(val, 0.2, 5.2, [2.2, 4.5, 7.2], num_tiers=n)
    elif key == "cupids_bow_depth_mm":
        tier = _upper_is_better_tier(val, [1.55, 1.20, 0.85, 0.50][: n - 1])
    elif key == "lip_gap_mm":
        tier = _lower_is_better_tier(val, [0.45, 1.0, 1.9, 3.2][: n - 1])
    elif key == "nose_to_bizygo_ratio":
        tier = _deviation_tier(val, 0.192, 0.222, [0.012, 0.024, 0.036, 0.050, 0.065], num_tiers=n)
    elif key == "nasolabial_angle_deg":
        # Farkas & source male ideal supported nasal tip: 92–105°
        tier = _deviation_tier(val, 92.0, 105.0, [4.5, 8.5, 13.0, 18.0, 24.0], num_tiers=n)
    elif key == "alar_to_intercanthal_ratio":
        tier = _deviation_tier(val, 0.92, 1.05, [0.06, 0.12, 0.19], num_tiers=n)
    elif key == "dorsum_deviation_mm":
        tier = _lower_is_better_tier(val, [1.55, 2.30, 3.20, 4.40][: n - 1])
    elif key == "radix_step_mm":
        tier = _deviation_tier(val, 3.2, 6.8, [1.2, 2.3, 3.5, 4.8, 6.2], num_tiers=n)
    elif key == "ear_protrusion_ratio":
        tier = _deviation_tier(val, 1.8, 7.2, [2.2, 4.2, 6.5, 9.0, 12.0, 15.5], num_tiers=n)
    elif key == "bilateral_symmetry_pct":
        tier = _upper_is_better_tier(val, [96.0, 94.6, 93.0, 91.2, 89.0, 86.2, 82.5][: n - 1])
    elif key == "facial_depth_ratio":
        tier = _upper_is_better_tier(val, [1.02, 0.92, 0.84, 0.77, 0.70, 0.63][: n - 1])
    elif key == "brow_ridge_inclination_deg":
        tier = _deviation_tier(val, 15.0, 24.0, [3.2, 6.5, 10.5], num_tiers=n)
    elif key == "jaw_frontal_angle_deg":
        # DIMO Ramus length (front): vertically tall ramus creates square ~86–92° jaw frontal convergence
        tier = _deviation_tier(val, 85.0, 91.5, [3.5, 7.5, 12.5], num_tiers=n)
    elif key == "bitemporal_width_pct":
        # DIMO Narrowing upper third
        tier = _deviation_tier(val, 82.0, 89.5, [3.0, 6.0, 9.5], num_tiers=n)
    elif key == "bizygomatic_prominence_score":
        tier = _upper_is_better_tier(val, [11.5, 9.0, 6.5, 4.0][: n - 1])
    else:
        tier = min(4, n)

    tag = "[CV-SIGNAL]" if (m.required_view == "both" and not side_ok) else "[CV-EXACT]"
    return tier, f"{tag} Measured {display} against ideal anchor ({m.ideal_anchor})."


def _grade_signal_or_morph_metric(
    m: MetricSpec, vision: VisionAnalysisResult, neutral_t: int, side_ok: bool
) -> tuple[int, str, bool, str]:
    col = vision.colorimetry
    meas = vision.measurements
    mid = m.id
    n = m.num_tiers

    # Helper lookups for geometric context that disambiguates soft-tissue fat vs skeletal angularity
    jfa_mv = meas.get("jaw_frontal_angle_deg")
    jfa = jfa_mv.value if (jfa_mv and jfa_mv.value is not None) else 92.0
    ga_mv = meas.get("gonial_angle_deg")
    ga = ga_mv.value if (side_ok and ga_mv and ga_mv.value is not None) else None
    r2m_mv = meas.get("ramus_to_mandible_ratio")
    r2m = r2m_mv.value if (side_ok and r2m_mv and r2m_mv.value is not None) else None
    cset_mv = meas.get("cheekbone_setness_pct")
    cset = cset_mv.value if (cset_mv and cset_mv.value is not None) else 72.0
    e2b_mv = meas.get("eye_to_eyebrow_ratio")
    e2b = e2b_mv.value if (e2b_mv and e2b_mv.value is not None) else 0.85
    sq_mv = meas.get("chin_squareness_ratio")
    chin_sq = sq_mv.value if (sq_mv and sq_mv.value is not None) else 2.35
    n2b_mv = meas.get("nose_to_bizygo_ratio")
    n2b = n2b_mv.value if (n2b_mv and n2b_mv.value is not None) else 0.22

    # ==================== 1A. SKIN CIELAB & TEXTURE ====================
    # Rule 3 Anti-Inflation Guard: on low-resolution / blurred thumbnails (native iris < 17 px or washed-out
    # micro-contrast), sub-millimeter acne papules, pores, and pitted scars cannot be verified as Tier 1!
    iris_px = vision.quality.iris_diameter_px or 22.0
    low_res_floor = 3 if (iris_px < 17.5 or col.lash_contrast_delta_L < 34.0) else 1

    if mid == "misc_1a_skin_clearness":
        blem_idx = col.blemish_outlier_pct + 0.32 * max(0.0, col.skin_a_std - 1.55)
        t = _lower_is_better_tier(blem_idx, [0.18, 0.50, 0.95, 1.65, 2.60, 4.00, 6.00])
        return max(low_res_floor, t), "cv_signal", False, f"[CV-CIELAB] Erythema/blemish index = {blem_idx:.2f}%."
    if mid == "misc_1a_hyperpigmentation":
        chroma_het = col.skin_a_std + 0.30 * max(0.0, col.skin_L_std - 4.2)
        t = _lower_is_better_tier(chroma_het, [1.65, 2.15, 2.70, 3.35, 4.15, 5.10, 6.30])
        return (
            max(min(2, low_res_floor), t),
            "cv_signal",
            False,
            f"[CV-CIELAB] Illumination-normalized chromatic uniformity std(a*) = {col.skin_a_std:.2f}, std(L*) = {col.skin_L_std:.2f}.",
        )
    if mid == "misc_1a_moles":
        t = _lower_is_better_tier(col.mole_spot_count, [0.5, 1.5, 3.5, 9.5, 15.5, 23.5, 32.5])
        return (
            max(min(2, low_res_floor), t),
            "cv_signal",
            False,
            f"[CV-CIELAB] Localized dark dermal mole/spot count = {int(col.mole_spot_count)}.",
        )
    if mid == "misc_1a_skin_texture":
        t = _lower_is_better_tier(col.skin_laplacian_roughness, [1.15, 1.65, 2.25, 3.00, 3.90, 5.00, 6.40])
        return (
            max(low_res_floor, t),
            "cv_signal",
            False,
            f"[CV-CIELAB] Resolution-normalized dermal Laplacian roughness = {col.skin_laplacian_roughness:.2f}.",
        )
    if mid == "misc_1a_acne_scarring":
        scar_idx = col.skin_laplacian_roughness + 0.90 * col.blemish_outlier_pct + 0.25 * max(0.0, col.skin_L_std - 5.0)
        t = _lower_is_better_tier(scar_idx, [1.25, 1.80, 2.45, 3.25, 4.20, 5.40, 6.80])
        return (
            max(low_res_floor, t),
            "cv_signal",
            False,
            f"[CV-CIELAB] Pitted/rolling micro-relief irregularity index = {scar_idx:.2f}.",
        )
    if mid == "misc_1a_facial_folds_wrinkles":
        t = _lower_is_better_tier(col.nasolabial_fold_gradient, [17.2, 20.5, 24.5, 29.0, 34.0, 40.0, 47.0])
        return (
            max(min(2, low_res_floor), t),
            "cv_signal",
            False,
            f"[CV-CIELAB] Resolution-normalized midface/nasolabial fold gradient P82 = {col.nasolabial_fold_gradient:.1f}.",
        )

    # ==================== 1B & 1C. EYE & COLOURING SIGNALS ====================
    if mid == "misc_1b_eyelashes":
        t = _upper_is_better_tier(col.lash_contrast_delta_L, [62.0, 46.0, 36.0, 27.0, 19.0, 12.0])
        return t, "cv_signal", False, f"[CV-CIELAB] Upper lid margin lash contrast ΔL* = {col.lash_contrast_delta_L:.1f}."
    if mid == "misc_1c_eyelash_visibility":
        t = _upper_is_better_tier(col.lash_contrast_delta_L, [62.0, 44.0, 32.0, 20.0])
        return t, "cv_signal", False, f"[CV-CIELAB] Lash-to-skin luminance contrast ΔL* = {col.lash_contrast_delta_L:.1f}."
    if mid == "misc_1b_periorbital_darkening":
        t = _lower_is_better_tier(col.periorbital_delta_L, [2.8, 5.5, 9.5, 19.5, 25.0, 31.0, 38.0])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-CIELAB] Infraorbital darkening vs adjacent cheek Δ(L*,a*) = {col.periorbital_delta_L:.2f}.",
        )
    if mid == "misc_1b_under_eye_circles":
        t = _lower_is_better_tier(col.tear_trough_gradient, [9.5, 13.5, 17.0, 22.0, 27.5, 33.5, 40.0])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-CIELAB] Resolution-normalized tear-trough gradient P78 = {col.tear_trough_gradient:.1f}.",
        )
    if mid in ("misc_1b_eye_colour", "misc_1c_eye_colour_contrast"):
        # Sclera-white-balanced coolness index separates light blue/green/grey (T1) from hazel/amber (T2) and dark brown (T3)
        t = 1 if col.iris_coolness_index > 1.8 else (2 if col.iris_coolness_index > -5.5 else 3)
        return (
            t,
            "cv_signal",
            False,
            f"[CV-CIELAB] White-balanced iris coolness/lightness index = {col.iris_coolness_index:+.1f} (L*={col.iris_L:.1f}).",
        )
    if mid == "misc_1b_sclera_colour":
        t = _upper_is_better_tier(col.sclera_whiteness_index, [64.0, 52.0, 38.0])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-CIELAB] White-balanced scleral purity index = {col.sclera_whiteness_index:.1f} (L*={col.sclera_L:.1f}).",
        )
    if mid == "misc_1c_sclera_whiteness":
        t = _upper_is_better_tier(col.sclera_whiteness_index, [64.0, 48.0])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-CIELAB] White-balanced scleral purity index = {col.sclera_whiteness_index:.1f}.",
        )
    if mid == "misc_1b_unibrow":
        t = _lower_is_better_tier(col.glabellar_brow_fraction, [0.018, 0.045, 0.085, 0.14, 0.22, 0.32, 0.45])
        return t, "cv_signal", False, f"[CV-CIELAB] Glabellar inter-brow hair density = {col.glabellar_brow_fraction:.3f}."
    if mid == "misc_1c_skin_colour":
        t = _deviation_tier(col.skin_ita_deg, 12.0, 40.0, [9.0, 18.0, 28.0], num_tiers=n)
        return (
            t,
            "cv_signal",
            False,
            f"[CV-CIELAB] Skin L*={col.skin_L:.1f}, a*={col.skin_a:.1f}, b*={col.skin_b:.1f} (ITA={col.skin_ita_deg:.1f}°).",
        )
    if mid == "misc_1c_lip_colour":
        t = _deviation_tier(col.lip_delta_a, 9.2, 16.5, [2.8, 5.5, 8.5, 12.0], num_tiers=n)
        return t, "cv_signal", False, f"[CV-CIELAB] Vermilion redness contrast Δa* over skin = {col.lip_delta_a:+.1f}."
    if mid == "misc_1e_lip_health":
        t = _lower_is_better_tier(col.lip_smoothness_std, [4.8, 6.8, 9.0, 11.5, 14.5, 18.0])
        return t, "cv_signal", False, f"[CV-CIELAB] High-pass vermilion fissure std(L*) = {col.lip_smoothness_std:.2f}."
    if mid == "misc_1e_philtrum_ridges":
        cb_mv = meas.get("cupids_bow_depth_mm")
        cb_v = cb_mv.value if (cb_mv and cb_mv.value is not None) else 1.0
        t = _upper_is_better_tier(cb_v, [1.60, 1.25, 0.90, 0.55])
        return t, "cv_signal", False, f"[CV-CONTOUR] Superior philtral column / Cupid's bow relief = {cb_v:.2f} mm."
    if mid == "misc_1c_hair_colour":
        t = _lower_is_better_tier(col.hair_L, [26.0, 38.0, 52.0])
        return t, "cv_signal", False, f"[CV-CIELAB] Hair pigment lightness L* = {col.hair_L:.1f}."
    if mid == "misc_1c_eyebrow_colour":
        t = _upper_is_better_tier(col.brow_contrast_delta_L, [32.0, 22.0, 13.0])
        return t, "cv_signal", False, f"[CV-CIELAB] Brow-to-skin contrast ΔL* = {col.brow_contrast_delta_L:.1f}."
    if mid == "misc_1f_nostril_show":
        t = _lower_is_better_tier(col.nostril_dark_fraction, [0.018, 0.042, 0.075, 0.115, 0.165, 0.23])
        return t, "cv_signal", False, f"[CV-CIELAB] Anterior dark nostril exposure fraction = {col.nostril_dark_fraction:.3f}."
    if mid == "misc_1f_nose_bulbosity":
        # Tip bulbosity combines relative nasal base width + 3D submalar/midface refinement
        bulb_idx = (n2b - 0.195) * 100.0 - 0.12 * col.submalar_concavity_3d_pct
        t = _lower_is_better_tier(bulb_idx, [1.2, 2.1, 3.2, 4.4, 5.8, 7.5])
        return t, "cv_signal", False, f"[CV-CONTOUR] Nasal tip soft-tissue bulbosity index = {bulb_idx:.2f}."

    # ==================== SECTION 2: ANGU (3D + SILHOUETTE + DIRECTIONAL SHADING) ====================
    # Core lean-bone vs fat-bloat composite:
    # - submalar_concavity_3d_pct: -2.9 on 9+ models, -10.9 on avg 5.0, -14.2 on 2-3 faces!
    # - jfa_bloat: >92.5° penalizes obtuse soft-tissue jowl rounding!
    jfa_pen = max(0.0, jfa - 91.5) * 1.35 + max(0.0, 82.0 - jfa) * 0.65
    lean_core = (
        68.0
        + 2.45 * col.submalar_concavity_3d_pct
        + 0.75 * col.mandibular_border_contrast
        + 0.60 * col.cheek_ogee_gradient
        - jfa_pen
    )

    if mid == "angu_mandible_visibility_front":
        mv_idx = lean_core + 0.45 * col.mandibular_border_contrast - 0.35 * max(0.0, jfa - 90.0)
        t = _upper_is_better_tier(mv_idx, [78.5, 67.5, 57.5, 47.5, 37.5, 27.5])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-3D/CONTOUR] Frontal mandibular border definition index = {mv_idx:.1f} (border ΔL*={col.mandibular_border_contrast:.1f}, JFA={jfa:.1f}°).",
        )
    if mid == "angu_facial_3dness":
        d3_idx = (
            48.0
            + 2.1 * col.orbital_depth_3d_pct
            + 1.65 * col.submalar_concavity_3d_pct
            + 0.22 * (cset - 70.0)
        )
        t = _upper_is_better_tier(d3_idx, [82.0, 72.0, 62.0, 52.0, 42.0, 32.0])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-3D] Multi-planar 3D projection index = {d3_idx:.1f} (orbital depth={col.orbital_depth_3d_pct:.1f}%, sub-malar={col.submalar_concavity_3d_pct:.1f}%).",
        )
    if mid == "angu_gonion_sharpness":
        gs_idx = lean_core + 0.25 * col.gonial_corner_sharpness
        if ga is not None:
            # Steep/obtuse lateral gonial angle (>123°) softens bony gonial corner sharpness (e.g. Lorenzo 132.7° -> Tier 5!)
            gs_idx -= 2.85 * max(0.0, ga - 121.0) + 1.5 * max(0.0, 113.0 - ga)
        t = _upper_is_better_tier(gs_idx, [84.0, 73.0, 62.0, 51.0, 40.0, 29.0])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-3D/CONTOUR] Gonial corner sharpness index = {gs_idx:.1f}"
            + (f" (lateral gonial={ga:.1f}°)." if ga is not None else " (frontal estimate)."),
        )
    if mid == "angu_mandible_ramus_visibility":
        rv_idx = lean_core + 0.35 * col.mandibular_border_contrast
        if r2m is not None:
            rv_idx -= 95.0 * max(0.0, 0.65 - r2m)
        if ga is not None:
            rv_idx -= 1.15 * max(0.0, ga - 123.0)
        t = _upper_is_better_tier(rv_idx, [80.0, 69.5, 58.5, 48.0, 38.0, 28.0])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-3D/CONTOUR] Posterior ramus & jaw delineation index = {rv_idx:.1f}.",
        )
    if mid == "angu_ogee_curve":
        og_idx = (
            62.0
            + 2.35 * col.submalar_concavity_3d_pct
            + 0.85 * col.cheek_ogee_gradient
            + 0.35 * (cset - 72.0)
            - 0.6 * jfa_pen
        )
        t = _upper_is_better_tier(og_idx, [74.0, 64.0, 54.0, 44.0, 34.0, 24.0])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-3D/CONTOUR] Malar-to-submalar ogee S-curve index = {og_idx:.1f}.",
        )
    if mid == "angu_cheekbone_visibility":
        cv_idx = (
            66.0
            + 2.30 * col.submalar_concavity_3d_pct
            + 0.80 * col.cheek_ogee_gradient
            + 0.38 * (cset - 70.0)
            - 0.45 * jfa_pen
        )
        t = _upper_is_better_tier(cv_idx, [75.0, 63.0, 53.0, 43.0, 33.0, 23.0])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-3D/CONTOUR] Zygomatic prominence & sub-malar hollowing index = {cv_idx:.1f}.",
        )
    if mid == "angu_chin_angularity":
        ca_idx = 28.0 + 16.5 * chin_sq + 0.35 * (lean_core - 50.0)
        t = _upper_is_better_tier(ca_idx, [82.0, 73.0, 64.0, 55.0, 46.0, 37.0])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-3D/CONTOUR] Mental pad angularity & definition index = {ca_idx:.1f} (squareness={chin_sq:.2f}).",
        )
    if mid == "angu_lower_midface_fat":
        lf_idx = lean_core + 0.30 * col.cheek_silhouette_concavity_pct
        t = _upper_is_better_tier(lf_idx, [78.0, 68.0, 57.0, 46.5, 36.0, 26.0])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-3D/CONTOUR] Buccal/parotid leanness index = {lf_idx:.1f}.",
        )

    # ==================== SECTION 3: DIMO (3D ORBITAL & ANDROGENIC SIGNALS) ====================
    if mid == "dimo_eye_depth":
        # Combines 3D pose-invariant supraorbital-to-cornea depth (13.9% on 9+ vs 8.6% on 2-3!) + low medial brow setness
        ed_score = col.orbital_depth_3d_pct - 2.2 * max(0.0, e2b - 0.65)
        t = _upper_is_better_tier(ed_score, [15.4, 12.6, 10.3, 8.2])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-3D] Pose-normalized supraorbital eye depth = {col.orbital_depth_3d_pct:.2f}% of bizygomatic (brow setness={e2b:.2f}×).",
        )
    if mid == "dimo_buccal_fat_size":
        bf_idx = lean_core + 0.30 * col.cheek_silhouette_concavity_pct
        t = _upper_is_better_tier(bf_idx, [77.0, 67.5, 56.0, 43.0])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-3D/CONTOUR] Sub-malar buccal fat leanness index = {bf_idx:.1f}.",
        )
    if mid == "dimo_rough_skin_texture":
        # Opposite polarity to MISC: coarser mature male dermis scores higher in DIMO; smooth neotenous skin = T4-T5
        t = _upper_is_better_tier(col.skin_laplacian_roughness, [3.20, 2.30, 1.60, 1.05])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-CIELAB] Resolution-normalized dermal grain index = {col.skin_laplacian_roughness:.2f} (DIMO masculine polarity).",
        )
    if mid == "dimo_facial_hair_development":
        t = _upper_is_better_tier(col.stubble_delta_L, [14.0, 9.0, 5.2, 2.8])
        return (
            t,
            "cv_signal",
            False,
            f"[CV-CIELAB] Lower-third terminal follicle/stubble shadow ΔL* = {col.stubble_delta_L:+.1f} vs midface.",
        )

    return (
        neutral_t,
        "cv_fallback",
        False,
        f"[CV-BASELINE] Assigned conservative population-average Tier {neutral_t}; refine with VLM or inspector.",
    )
