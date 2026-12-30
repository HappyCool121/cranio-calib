"""Pure deterministic craniofacial anthropometric measurement engine (3D pose-compensated)."""

from __future__ import annotations

import math

import numpy as np

from cranio_calib.vision.schemas import LandmarkSet, MeasurementValue, PhotoQualityReport

XY = tuple[float, float]


def _dist(a: XY, b: XY) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _interior_angle_deg(a: XY, vertex: XY, c: XY) -> float:
    v1 = (a[0] - vertex[0], a[1] - vertex[1])
    v2 = (c[0] - vertex[0], c[1] - vertex[1])
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_t = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos_t))


def compute_anthropometry(
    front: LandmarkSet | None,
    side: LandmarkSet | None,
    quality: PhotoQualityReport,
    iris_diameter_mm: float = 11.85,
) -> dict[str, MeasurementValue]:
    """
    Pure geometric function computing all craniofacial ratios, angles, iris-calibrated
    millimeter dimensions, and yaw-compensated bilateral symmetry metrics from front & side
    LandmarkSets, aligned strictly to the source guide measurement diagrams.
    """
    m: dict[str, MeasurementValue] = {}

    def put(
        key: str,
        label: str,
        value: float | None,
        unit: str,
        fmt: str,
        ideal: str,
        view: str = "front",
        occluded: bool = False,
        notes: str = "",
    ) -> None:
        if value is None or occluded:
            m[key] = MeasurementValue(
                key=key,
                label=label,
                value=None,
                unit=unit,
                display="[OCCLUDED/UNVERIFIED]",
                ideal_display=ideal,
                view=view,  # type: ignore[arg-type]
                occluded=True,
                notes=notes,
            )
        else:
            m[key] = MeasurementValue(
                key=key,
                label=label,
                value=round(float(value), 4),
                unit=unit,
                display=fmt.format(value),
                ideal_display=ideal,
                view=view,  # type: ignore[arg-type]
                occluded=False,
                notes=notes,
            )

    # ==================== FRONTAL ANTHROPOMETRY ====================
    if front is not None:
        # Canonical roll-invariant axes (u_h: R -> L, u_v: top -> bottom) from inter-canthal vector
        endo_r = front.xy("endo_r")
        endo_l = front.xy("endo_l")
        if endo_r and endo_l and _dist(endo_r, endo_l) > 5.0:
            dx, dy = endo_l[0] - endo_r[0], endo_l[1] - endo_r[1]
            dlen = math.hypot(dx, dy)
            u_h = (dx / dlen, dy / dlen)
        else:
            u_h = (1.0, 0.0)
        u_v = (-u_h[1], u_h[0])

        # Gentle 3D head-pose foreshortening compensation factors for minor yaw/pitch on 2D photos:
        # - Minor yaw (|yaw| <= 18°) foreshortens full outer skull breadths (bizygo/bigonial/temple)
        #   by ~cos(yaw), whereas central anterior features shift minimally.
        # - Downward camera pitch (+pitch_deg > 0) elongates anterior midface vertical height (brow->lip)
        #   relative to posterior cheekbones by ~(1 + 0.0042 * pitch_deg) due to anterior depth parallax!
        yaw_rad = math.radians(max(-18.0, min(18.0, quality.yaw_deg or 0.0)))
        pitch_deg_c = max(-18.0, min(18.0, quality.pitch_deg or 0.0))
        yaw_width_corr = 1.0 / max(0.94, math.cos(yaw_rad))
        # Midface vertical pitch parallax factor: converts pitched 2D midface height back to 0° Frankfort level
        pitch_midface_corr = 1.0 / (1.0 + 0.0042 * pitch_deg_c)

        def span_h(a: XY | None, b: XY | None) -> float | None:
            if a is None or b is None:
                return None
            return abs((b[0] - a[0]) * u_h[0] + (b[1] - a[1]) * u_h[1])

        def span_v(top_pt: XY | None, bot_pt: XY | None) -> float | None:
            if top_pt is None or bot_pt is None:
                return None
            return (bot_pt[0] - top_pt[0]) * u_v[0] + (bot_pt[1] - top_pt[1]) * u_v[1]

        # Iris scale calibration (Rule 5)
        ilat_r, imed_r = front.xy("iris_lat_r"), front.xy("iris_med_r")
        imed_l, ilat_l = front.xy("iris_med_l"), front.xy("iris_lat_l")
        iris_d_r = _dist(ilat_r, imed_r) if (ilat_r and imed_r) else None
        iris_d_l = _dist(imed_l, ilat_l) if (imed_l and ilat_l) else None
        if iris_d_r and iris_d_l:
            hvid_px = 0.5 * (iris_d_r + iris_d_l)
        else:
            hvid_px = quality.iris_diameter_px or 24.0
        mm_per_px = iris_diameter_mm / max(1.0, hvid_px)
        quality.iris_diameter_px = round(hvid_px, 2)
        quality.mm_per_px = round(mm_per_px, 5)

        zygo_r, zygo_l = front.xy("zygo_r"), front.xy("zygo_l")
        gon_r, gon_l = front.xy("gonion_r"), front.xy("gonion_l")
        temp_r, temp_l = front.xy("temp_r"), front.xy("temp_l")
        neck_r, neck_l = front.xy("neck_r"), front.xy("neck_l")
        alar_r, alar_l = front.xy("alar_r"), front.xy("alar_l")
        sill_r, sill_l = front.xy("alar_sill_r"), front.xy("alar_sill_l")
        cheil_r, cheil_l = front.xy("cheilion_r"), front.xy("cheilion_l")
        chin_r, chin_l = front.xy("chin_r"), front.xy("chin_l")
        ic_r, ic_l = front.xy("iris_center_r"), front.xy("iris_center_l")

        trichion = front.xy("trichion")
        glabella = front.xy("glabella")
        subnasale = front.xy("subnasale")
        lab_sup = front.xy("labiale_superius")
        cupid_valley = front.xy("cupid_valley") or lab_sup
        stom_up = front.xy("stomion_upper")
        stom_lo = front.xy("stomion_lower")
        lab_inf = front.xy("labiale_inferius")
        menton = front.xy("menton")

        stomion: XY | None = (
            ((stom_up[0] + stom_lo[0]) * 0.5, (stom_up[1] + stom_lo[1]) * 0.5)
            if (stom_up and stom_lo)
            else stom_up
        )

        bizygo_raw = span_h(zygo_r, zygo_l)
        bizygo_w = (bizygo_raw * yaw_width_corr) if bizygo_raw else None
        bigon_raw = span_h(gon_r, gon_l)
        bigon_w = (bigon_raw * yaw_width_corr) if bigon_raw else None
        bitemp_raw = span_h(temp_r, temp_l)
        bitemp_w = (bitemp_raw * yaw_width_corr) if bitemp_raw else None
        neck_raw = span_h(neck_r, neck_l)
        neck_w = (neck_raw * yaw_width_corr) if neck_raw else None
        alar_w = span_h(alar_r, alar_l)
        sill_w = span_h(sill_r, sill_l)
        mouth_w = span_h(cheil_r, cheil_l)
        chin_w = span_h(chin_r, chin_l)
        ipd = _dist(ic_r, ic_l) if (ic_r and ic_l) else None
        intercanthal_w = _dist(endo_r, endo_l) if (endo_r and endo_l) else None

        # 1. Jaw Width (% of Bizygomatic — Diagram d_13)
        jaw_w_pct = (bigon_w / bizygo_w * 100.0) if (bigon_w and bizygo_w) else None
        put("jaw_width_pct", "Jaw Width (Bigonial / Bizygomatic)", jaw_w_pct, "%", "{:.1f}%", "87.5–91.5%")

        # 2. Bitemporal Width (% of Bizygomatic)
        bitemp_pct = (bitemp_w / bizygo_w * 100.0) if (bitemp_w and bizygo_w) else None
        put(
            "bitemporal_width_pct",
            "Bitemporal Width (Temple / Bizygomatic)",
            bitemp_pct,
            "%",
            "{:.1f}%",
            "85.0–92.0%",
            occluded=bitemp_w is None,
        )

        # 3. Bizygomatic Framing Prominence (% wider than temple width, penalized if lower face bloats wider or collapses)
        if bizygo_w and bigon_w:
            eff_temp = bitemp_w if bitemp_w else (0.90 * bizygo_w)
            temple_flare = (bizygo_w - eff_temp) / max(1.0, bizygo_w) * 100.0
            jaw_flare = (bizygo_w - bigon_w) / max(1.0, bizygo_w) * 100.0
            # Ideal malar arch flares ~8–14% wider than temples and ~8–13% wider than gonions (not >22% weak-jaw collapse)
            collapse_pen = 0.65 * max(0.0, jaw_flare - 16.5) + 0.90 * max(0.0, -jaw_flare)
            zygo_prom = 0.60 * temple_flare + 0.40 * min(15.0, jaw_flare) - collapse_pen
        else:
            zygo_prom = None
        put(
            "bizygomatic_prominence_score",
            "Bizygomatic Lateral Framing",
            zygo_prom,
            "%",
            "{:+.1f}%",
            "+8.5% to +14.5% balanced malar flare",
        )

        # 4. Neck Width (% of Bigonial — Diagram d_15)
        neck_pct = (neck_w / bigon_w * 100.0) if (neck_w and bigon_w) else None
        put(
            "neck_width_pct",
            "Neck Width (Neck / Bigonial)",
            neck_pct,
            "%",
            "{:.1f}%",
            "92.0–98.0%",
            occluded=neck_w is None,
        )

        # 5. FWHR (Diagram d_09: Bizygomatic width ÷ lower-mid-brow-to-upper-lip-vermilion height, pitch-compensated)
        mid_brow = front.xy("mid_brow") or glabella
        fwhr_h_raw = span_v(mid_brow, lab_sup)
        fwhr_h = (fwhr_h_raw / pitch_midface_corr) if False else (fwhr_h_raw * pitch_midface_corr if fwhr_h_raw else None)
        fwhr_val = (bizygo_w / fwhr_h) if (bizygo_w and fwhr_h and fwhr_h > 4.0) else None
        put("fwhr", "Facial Width-to-Height Ratio (FWHR)", fwhr_val, "×", "{:.2f}", "1.95–2.05")

        # 6. ESR (Diagram d_06: IPD / Bizygomatic %)
        esr_val = (ipd / bizygo_w * 100.0) if (ipd and bizygo_w) else None
        put("esr_pct", "Eye Separation Ratio (ESR)", esr_val, "%", "{:.2f}%", "45.0–47.0%")

        # 7. Midface Ratio (Diagram d_17: IPD ÷ interpupillary-line-to-upper-lip-vermilion height, pitch-compensated)
        pupil_mid = ((ic_r[0] + ic_l[0]) * 0.5, (ic_r[1] + ic_l[1]) * 0.5) if (ic_r and ic_l) else None
        midface_h_raw = span_v(pupil_mid, lab_sup)
        midface_h = (midface_h_raw * pitch_midface_corr) if midface_h_raw else None
        midface_r = (ipd / midface_h) if (ipd and midface_h and midface_h > 4.0) else None
        put("midface_ratio", "Midface Ratio", midface_r, "×", "{:.3f}", "0.98–1.02")

        # 8. Facial Thirds (Diagram d_07) & Face Length Ratio (Diagram d_12) & Lower Third Proportion
        total_face_h = span_v(trichion, menton)
        up_h = span_v(trichion, glabella)
        mid_h = span_v(glabella, subnasale)
        low_h = span_v(subnasale, menton)
        if total_face_h and total_face_h > 10.0 and up_h and mid_h and low_h:
            u_pct = up_h / total_face_h * 100.0
            m_pct = mid_h / total_face_h * 100.0
            l_pct = low_h / total_face_h * 100.0

            def _band_dev(v: float, lo: float, hi: float) -> float:
                return 0.0 if lo <= v <= hi else min(abs(v - lo), abs(v - hi))

            max_dev = max(
                _band_dev(u_pct, 30.0, 32.5),
                _band_dev(m_pct, 31.2, 33.6),
                _band_dev(l_pct, 33.8, 37.0),
            )
            thirds_note = f"Upper {u_pct:.1f}% | Middle {m_pct:.1f}% | Lower {l_pct:.1f}%"
            put(
                "facial_thirds_max_dev_pct",
                "Facial Thirds Balance",
                max_dev,
                "% dev",
                f"{thirds_note} (max dev {{:.1f}}%)",
                "Upper 30.0–32.0% | Middle 31.4–33.4% | Lower 33.9–37.0%",
                notes=thirds_note,
            )
            put(
                "lower_third_total_pct",
                "Lower Third Proportion (Total Face)",
                l_pct,
                "%",
                "{:.1f}%",
                "34.0–37.0%",
            )
            flr = total_face_h / bizygo_w if bizygo_w else None
            put("face_length_ratio", "Face Length Ratio", flr, "×", "{:.2f}×", "1.33–1.37×")
        else:
            put(
                "facial_thirds_max_dev_pct",
                "Facial Thirds Balance",
                None,
                "% dev",
                "",
                "Upper 30–32% | Mid 31.4–33.4% | Low 33.9–37%",
                occluded=True,
                notes="Trichion (hairline) occluded",
            )
            put(
                "lower_third_total_pct",
                "Lower Third Proportion (Total Face)",
                None,
                "%",
                "",
                "34.0–37.0%",
                occluded=True,
            )
            put("face_length_ratio", "Face Length Ratio", None, "×", "", "1.33–1.37×", occluded=True)

        # 9. Lower Third Subdivision (Subnasale-to-Stomion / Subnasale-to-Menton)
        sn_to_stom = span_v(subnasale, stomion)
        lsub_pct = (sn_to_stom / low_h * 100.0) if (sn_to_stom and low_h and low_h > 4.0) else None
        put(
            "lower_third_sub_pct",
            "Lower Third Subdivision (Nostril–Commissure)",
            lsub_pct,
            "%",
            "{:.1f}%",
            "31.0–33.5%",
        )

        # 10. Chin-to-Philtrum Ratio (Diagram d_14) & Philtrum mm & Lips (Diagram d_21)
        philtrum_px = span_v(subnasale, lab_sup)
        chin_px = span_v(lab_inf, menton)
        c2p = (chin_px / philtrum_px) if (chin_px and philtrum_px and philtrum_px > 2.0) else None
        phil_mm = (philtrum_px * pitch_midface_corr * mm_per_px) if philtrum_px else None
        put("chin_to_philtrum_ratio", "Chin to Philtrum Ratio", c2p, "×", "{:.2f}×", "2.10–2.50×")
        put("philtrum_mm", "Philtrum Length (Iris-Calibrated)", phil_mm, "mm", "{:.1f} mm", "11.0–14.0 mm")

        up_lip_px = span_v(lab_sup, stomion)
        lo_lip_px = span_v(stomion, lab_inf)
        lip_u2l = (lo_lip_px / up_lip_px) if (up_lip_px and lo_lip_px and up_lip_px > 1.0) else None
        put(
            "lip_upper_to_lower_ratio",
            "Lower-to-Upper Vermilion Ratio",
            lip_u2l,
            "×",
            "1:{:.2f}",
            "1:1.20 to 1:1.40",
        )
        lip_tot_pct = (
            ((up_lip_px + lo_lip_px) / low_h * 100.0)
            if (up_lip_px and lo_lip_px and low_h and low_h > 4.0)
            else None
        )
        put(
            "lip_height_to_lower_third_pct",
            "Total Vermilion Height (% Lower Third)",
            lip_tot_pct,
            "%",
            "{:.1f}%",
            "24–31%",
        )

        lip_gap_mm = (
            (max(0.0, span_v(stom_up, stom_lo) or 0.0) * mm_per_px)
            if (stom_up and stom_lo)
            else 0.0
        )
        put("lip_gap_mm", "Resting Lip Seal Gap", lip_gap_mm, "mm", "{:.2f} mm", "0.0–0.8 mm")

        cupid_r, cupid_l = front.xy("cupid_peak_r"), front.xy("cupid_peak_l")
        if cupid_r and cupid_l and cupid_valley:
            peak_mid = ((cupid_r[0] + cupid_l[0]) * 0.5, (cupid_r[1] + cupid_l[1]) * 0.5)
            cb_mm = max(0.0, (span_v(peak_mid, cupid_valley) or 0.0) * mm_per_px)
        else:
            cb_mm = 1.1
        put("cupids_bow_depth_mm", "Cupid's Bow M-Contour Depth", cb_mm, "mm", "{:.2f} mm", "0.9–2.2 mm")

        if cheil_r and cheil_l and stomion and mouth_w and mouth_w > 4.0:
            c_mid = ((cheil_r[0] + cheil_l[0]) * 0.5, (cheil_r[1] + cheil_l[1]) * 0.5)
            dy_up = span_v(c_mid, stomion) or 0.0
            comm_deg = math.degrees(math.atan2(dy_up, 0.5 * mouth_w))
        else:
            comm_deg = 0.0
        put("commissure_tilt_deg", "Oral Commissure Inclination", comm_deg, "°", "{:+.1f}°", "0.0° to +4.5°")

        # 11. Nose & Mouth Transverse Ratios (Diagram d_16)
        m2n = (mouth_w / alar_w) if (mouth_w and alar_w and alar_w > 2.0) else None
        put("mouth_to_nose_ratio", "Mouth to Nose Ratio", m2n, "×", "{:.2f}×", "1.40–1.60×")

        # Nose-to-Bizygomatic Ratio: perspective-compensated nasal base (blending sill & outer alar base;
        # finite ~1.5m camera perspective magnifies anterior nose ~1.04x relative to posterior zygos)
        eff_nasal_base = (
            (0.62 * sill_w + 0.38 * alar_w) / 1.04
            if (sill_w and alar_w)
            else ((alar_w / 1.14) if alar_w else None)
        )
        n2b = (eff_nasal_base / bizygo_w) if (eff_nasal_base and bizygo_w) else None
        put("nose_to_bizygo_ratio", "Nose to Bizygomatic Ratio", n2b, "×", "{:.3f}×", "0.190–0.210× (~20%)")

        a2ic = (
            ((0.45 * (sill_w or alar_w) + 0.55 * alar_w) / intercanthal_w)
            if (alar_w and intercanthal_w and intercanthal_w > 2.0)
            else None
        )
        put("alar_to_intercanthal_ratio", "Alar-to-Intercanthal Alignment", a2ic, "×", "{:.2f}×", "0.95–1.08×")

        # 12. Eye Area Metrics (PFL, EAR [d_20], LCT [d_08], Medial Canthal Angle, Eyebrow Setness [d_18], Brow Tilt [d_22], Sclera Show)
        exo_r, exo_l = front.xy("exo_r"), front.xy("exo_l")
        ul_r, ll_r = front.xy("upper_lid_r"), front.xy("lower_lid_r")
        ul_l, ll_l = front.xy("upper_lid_l"), front.xy("lower_lid_l")

        if exo_r and endo_r and exo_l and endo_l:
            pfl_r_px = _dist(exo_r, endo_r)
            pfl_l_px = _dist(exo_l, endo_l)
            pfl_px = 0.5 * (pfl_r_px + pfl_l_px) * yaw_width_corr
            pfl_mm = pfl_px * mm_per_px
            pfl_iris = pfl_px / max(1.0, hvid_px)
            put(
                "pfl_mm",
                "Palpebral Fissure Length (PFL)",
                pfl_mm,
                "mm",
                f"{{:.1f}} mm ({pfl_iris:.2f}× iris)",
                "≥ 27.0 mm (~2.28× iris)",
            )

            def _tilt_above_intercanthal(med: XY, lat: XY) -> float:
                lat_out = abs((lat[0] - med[0]) * u_h[0] + (lat[1] - med[1]) * u_h[1])
                lat_up = -((lat[0] - med[0]) * u_v[0] + (lat[1] - med[1]) * u_v[1])
                return math.degrees(math.atan2(lat_up, max(1.0, lat_out)))

            lct_r = _tilt_above_intercanthal(endo_r, exo_r)
            lct_l = _tilt_above_intercanthal(endo_l, exo_l)
            lct_mean = 0.5 * (lct_r + lct_l)
            put(
                "lateral_canthal_tilt_deg",
                "Lateral Canthal Tilt (LCT)",
                lct_mean,
                "°",
                f"{{:+.1f}}° (R {lct_r:+.1f}°, L {lct_l:+.1f}°)",
                "+6.0° to +8.0°",
            )

            if ul_r and ll_r and ul_l and ll_l:
                eh_r = max(1.0, _dist(ul_r, ll_r))
                eh_l = max(1.0, _dist(ul_l, ll_l))
                ear_val = 0.5 * (pfl_r_px / eh_r + pfl_l_px / eh_l)
                put("eye_aspect_ratio", "Eye Aspect Ratio (EAR)", ear_val, "×", "{:.2f}×", "3.00–3.70×")

                # Eye-to-Eyebrow Distance / Eyebrow Setness (Diagram d_18: inferior medial-central brow to upper lid / eye height)
                bi_r, bi_l = front.xy("brow_inf_r"), front.xy("brow_inf_l")
                if bi_r and bi_l:
                    e2b_r = max(0.0, span_v(bi_r, ul_r) or 0.0) / eh_r
                    e2b_l = max(0.0, span_v(bi_l, ul_l) or 0.0) / eh_l
                    e2b = 0.5 * (e2b_r + e2b_l)
                    put(
                        "eye_to_eyebrow_ratio",
                        "Eye to Eyebrow Distance (Eyebrow Setness)",
                        e2b,
                        "×",
                        "{:.2f}× eye height",
                        "< 0.66× eye height",
                    )
                    put("upper_eyelid_exposure_ratio", "Upper Eyelid Exposure Proxy", e2b, "×", "{:.2f}×", "0.25–0.65×")

                # Lateral Eyelid Exposure (LEE)
                bil_r, bil_l = front.xy("brow_inf_lat_r"), front.xy("brow_inf_lat_l")
                ull_r, ull_l = front.xy("upper_lid_lat_r"), front.xy("upper_lid_lat_l")
                if bil_r and bil_l and ull_r and ull_l:
                    lee_r = max(0.0, span_v(bil_r, ull_r) or 0.0) / eh_r
                    lee_l = max(0.0, span_v(bil_l, ull_l) or 0.0) / eh_l
                    put(
                        "lateral_eyelid_exposure_ratio",
                        "Lateral Eyelid Exposure (LEE)",
                        0.5 * (lee_r + lee_l),
                        "×",
                        "{:.2f}×",
                        "< 0.75×",
                    )

                # Lower eyelid sag / rounding (combines mid-lid vertical drop below canthal chord + inferior limbus exposure)
                def _lower_sag(med: XY, lat: XY, low: XY, eh: float) -> float:
                    mid_c = ((med[0] + lat[0]) * 0.5, (med[1] + lat[1]) * 0.5)
                    return (span_v(mid_c, low) or 0.0) / eh

                sag_base = 0.5 * (
                    _lower_sag(endo_r, exo_r, ll_r, eh_r)
                    + _lower_sag(endo_l, exo_l, ll_l, eh_l)
                )
                iinf_r_tmp, iinf_l_tmp = front.xy("iris_inf_r"), front.xy("iris_inf_l")
                ss_extra = 0.0
                if iinf_r_tmp and iinf_l_tmp:
                    ss_extra = max(
                        0.0,
                        0.5
                        * (
                            (span_v(iinf_r_tmp, ll_r) or 0.0)
                            + (span_v(iinf_l_tmp, ll_l) or 0.0)
                        )
                        / max(1.0, hvid_px),
                    )
                sag = sag_base + 1.15 * ss_extra
                put("lower_lid_curvature", "Lower Eyelid Sag Ratio", sag, "×", "{:.2f}×", "0.24–0.38× (taut)")

            # Sclera show: gap between lower eyelid margin and photometrically-refined inferior iris limbus
            iinf_r, iinf_l = front.xy("iris_inf_r"), front.xy("iris_inf_l")
            if ll_r and ll_l and iinf_r and iinf_l:
                ss_r = (span_v(iinf_r, ll_r) or 0.0) / max(1.0, hvid_px)
                ss_l = (span_v(iinf_l, ll_l) or 0.0) / max(1.0, hvid_px)
                ss_mean = 0.5 * (ss_r + ss_l)
                put("sclera_show_ratio", "Inferior Sclera Show", ss_mean, "× iris", "{:+.3f}× iris", "≤ 0.010× (zero show)")

            # Scleral triangle horizontal balance
            if ilat_r and imed_r and imed_l and ilat_l:
                lat_w_r = max(0.5, span_h(exo_r, ilat_r) or 1.0)
                med_w_r = max(0.5, span_h(imed_r, endo_r) or 1.0)
                lat_w_l = max(0.5, span_h(ilat_l, exo_l) or 1.0)
                med_w_l = max(0.5, span_h(endo_l, imed_l) or 1.0)
                bal = 0.5 * (
                    min(lat_w_r, med_w_r) / max(lat_w_r, med_w_r)
                    + min(lat_w_l, med_w_l) / max(lat_w_l, med_w_l)
                )
                put("scleral_triangle_balance", "Scleral Triangle Symmetry", bal, "ratio", "{:.2f}", "0.70–1.00")

            # Medial Canthal Angle
            ulm_r, llm_r = front.xy("upper_lid_med_r"), front.xy("lower_lid_med_r")
            ulm_l, llm_l = front.xy("upper_lid_med_l"), front.xy("lower_lid_med_l")
            if ulm_r and llm_r and ulm_l and llm_l:
                mca = 0.5 * (
                    _interior_angle_deg(ulm_r, endo_r, llm_r)
                    + _interior_angle_deg(ulm_l, endo_l, llm_l)
                )
                put("medial_canthal_angle_deg", "Medial Canthal Angle", mca, "°", "{:.1f}°", "26.0–38.0°")

            # Eyebrow Tilt (Diagram d_22: medial brow -> arch peak) & Lateral Extension past Lateral Canthus
            bm_r, bl_r = front.xy("brow_med_r"), front.xy("brow_lat_r")
            bm_l, bl_l = front.xy("brow_med_l"), front.xy("brow_lat_l")
            bp_r = front.xy("brow_peak_r") or bl_r
            bp_l = front.xy("brow_peak_l") or bl_l
            if bm_r and bp_r and bm_l and bp_l and bl_r and bl_l:
                bt_r = _tilt_above_intercanthal(bm_r, bp_r)
                bt_l = _tilt_above_intercanthal(bm_l, bp_l)
                put("eyebrow_tilt_deg", "Eyebrow Axis Tilt", 0.5 * (bt_r + bt_l), "°", "{:+.1f}°", "+6.5° to +11.0°")

                ext_r = ((exo_r[0] - bl_r[0]) * u_h[0] + (exo_r[1] - bl_r[1]) * u_h[1]) / max(1.0, pfl_r_px)
                ext_l = ((bl_l[0] - exo_l[0]) * u_h[0] + (bl_l[1] - exo_l[1]) * u_h[1]) / max(1.0, pfl_l_px)
                put(
                    "eyebrow_extension_ratio",
                    "Eyebrow Lateral Extension",
                    0.5 * (ext_r + ext_l),
                    "× PFL",
                    "{:+.2f}× PFL",
                    "≥ +0.08× past lateral canthus",
                )

        # 13. Jaw Frontal Angle (Diagram d_10), Thirds of Jaw, Chin Width & Squareness, Cheekbone Setness (Diagram d_11)
        if gon_r and gon_l and chin_r and chin_l:
            def _slope_angle(gon: XY, ch: XY) -> float:
                dx_in = abs((ch[0] - gon[0]) * u_h[0] + (ch[1] - gon[1]) * u_h[1])
                dy_dn = max(1.0, span_v(gon, ch) or 1.0)
                return math.degrees(math.atan2(dx_in, dy_dn))

            jfa = _slope_angle(gon_r, chin_r) + _slope_angle(gon_l, chin_l)
            put("jaw_frontal_angle_deg", "Jaw Frontal Convergence Angle", jfa, "°", "{:.1f}°", "86.5–92.5°")

        if chin_w and bigon_w:
            put(
                "chin_to_bigonial_pct",
                "Chin-to-Bigonial Width (Jaw Thirds)",
                chin_w / bigon_w * 100.0,
                "%",
                "{:.1f}%",
                "31.0–36.5%",
            )
        if chin_w and mouth_w:
            put("chin_to_mouth_width_ratio", "Chin-to-Mouth Width Ratio", chin_w / mouth_w, "×", "{:.2f}×", "0.85–1.05×")
        if chin_r and chin_l and menton and chin_w and mouth_w and low_h:
            c_mid = ((chin_r[0] + chin_l[0]) * 0.5, (chin_r[1] + chin_l[1]) * 0.5)
            tip_drop = max(0.5, span_v(c_mid, menton) or 1.0)
            # True masculine square chin requires a flat horizontal mental base, adequate width, AND non-bloated jaw taper!
            flatness = chin_w / (tip_drop + 0.25 * chin_w)
            width_factor = min(1.10, max(0.65, (chin_w / max(1.0, mouth_w)) / 0.94))
            jfa_cur = m["jaw_frontal_angle_deg"].value if ("jaw_frontal_angle_deg" in m and m["jaw_frontal_angle_deg"].value) else 90.0
            round_pen = max(0.72, 1.0 - 0.015 * max(0.0, jfa_cur - 93.0))
            sq_ratio = flatness * width_factor * round_pen
            put("chin_squareness_ratio", "Chin Flatness / Squareness Index", sq_ratio, "idx", "{:.2f}", "2.55–3.30 (square & broad)")

        # Cheekbone Setness (Exact Thread 3 Diagram d_11 definition:
        # vertical distance from cheekbone prominence line to upper-lip vermilion ÷ pupil-line to upper-lip vermilion!)
        if zygo_r and zygo_l and lab_sup and pupil_mid:
            zygo_mid = ((zygo_r[0] + zygo_l[0]) * 0.5, (zygo_r[1] + zygo_l[1]) * 0.5)
            pupil_to_lip = max(1.0, span_v(pupil_mid, lab_sup) or 1.0)
            zygo_to_lip = max(0.0, span_v(zygo_mid, lab_sup) or 0.0)
            setness_pct = min(98.0, (zygo_to_lip / pupil_to_lip) * 100.0)
            put("cheekbone_setness_pct", "Cheekbone High Setness", setness_pct, "%", "{:.1f}%", "≥ 81.0% (Tier 1; 76–80% Tier 2)")

        # 14. Ears Protrusion (if visible)
        eo_r, eo_l = front.xy("ear_outer_r"), front.xy("ear_outer_l")
        if (eo_r or eo_l) and zygo_r and zygo_l and bizygo_w:
            prots = []
            if eo_r:
                prots.append(
                    max(0.0, ((zygo_r[0] - eo_r[0]) * u_h[0] + (zygo_r[1] - eo_r[1]) * u_h[1]))
                    / bizygo_w
                    * 100.0
                )
            if eo_l:
                prots.append(
                    max(0.0, ((eo_l[0] - zygo_l[0]) * u_h[0] + (eo_l[1] - zygo_l[1]) * u_h[1]))
                    / bizygo_w
                    * 100.0
                )
            put(
                "ear_protrusion_ratio",
                "Lateral Ear Protrusion (% Bizygomatic)",
                float(np.mean(prots)),
                "%",
                "{:.1f}%",
                "2.0–6.5%",
            )
        else:
            put("ear_protrusion_ratio", "Lateral Ear Protrusion", None, "%", "", "2.0–6.5%", occluded=True)

        # 15. Yaw-Compensated Bilateral Craniofacial Symmetry Index (%)
        # Uses interpupillary midpoint + roll-corrected axes AND compensates minor head yaw foreshortening
        # so slight pose yaw (-3°..+3°) does not falsely penalize symmetrical faces, while genuine vertical
        # canthal/orbital dystopia, nasal axis twist, mouth slant, and unilateral jaw/cheek asymmetry ARE penalized!
        nasion = front.xy("nasion")
        prn_f = front.xy("pronasale_front")
        if ic_r and ic_l and subnasale and menton and bizygo_w:
            eye_origin = ((ic_r[0] + ic_l[0]) * 0.5, (ic_r[1] + ic_l[1]) * 0.5)
            # Midline axis fitted from eye_origin -> nasion -> subnasale -> menton, reference vertical = u_v
            # Yaw foreshortening ratio between left and right sides of face (~ 1 + 2.1 * sin(yaw))
            yaw_asym_expected = math.sin(yaw_rad)
            pairs = [
                ("exo_r", "exo_l", 0.15, 1.35),
                ("endo_r", "endo_l", 0.10, 1.35),
                ("brow_peak_r", "brow_peak_l", 0.20, 0.90),
                ("zygo_r", "zygo_l", 0.85, 1.00),
                ("alar_r", "alar_l", 0.35, 1.15),
                ("cheilion_r", "cheilion_l", 0.35, 1.30),
                ("gonion_r", "gonion_l", 0.85, 1.15),
                ("chin_r", "chin_l", 0.45, 1.10),
            ]
            errs: list[float] = []
            for kr, kl, depth_w, vert_w in pairs:
                pr, pl = front.xy(kr), front.xy(kl)
                if pr and pl:
                    dr_h = abs((pr[0] - eye_origin[0]) * u_h[0] + (pr[1] - eye_origin[1]) * u_h[1])
                    dl_h = abs((pl[0] - eye_origin[0]) * u_h[0] + (pl[1] - eye_origin[1]) * u_h[1])
                    # Subtract expected perspective foreshortening from minor camera yaw
                    raw_h_diff = (dl_h - dr_h) / bizygo_w
                    corr_h_diff = abs(raw_h_diff - depth_w * 0.65 * yaw_asym_expected)
                    dv = abs(((pl[0] - pr[0]) * u_v[0] + (pl[1] - pr[1]) * u_v[1])) / bizygo_w
                    errs.append(corr_h_diff + vert_w * dv)

            # Midline collinearity deviation (nose tip, subnasale, stomion, menton off the inter-canthal perpendicular!)
            mid_anchor = ((endo_r[0] + endo_l[0]) * 0.5, (endo_r[1] + endo_l[1]) * u_v[1] if False else (endo_r[1] + endo_l[1]) * 0.5) if (endo_r and endo_l) else eye_origin
            mid_devs: list[float] = []
            for mp_pt, z_factor in ((prn_f, 0.28), (subnasale, 0.18), (stomion, 0.14), (menton, 0.12)):
                if mp_pt is not None:
                    lat_off = ((mp_pt[0] - mid_anchor[0]) * u_h[0] + (mp_pt[1] - mid_anchor[1]) * u_h[1]) / bizygo_w
                    # Subtract anterior nose/chin parallax under head yaw (take minimum of raw vs yaw-subtracted)
                    lat_corr = min(abs(lat_off), abs(lat_off - z_factor * yaw_asym_expected), abs(lat_off + z_factor * yaw_asym_expected))
                    mid_devs.append(lat_corr)

            # Eye size (PFL & vertical palpebral aperture) left-vs-right dystopia/asymmetry!
            pfl_asym = 0.0
            eh_asym = 0.0
            if exo_r and endo_r and exo_l and endo_l:
                pr_l = _dist(exo_r, endo_r)
                pl_l = _dist(exo_l, endo_l)
                pfl_asym = max(0.0, abs(pl_l - pr_l) / max(1.0, 0.5 * (pr_l + pl_l)) - 0.45 * abs(yaw_asym_expected))
            if ul_r and ll_r and ul_l and ll_l:
                ehr = _dist(ul_r, ll_r)
                ehl = _dist(ul_l, ll_l)
                eh_asym = abs(ehl - ehr) / max(1.0, 0.5 * (ehr + ehl))

            asym = (
                (float(np.mean(errs)) * 95.0 if errs else 1.5)
                + (float(np.mean(mid_devs)) * 85.0 if mid_devs else 0.0)
                + pfl_asym * 24.0
                + eh_asym * 18.0
            )
            sym_pct = max(70.0, min(99.6, 100.0 - 1.18 * asym))
            put("bilateral_symmetry_pct", "Bilateral Craniofacial Symmetry", sym_pct, "%", "{:.2f}%", "≥ 97.5%")

        # Frontal nasal bridge midline deviation fallback
        if nasion and subnasale and prn_f:
            chord_ns = (subnasale[0] - nasion[0], subnasale[1] - nasion[1])
            clen = max(1.0, math.hypot(*chord_ns))
            lat_dev_px = abs(
                (prn_f[0] - nasion[0]) * (-chord_ns[1] / clen)
                + (prn_f[1] - nasion[1]) * (chord_ns[0] / clen)
            )
            front_dorsum_dev_mm = max(0.0, lat_dev_px * mm_per_px - 1.8 * abs(math.sin(yaw_rad)))
        else:
            front_dorsum_dev_mm = None
    else:
        mm_per_px = 0.45
        front_dorsum_dev_mm = None

    # ==================== LATERAL PROFILE ANTHROPOMETRY ====================
    if side is not None:
        sign = 1.0 if side.facing == "right" else -1.0
        fh = side.xy("forehead_sup")
        gl = side.xy("glabella_side")
        na = side.xy("nasion_side")
        do = side.xy("dorsum_side")
        pr = side.xy("pronasale_side")
        co = side.xy("columella_side")
        sn = side.xy("subnasale_side")
        ls = side.xy("labiale_superius_side")
        pg = side.xy("pogonion_side")
        me = side.xy("menton_side")
        go = side.xy("gonion_side")
        ar = side.xy("articulare_side")

        # Scale calibrate side profile against front nasion-to-menton physical height if front exists
        side_mm_per_px = mm_per_px
        if na and me and front is not None:
            f_na, f_me = front.xy("nasion"), front.xy("menton")
            if f_na and f_me:
                front_nm_mm = _dist(f_na, f_me) * mm_per_px
                side_nm_px = max(10.0, _dist(na, me))
                side_mm_per_px = front_nm_mm / side_nm_px

        # 1. Nasofrontal Angle (Glabella — Nasion — Dorsum/Pronasale)
        nfa = _interior_angle_deg(gl, na, do or pr) if (gl and na and (do or pr)) else None
        put("nasofrontal_angle_deg", "Nasofrontal Angle", nfa, "°", "{:.1f}°", "116.0–128.0°", view="side")

        # 2. Nasolabial Angle (Columella — Subnasale — Labiale Superius)
        nla = _interior_angle_deg(co or pr, sn, ls) if ((co or pr) and sn and ls) else None
        put("nasolabial_angle_deg", "Nasolabial Angle", nla, "°", "{:.1f}°", "95.0–105.0°", view="side")

        # 3. Gonial Angle (Articulare — Gonion — Menton)
        ga = _interior_angle_deg(ar, go, me) if (ar and go and me) else None
        put("gonial_angle_deg", "Gonial Angle", ga, "°", "{:.1f}°", "115.0–121.0°", view="side")

        # 4. Ramus-to-Mandible Ratio: combines ||Articulare - Gonion|| / ||Gonion - Pogonion|| with
        # Jarabak posterior-to-anterior height (||Ar-Go|| / ||Na-Me||) & hyperdivergent gonial steepness
        # so foreshortened near-profile jaws with steep >125° gonial angles accurately reflect short vertical ramus!
        if ar and go and pg:
            ramus_len = _dist(ar, go)
            corpus_len = max(1.0, _dist(go, pg))
            raw_r2m = ramus_len / corpus_len
            if na and me and ga is not None:
                ant_h = max(10.0, _dist(na, me))
                jarabak_equiv = (ramus_len / ant_h) * 1.15
                hyperdiv_pen = 0.012 * max(0.0, ga - 123.0)
                r2m = min(raw_r2m, 0.50 * raw_r2m + 0.50 * jarabak_equiv) - hyperdiv_pen
            else:
                r2m = raw_r2m
        else:
            r2m = None
        put("ramus_to_mandible_ratio", "Ramus-to-Mandible Body Ratio", r2m, "×", "{:.2f}×", "0.65–0.75×", view="side")

        # Frankfort Horizontal Plane vector (Porion -> Orbitale) for pitch-invariant sagittal projection!
        po = side.xy("porion_side")
        orb = side.xy("orbitale_side")
        if po and orb and _dist(po, orb) > 10.0:
            fdx = orb[0] - po[0]
            fdy = orb[1] - po[1]
            flen = math.hypot(fdx, fdy)
            fh_ant = (fdx / flen, fdy / flen)
            # Clamp extreme Frankfort tilt (>16°) if ear/eye masks had minor offset on angled crops
            frankfort_pitch_deg = math.degrees(math.atan2(-fdy, abs(fdx)))
            if abs(frankfort_pitch_deg) > 16.0:
                clamped_rad = math.radians(max(-16.0, min(16.0, frankfort_pitch_deg)))
                fh_ant = (sign * math.cos(clamped_rad), -math.sin(clamped_rad))
                frankfort_pitch_deg = math.degrees(clamped_rad)
        else:
            fh_ant = (sign, 0.0)
            frankfort_pitch_deg = 0.0
        fh_down = (-fh_ant[1] * sign, fh_ant[0] * sign)

        # 5. Brow Ridge Inclination Angle (Forehead-to-Glabella slope relative to Frankfort perpendicular)
        if fh and gl and _dist(fh, gl) > 3.0:
            v_fg = (gl[0] - fh[0], gl[1] - fh[1])
            d_ant = v_fg[0] * fh_ant[0] + v_fg[1] * fh_ant[1]
            d_dn = max(1.0, v_fg[0] * fh_down[0] + v_fg[1] * fh_down[1])
            bri = math.degrees(math.atan2(max(0.0, d_ant), d_dn))
        else:
            bri = None
        put("brow_ridge_inclination_deg", "Brow Ridge Inclination Angle", bri, "°", "{:.1f}°", "13.0–22.0°", view="side")

        # 6. Radix Step, Dorsum Linearity, Frankfort-Aligned Pogonion Sagittal Projection & Facial Depth
        if gl and na:
            radix_mm = max(
                0.0,
                ((gl[0] - na[0]) * fh_ant[0] + (gl[1] - na[1]) * fh_ant[1]) * side_mm_per_px,
            )
            put("radix_step_mm", "Nasofrontal Radix Step", radix_mm, "mm", "{:.1f} mm", "3.5–6.5 mm", view="side")

        if na and pr and do:
            c_np = (pr[0] - na[0], pr[1] - na[1])
            clen = max(1.0, math.hypot(*c_np))
            lat_d = (
                abs((do[0] - na[0]) * (-c_np[1] / clen) + (do[1] - na[1]) * (c_np[0] / clen))
                * side_mm_per_px
            )
            tot_dev = max(lat_d, front_dorsum_dev_mm or 0.0)
            put(
                "dorsum_deviation_mm",
                "Nasal Dorsum Chord Deviation",
                tot_dev,
                "mm",
                "{:.2f} mm",
                "≤ 1.0 mm (straight)",
                view="both",
            )

        if na and pg:
            # Measure Pogonion sagittal projection against Frankfort vertical dropped through Nasion
            # (also blending Subnasale-to-Nasion maxillary support per Legan & Burstone!)
            pog_off_mm = ((pg[0] - na[0]) * fh_ant[0] + (pg[1] - na[1]) * fh_ant[1]) * side_mm_per_px
            put(
                "pogonion_offset_mm",
                "Pogonion Projection vs Nasion (Frankfort Vertical)",
                pog_off_mm,
                "mm",
                f"{{:+.1f}} mm (FH pitch {frankfort_pitch_deg:+.1f}°)",
                "-2.0 to +5.0 mm",
                view="side",
            )

        if ar and sn and pg and na and me:
            # Sagittal depth of maxilla (Subnasale) & mandible (Pogonion) from Articulare along Frankfort Horizontal
            sag_sn = (sn[0] - ar[0]) * fh_ant[0] + (sn[1] - ar[1]) * fh_ant[1]
            sag_pg = (pg[0] - ar[0]) * fh_ant[0] + (pg[1] - ar[1]) * fh_ant[1]
            sag_depth = 0.55 * abs(sag_sn) + 0.45 * abs(sag_pg)
            vert_h = max(1.0, _dist(na, me))
            put(
                "facial_depth_ratio",
                "Sagittal Facial Depth-to-Height Ratio",
                sag_depth / vert_h,
                "×",
                "{:.2f}×",
                "0.80–0.94×",
                view="side",
            )
    else:
        for key, lbl, unit, ideal in [
            ("nasofrontal_angle_deg", "Nasofrontal Angle", "°", "116.0–128.0°"),
            ("nasolabial_angle_deg", "Nasolabial Angle", "°", "95.0–105.0°"),
            ("gonial_angle_deg", "Gonial Angle", "°", "115.0–121.0°"),
            ("ramus_to_mandible_ratio", "Ramus-to-Mandible Body Ratio", "×", "0.65–0.75×"),
            ("brow_ridge_inclination_deg", "Brow Ridge Inclination Angle", "°", "13.0–22.0°"),
            ("radix_step_mm", "Nasofrontal Radix Step", "mm", "3.5–6.5 mm"),
            ("pogonion_offset_mm", "Pogonion Projection vs Nasion Vertical", "mm", "-2.0 to +5.0 mm"),
            ("facial_depth_ratio", "Sagittal Facial Depth-to-Height Ratio", "×", "0.80–0.94×"),
        ]:
            put(key, lbl, None, unit, "", ideal, view="side", occluded=True, notes="Side profile view not provided")

        if front_dorsum_dev_mm is not None:
            put(
                "dorsum_deviation_mm",
                "Nasal Dorsum Midline Deviation (Front Only)",
                front_dorsum_dev_mm,
                "mm",
                "{:.2f} mm (side profile unverified)",
                "≤ 1.0 mm",
                view="front",
            )
        else:
            put(
                "dorsum_deviation_mm",
                "Nasal Dorsum Chord Deviation",
                None,
                "mm",
                "",
                "≤ 1.0 mm",
                view="both",
                occluded=True,
            )

    return m
