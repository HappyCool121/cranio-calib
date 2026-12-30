"""Annotated clinical anthropometric overlay renderer for front and side profile views."""

from __future__ import annotations

import cv2
import numpy as np

from cranio_calib.vision.schemas import LandmarkSet, MeasurementValue


def _ipt(xy: tuple[float, float]) -> tuple[int, int]:
    return (int(round(xy[0])), int(round(xy[1])))


def _draw_pill_label(
    canvas: np.ndarray, text: str, pos: tuple[int, int], fg: tuple[int, int, int] = (235, 250, 255)
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.38, min(0.62, canvas.shape[1] / 1400.0))
    thick = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    x, y = pos
    x = max(6, min(canvas.shape[1] - tw - 12, x))
    y = max(th + 8, min(canvas.shape[0] - 8, y))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x - 5, y - th - 5), (x + tw + 5, y + 5), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
    cv2.putText(canvas, text, (x, y), font, scale, fg, thick, cv2.LINE_AA)


def render_front_overlay(
    bgr_image: np.ndarray,
    front: LandmarkSet,
    measurements: dict[str, MeasurementValue],
) -> np.ndarray:
    """Render calibrated anthropometric vectors, iris circles, thirds, and angle guides on Front View."""
    out = bgr_image.copy()
    h, w = out.shape[:2]
    lw = max(1, int(round(min(h, w) / 480.0)))
    rad = max(3, int(round(min(h, w) / 220.0)))

    # Draw transverse width lines with right-hand pill collision avoidance
    width_guides = [
        ("temp_r", "temp_l", (210, 180, 90), "bitemporal_width_pct", "Temple"),
        ("zygo_r", "zygo_l", (0, 230, 180), "fwhr", "FWHR"),
        ("alar_r", "alar_l", (255, 190, 80), "nose_to_bizygo_ratio", "Alar"),
        ("cheilion_r", "cheilion_l", (140, 130, 255), "mouth_to_nose_ratio", "Mouth"),
        ("gonion_r", "gonion_l", (80, 200, 255), "jaw_width_pct", "Jaw"),
        ("neck_r", "neck_l", (170, 140, 255), "neck_width_pct", "Neck"),
    ]
    used_pill_ys: list[int] = []
    for kr, kl, color, mkey, prefix in width_guides:
        pr, pl = front.xy(kr), front.xy(kl)
        if pr and pl:
            cv2.line(out, _ipt(pr), _ipt(pl), color, lw, cv2.LINE_AA)
            mv = measurements.get(mkey)
            if mv and not mv.occluded:
                py = _ipt(pl)[1] + 4
                while any(abs(py - uy) < 22 for uy in used_pill_ys):
                    py += 22
                used_pill_ys.append(py)
                _draw_pill_label(out, f"{prefix}: {mv.display}", (_ipt(pl)[0] + 8, py), color)

    # Facial midline and vertical thirds ticks
    mid_keys = ["trichion", "glabella", "nasion", "subnasale", "labiale_superius", "labiale_inferius", "menton"]
    prev = None
    for k in mid_keys:
        p = front.xy(k)
        if p:
            cv2.line(out, (int(p[0] - 14), int(p[1])), (int(p[0] + 14), int(p[1])), (240, 240, 240), 1, cv2.LINE_AA)
            if prev:
                cv2.line(out, _ipt(prev), _ipt(p), (220, 220, 220), 1, cv2.LINE_AA)
            prev = p

    # Iris circles & Canthal tilt vectors
    for side_s in ("r", "l"):
        ic = front.xy(f"iris_center_{side_s}")
        im = front.xy(f"iris_med_{side_s}")
        il = front.xy(f"iris_lat_{side_s}")
        if ic and im and il:
            irad = max(2, int(round(0.5 * abs(im[0] - il[0]))))
            cv2.circle(out, _ipt(ic), irad, (255, 240, 0), lw, cv2.LINE_AA)

        en = front.xy(f"endo_{side_s}")
        ex = front.xy(f"exo_{side_s}")
        if en and ex:
            cv2.line(out, _ipt(en), _ipt(ex), (60, 255, 120), lw + 1, cv2.LINE_AA)

    endo_r, endo_l = front.xy("endo_r"), front.xy("endo_l")
    if endo_r and endo_l:
        cv2.line(out, _ipt(endo_r), _ipt(endo_l), (180, 180, 180), 1, cv2.LINE_AA)

    # Jaw frontal slope rays
    for side_s in ("r", "l"):
        go = front.xy(f"gonion_{side_s}")
        ch = front.xy(f"chin_{side_s}")
        me = front.xy("menton")
        if go and ch:
            cv2.line(out, _ipt(go), _ipt(ch), (50, 220, 255), lw + 1, cv2.LINE_AA)
            if me:
                cv2.line(out, _ipt(ch), _ipt(me), (50, 220, 255), lw, cv2.LINE_AA)

    # Draw all landmarks
    for pt in front.points.values():
        c = (120, 120, 120) if pt.occluded else (0, 255, 200)
        cv2.circle(out, (int(round(pt.x)), int(round(pt.y))), rad, c, -1, cv2.LINE_AA)
        cv2.circle(out, (int(round(pt.x)), int(round(pt.y))), rad + 1, (15, 20, 25), 1, cv2.LINE_AA)

    # Corner HUD summary
    hud_keys = ["fwhr", "esr_pct", "lateral_canthal_tilt_deg", "pfl_mm", "chin_to_philtrum_ratio", "jaw_frontal_angle_deg", "bilateral_symmetry_pct"]
    hy = 24
    for hk in hud_keys:
        mv = measurements.get(hk)
        if mv and not mv.occluded:
            _draw_pill_label(out, f"{mv.label}: {mv.display}", (12, hy))
            hy += 24

    return out


def render_side_overlay(
    bgr_image: np.ndarray,
    side: LandmarkSet,
    measurements: dict[str, MeasurementValue],
) -> np.ndarray:
    """Render cephalometric angles (Nasofrontal, Nasolabial, Gonial, Ramus) and E-line on Side View."""
    out = bgr_image.copy()
    h, w = out.shape[:2]
    lw = max(1, int(round(min(h, w) / 460.0)))
    rad = max(3, int(round(min(h, w) / 210.0)))

    # Anterior profile chain
    chain = [
        "forehead_sup",
        "glabella_side",
        "nasion_side",
        "dorsum_side",
        "pronasale_side",
        "columella_side",
        "subnasale_side",
        "labiale_superius_side",
        "stomion_side",
        "labiale_inferius_side",
        "supramentale_side",
        "pogonion_side",
        "menton_side",
    ]
    prev = None
    for k in chain:
        p = side.xy(k)
        if p:
            if prev:
                cv2.line(out, _ipt(prev), _ipt(p), (255, 210, 90), lw, cv2.LINE_AA)
            prev = p

    # Gonial angle vectors (Articulare -> Gonion -> Menton)
    ar, go, me = side.xy("articulare_side"), side.xy("gonion_side"), side.xy("menton_side")
    if ar and go and me:
        cv2.line(out, _ipt(ar), _ipt(go), (80, 255, 160), lw + 1, cv2.LINE_AA)
        cv2.line(out, _ipt(go), _ipt(me), (80, 255, 160), lw + 1, cv2.LINE_AA)
        ga = measurements.get("gonial_angle_deg")
        if ga and not ga.occluded:
            _draw_pill_label(out, f"Gonial: {ga.display}", (_ipt(go)[0] - 40, _ipt(go)[1] + 22), (80, 255, 160))

    # Nasofrontal angle vectors
    gl, na, do = side.xy("glabella_side"), side.xy("nasion_side"), side.xy("dorsum_side")
    if gl and na and do:
        cv2.line(out, _ipt(gl), _ipt(na), (255, 150, 255), lw + 1, cv2.LINE_AA)
        cv2.line(out, _ipt(na), _ipt(do), (255, 150, 255), lw + 1, cv2.LINE_AA)
        nfa = measurements.get("nasofrontal_angle_deg")
        if nfa and not nfa.occluded:
            _draw_pill_label(out, f"Nasofrontal: {nfa.display}", (_ipt(na)[0] + 10, _ipt(na)[1]), (255, 170, 255))

    # Nasolabial angle vectors
    co, sn, ls = side.xy("columella_side"), side.xy("subnasale_side"), side.xy("labiale_superius_side")
    if co and sn and ls:
        cv2.line(out, _ipt(co), _ipt(sn), (100, 220, 255), lw + 1, cv2.LINE_AA)
        cv2.line(out, _ipt(sn), _ipt(ls), (100, 220, 255), lw + 1, cv2.LINE_AA)
        nla = measurements.get("nasolabial_angle_deg")
        if nla and not nla.occluded:
            _draw_pill_label(out, f"Nasolabial: {nla.display}", (_ipt(sn)[0] + 10, _ipt(sn)[1] + 6), (100, 220, 255))

    # Rickett's E-line (Pronasale -> Pogonion) & Nasion vertical reference line
    pr, pg = side.xy("pronasale_side"), side.xy("pogonion_side")
    if pr and pg:
        cv2.line(out, _ipt(pr), _ipt(pg), (180, 180, 255), 1, cv2.LINE_AA)
    if na and me:
        cv2.line(out, (int(na[0]), max(6, int(na[1] - 40))), (int(na[0]), min(h - 6, int(me[1] + 20))), (160, 160, 160), 1, cv2.LINE_AA)

    for pt in side.points.values():
        cv2.circle(out, (int(round(pt.x)), int(round(pt.y))), rad, (80, 245, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (int(round(pt.x)), int(round(pt.y))), rad + 1, (15, 20, 25), 1, cv2.LINE_AA)

    hy = 24
    for hk in ["nasofrontal_angle_deg", "nasolabial_angle_deg", "gonial_angle_deg", "ramus_to_mandible_ratio", "brow_ridge_inclination_deg", "pogonion_offset_mm"]:
        mv = measurements.get(hk)
        if mv and not mv.occluded:
            _draw_pill_label(out, f"{mv.label}: {mv.display}", (12, hy))
            hy += 24

    return out
