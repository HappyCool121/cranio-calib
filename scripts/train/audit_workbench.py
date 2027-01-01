"""Multimodal Agent Visual Audit Workbench: renders 2x2 hollow-crosshair ruler sheets & applies JSON patches."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from cranio_calib.vision.geometry import compute_anthropometry  # noqa: E402
from cranio_calib.vision.schemas import (  # noqa: E402
    LandmarkPoint,
    LandmarkSet,
    PhotoQualityReport,
)

SIDE_SHORT_TAGS: dict[str, str] = {
    "forehead_sup": "0:FH",
    "glabella_side": "1:GL",
    "nasion_side": "2:NA",
    "dorsum_side": "3:DO",
    "pronasale_side": "4:PR",
    "columella_side": "5:CO",
    "subnasale_side": "6:SN",
    "labiale_superius_side": "7:LS",
    "stomion_side": "8:ST",
    "labiale_inferius_side": "9:LI",
    "supramentale_side": "10:SM",
    "pogonion_side": "11:PG",
    "menton_side": "12:ME",
    "gonion_side": "13:GO",
    "articulare_side": "14:AR",
    "porion_side": "15:PO",
    "orbitale_side": "16:OR",
}

FRONT_AUDIT_TAGS: dict[str, str] = {
    "trichion": "TR",
    "glabella": "GL",
    "nasion": "NA",
    "subnasale": "SN",
    "menton": "ME",
    "temp_r": "TM_R",
    "temp_l": "TM_L",
    "zygo_r": "ZY_R",
    "zygo_l": "ZY_L",
    "gonion_r": "GO_R",
    "gonion_l": "GO_L",
    "chin_r": "CH_R",
    "chin_l": "CH_L",
    "neck_r": "NK_R",
    "neck_l": "NK_L",
    "alar_r": "AL_R",
    "alar_l": "AL_L",
    "ear_outer_r": "ER_R",
    "ear_outer_l": "ER_L",
    "exo_r": "EX_R",
    "endo_r": "EN_R",
    "exo_l": "EX_L",
    "endo_l": "EN_L",
    "iris_center_r": "IC_R",
    "iris_center_l": "IC_L",
}


def load_manifest(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    tmp.replace(path)


def _record_to_lmset(rec: dict[str, Any]) -> LandmarkSet:
    pts = {k: LandmarkPoint(**v) for k, v in rec["landmarks"].items()}
    return LandmarkSet(
        view=rec["view"],
        image_width=int(rec["width"]),
        image_height=int(rec["height"]),
        facing=rec.get("facing", "front"),
        points=pts,
    )


def _draw_hollow_reticle(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    color: tuple[int, int, int],
    occluded: bool = False,
) -> None:
    """Draw a hollow 5px reticle with outer tick hairs so the underlying dermal pixel edge stays visible."""
    cv2.circle(canvas, (cx, cy), 6, (12, 16, 22), 1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 5, color, 1, cv2.LINE_AA)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        cv2.line(
            canvas,
            (cx + dx * 6, cy + dy * 6),
            (cx + dx * 10, cy + dy * 10),
            color,
            1,
            cv2.LINE_AA,
        )
    if occluded:
        # Small outer 'X' corner ticks indicating occluded=True while still keeping center 7x7 pixels open
        for dx, dy in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
            cv2.line(canvas, (cx + dx * 4, cy + dy * 4), (cx + dx * 7, cy + dy * 7), (40, 120, 255), 1, cv2.LINE_AA)


def render_single_panel(rec: dict[str, Any], panel_size: int = 720) -> np.ndarray:
    bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
    if bgr is None:
        return np.zeros((panel_size, panel_size, 3), dtype=np.uint8)
    h, w = bgr.shape[:2]
    lm = _record_to_lmset(rec)

    xs = [pt.x for pt in lm.points.values()]
    ys = [pt.y for pt in lm.points.values()]
    if xs and ys:
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        span = max(60.0, xmax - xmin, ymax - ymin) * 1.55
        cx_box = 0.5 * (xmin + xmax)
        cy_box = 0.5 * (ymin + ymax)
    else:
        span = float(max(h, w))
        cx_box, cy_box = 0.5 * w, 0.5 * h

    x0 = cx_box - 0.5 * span
    y0 = cy_box - 0.5 * span
    header_h = 56
    ruler_m = 28
    view_sz = panel_size - header_h - ruler_m
    scale = float(view_sz) / span

    canvas = np.full((panel_size, panel_size, 3), (18, 22, 28), dtype=np.uint8)
    m = np.array([[scale, 0.0, -x0 * scale], [0.0, scale, -y0 * scale]], dtype=np.float32)
    warped = cv2.warpAffine(
        bgr,
        m,
        (view_sz, view_sz),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(24, 28, 34),
    )
    ox, oy = ruler_m, header_h
    canvas[oy : oy + view_sz, ox : ox + view_sz] = warped

    def to_px(ix: float, iy: float) -> tuple[int, int]:
        return (int(round(ox + (ix - x0) * scale)), int(round(oy + (iy - y0) * scale)))

    # Draw subtle original-image (X, Y) coordinate rulers along top & left borders + faint 50px grid
    step = 40 if span <= 320 else (50 if span <= 480 else 80)
    gx_start = int(math.ceil(max(0.0, x0) / step) * step)
    for gx in range(gx_start, min(w + 1, int(x0 + span) + 1), step):
        px, _ = to_px(float(gx), y0)
        if ox <= px < panel_size - 4:
            cv2.line(canvas, (px, oy), (px, oy + 6), (170, 185, 200), 1)
            for dot_y in range(oy + 12, panel_size, 24):
                canvas[dot_y, px] = (65, 75, 85)
            cv2.putText(
                canvas,
                str(gx),
                (px - 10, oy - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                (175, 195, 215),
                1,
                cv2.LINE_AA,
            )

    gy_start = int(math.ceil(max(0.0, y0) / step) * step)
    for gy in range(gy_start, min(h + 1, int(y0 + span) + 1), step):
        _, py = to_px(x0, float(gy))
        if oy <= py < panel_size - 4:
            cv2.line(canvas, (ox, py), (ox + 6, py), (170, 185, 200), 1)
            for dot_x in range(ox + 12, panel_size, 24):
                canvas[py, dot_x] = (65, 75, 85)
            cv2.putText(
                canvas,
                str(gy),
                (2, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.31,
                (175, 195, 215),
                1,
                cv2.LINE_AA,
            )

    occ_list = [k for k, p in lm.points.items() if p.occluded]

    if lm.view == "side":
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
            p = lm.points.get(k)
            if p is not None:
                cur = to_px(p.x, p.y)
                if prev is not None:
                    cv2.line(canvas, prev, cur, (110, 190, 240), 1, cv2.LINE_AA)
                prev = cur

        for a_k, b_k, col in (
            ("articulare_side", "gonion_side", (90, 235, 140)),
            ("gonion_side", "menton_side", (90, 235, 140)),
            ("porion_side", "orbitale_side", (220, 140, 245)),
        ):
            pa, pb = lm.points.get(a_k), lm.points.get(b_k)
            if pa and pb:
                cv2.line(canvas, to_px(pa.x, pa.y), to_px(pb.x, pb.y), col, 1, cv2.LINE_AA)

        ant_dir = 1 if lm.facing == "right" else -1
        used_label_ys: list[tuple[int, int]] = []
        for k, tag in SIDE_SHORT_TAGS.items():
            p = lm.points.get(k)
            if p is None:
                continue
            cx, cy = to_px(p.x, p.y)
            col = (50, 140, 255) if p.occluded else (60, 255, 235)
            _draw_hollow_reticle(canvas, cx, cy, col, occluded=p.occluded)

            is_post = k in ("porion_side", "articulare_side", "gonion_side", "orbitale_side")
            side_dir = -ant_dir if is_post else ant_dir
            tx = cx + (16 if side_dir > 0 else -52)
            ty = cy + 4
            while any(abs(ty - uy) < 13 and abs(tx - ux) < 48 for ux, uy in used_label_ys):
                ty += 13
            tx = int(np.clip(tx, ox + 4, panel_size - 52))
            ty = int(np.clip(ty, oy + 12, panel_size - 6))
            used_label_ys.append((tx, ty))
            lbl = f"{tag}*" if p.occluded else tag
            cv2.line(canvas, (cx + side_dir * 7, cy), (tx if side_dir > 0 else tx + 34, ty - 3), (90, 110, 125), 1, cv2.LINE_AA)
            cv2.putText(canvas, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (15, 18, 22), 2, cv2.LINE_AA)
            cv2.putText(canvas, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)

        meas = compute_anthropometry(None, lm, PhotoQualityReport(side_detected=True))
        nfa = meas["nasofrontal_angle_deg"].display
        nla = meas["nasolabial_angle_deg"].display
        gon = meas["gonial_angle_deg"].display
        rm = meas["ramus_to_mandible_ratio"].display
        line2 = f"NFA:{nfa} | NLA:{nla} | Gon:{gon} | R/M:{rm} | Occ:{len(occ_list)}"
    else:
        for a_k, b_k, lcol in (
            ("temp_r", "temp_l", (190, 155, 95)),
            ("zygo_r", "zygo_l", (195, 195, 85)),
            ("zygo_r", "gonion_r", (95, 210, 130)),
            ("gonion_r", "chin_r", (95, 210, 130)),
            ("chin_r", "menton", (95, 210, 130)),
            ("menton", "chin_l", (95, 210, 130)),
            ("chin_l", "gonion_l", (95, 210, 130)),
            ("gonion_l", "zygo_l", (95, 210, 130)),
            ("neck_r", "neck_l", (215, 130, 225)),
            ("trichion", "glabella", (120, 175, 230)),
        ):
            pa, pb = lm.points.get(a_k), lm.points.get(b_k)
            if pa and pb:
                cv2.line(canvas, to_px(pa.x, pa.y), to_px(pb.x, pb.y), lcol, 1, cv2.LINE_AA)

        for extra_k in ("ear_top_r", "ear_bot_r", "ear_top_l", "ear_bot_l"):
            ep = lm.points.get(extra_k)
            if ep is not None:
                ecx, ecy = to_px(ep.x, ep.y)
                ecol = (45, 120, 235) if ep.occluded else (120, 225, 180)
                cv2.circle(canvas, (ecx, ecy), 3, ecol, 1, cv2.LINE_AA)

        for k, tag in FRONT_AUDIT_TAGS.items():
            p = lm.points.get(k)
            if p is None:
                continue
            cx, cy = to_px(p.x, p.y)
            col = (50, 140, 255) if p.occluded else (60, 255, 210)
            _draw_hollow_reticle(canvas, cx, cy, col, occluded=p.occluded)
            lbl = f"{tag}*" if p.occluded else tag
            is_right_outer = k in ("temp_r", "zygo_r", "gonion_r", "chin_r", "neck_r", "ear_outer_r", "alar_r")
            tx = (cx - 38) if is_right_outer else (cx + 7)
            tx = int(np.clip(tx, ox + 2, panel_size - 42))
            ty = int(np.clip(cy + 4, oy + 11, panel_size - 5))
            cv2.putText(canvas, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (15, 18, 22), 2, cv2.LINE_AA)
            cv2.putText(canvas, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.31, col, 1, cv2.LINE_AA)

        meas = compute_anthropometry(lm, None, PhotoQualityReport(front_detected=True))
        line2 = (
            f"FWHR:{meas['fwhr'].display} | ESR:{meas['esr_pct'].display} | "
            f"Jaw:{meas['jaw_width_pct'].display} | Neck:{meas['neck_width_pct'].display} | Occ:{len(occ_list)}"
        )

    # Full-frame framing inset in bottom-right corner (108x108)
    inset_sz = 104
    scale_in = min(inset_sz / float(w), inset_sz / float(h))
    iw, ih = max(16, int(round(w * scale_in))), max(16, int(round(h * scale_in)))
    thumb = cv2.resize(bgr, (iw, ih), interpolation=cv2.INTER_AREA)
    ix0, iy0 = panel_size - iw - 6, panel_size - ih - 6
    cv2.rectangle(canvas, (ix0 - 2, iy0 - 2), (ix0 + iw + 1, iy0 + ih + 1), (200, 210, 220), 1)
    canvas[iy0 : iy0 + ih, ix0 : ix0 + iw] = thumb

    eth = rec.get("demographics", {}).get("ethnicity", "?")
    gen = rec.get("demographics", {}).get("gender", "")
    st = rec.get("audit_status", "pending")
    line1 = f"{rec['id']} [{st}] | {rec['source']} ({eth} {gen}) | {w}x{h} facing={lm.facing}"
    cv2.putText(canvas, line1, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (8, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 230, 195), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (panel_size - 1, panel_size - 1), (75, 88, 105), 1)
    return canvas


def render_contact_sheets(
    manifest_path: Path,
    out_dir: Path,
    only_ids: set[str] | None = None,
    status_filter: str | None = None,
    per_sheet: int = 4,
) -> list[Path]:
    records = load_manifest(manifest_path)
    selected = []
    for r in records:
        if only_ids is not None and r["id"] not in only_ids:
            continue
        if status_filter is not None and r.get("audit_status") != status_filter:
            continue
        selected.append(r)

    out_dir.mkdir(parents=True, exist_ok=True)
    sheets: list[Path] = []
    p_sz = 720
    for b_idx in range(0, len(selected), per_sheet):
        chunk = selected[b_idx : b_idx + per_sheet]
        grid = np.full((p_sz * 2, p_sz * 2, 3), (12, 14, 18), dtype=np.uint8)
        for i, rec in enumerate(chunk):
            r_i, c_i = divmod(i, 2)
            grid[r_i * p_sz : (r_i + 1) * p_sz, c_i * p_sz : (c_i + 1) * p_sz] = render_single_panel(rec, p_sz)
        s_path = out_dir / f"sheet_{b_idx // per_sheet + 1:03d}.png"
        cv2.imwrite(str(s_path), grid)
        sheets.append(s_path)

    print(f"Rendered {len(selected)} samples across {len(sheets)} 2x2 sheets in {out_dir}")
    return sheets


def apply_audit_patches(
    manifest_path: Path,
    patch_path: Path,
    reverify_out_dir: Path | None = None,
) -> dict[str, int]:
    """
    Apply structured multimodal agent audit decisions:
      - {"id": "gs_001", "verdict": "approve", "note": "..."}
      - {"id": "gs_002", "verdict": "adjust", "edits": {"gonion_side": {"x": 145.0, "y": 212.0}, "porion_side": {"occluded": true}}, "note": "..."}
      - {"id": "gs_003", "verdict": "verify_adjusted"}
      - {"id": "gs_004", "verdict": "drop", "note": "..."}
    Edits also accept relative shifts {"dx": -6.0, "dy": +4.0}.
    """
    records = load_manifest(manifest_path)
    by_id = {r["id"]: r for r in records}
    patches = json.loads(patch_path.read_text(encoding="utf-8"))

    adjusted_ids: set[str] = set()
    counts = {"approved": 0, "adjusted_pending_recheck": 0, "adjusted_verified": 0, "dropped": 0}

    for p in patches:
        sid = p["id"]
        if sid not in by_id:
            raise KeyError(f"Sample ID {sid} not found in {manifest_path}")
        rec = by_id[sid]
        verdict = p["verdict"].strip().lower()
        note = p.get("note", "")

        if verdict == "approve":
            rec["audit_status"] = "approved"
            if note:
                rec["audit_notes"] = note
            counts["approved"] += 1
        elif verdict == "verify_adjusted":
            rec["audit_status"] = "adjusted_verified"
            if note:
                rec["audit_notes"] = f"{rec.get('audit_notes', '')} | {note}".strip(" |")
            counts["adjusted_verified"] += 1
        elif verdict == "drop":
            rec["audit_status"] = "dropped"
            rec["audit_notes"] = note or "Dropped during visual audit"
            counts["dropped"] += 1
        elif verdict == "adjust":
            w, h = float(rec["width"]), float(rec["height"])
            for lm_id, delta in p.get("edits", {}).items():
                if lm_id not in rec["landmarks"]:
                    raise KeyError(f"Unknown landmark {lm_id} on {sid}")
                pt_d = rec["landmarks"][lm_id]
                if "x" in delta:
                    pt_d["x"] = round(float(np.clip(delta["x"], 0.0, w - 1.0)), 2)
                if "y" in delta:
                    pt_d["y"] = round(float(np.clip(delta["y"], 0.0, h - 1.0)), 2)
                if "dx" in delta:
                    pt_d["x"] = round(float(np.clip(pt_d["x"] + float(delta["dx"]), 0.0, w - 1.0)), 2)
                if "dy" in delta:
                    pt_d["y"] = round(float(np.clip(pt_d["y"] + float(delta["dy"]), 0.0, h - 1.0)), 2)
                if "occluded" in delta:
                    pt_d["occluded"] = bool(delta["occluded"])
            rec["audit_status"] = "adjusted_pending_recheck"
            rec["audit_notes"] = note
            adjusted_ids.add(sid)
            counts["adjusted_pending_recheck"] += 1
        else:
            raise ValueError(f"Unknown audit verdict: {verdict}")

    save_manifest(manifest_path, records)
    print(f"Applied {len(patches)} audit patches -> {counts}")

    if adjusted_ids and reverify_out_dir is not None:
        render_contact_sheets(manifest_path, reverify_out_dir, only_ids=adjusted_ids)

    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ren = sub.add_parser("render")
    p_ren.add_argument("--manifest", type=Path, required=True)
    p_ren.add_argument("--out-dir", type=Path, required=True)
    p_ren.add_argument("--status", type=str, default=None)

    p_app = sub.add_parser("apply")
    p_app.add_argument("--manifest", type=Path, required=True)
    p_app.add_argument("--patches", type=Path, required=True)
    p_app.add_argument("--reverify-dir", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "render":
        render_contact_sheets(args.manifest, args.out_dir, status_filter=args.status)
    elif args.cmd == "apply":
        apply_audit_patches(args.manifest, args.patches, args.reverify_dir)


if __name__ == "__main__":
    main()
