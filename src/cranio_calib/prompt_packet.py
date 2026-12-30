"""Grounded Companion Prompt Packet generator for external Vision-Language Models."""

from __future__ import annotations

from pathlib import Path

from cranio_calib.rubric import RubricConfig, load_rubric
from cranio_calib.scoring import MetricRating
from cranio_calib.vision.schemas import VisionAnalysisResult

PROMPT_DOC_PATH = Path(__file__).resolve().parents[2] / "docs" / "calibrated_facial_analysis_prompt.md"


def build_grounded_prompt_packet(
    vision: VisionAnalysisResult,
    cv_ratings: dict[str, MetricRating],
    rubric: RubricConfig | None = None,
) -> str:
    """
    Generate a complete, copy-paste-ready prompt combining deterministic local CV
    anthropometric measurements & locked geometric tiers with calibrated_facial_analysis_prompt.md.
    """
    cfg = rubric or load_rubric()
    q = vision.quality

    lines: list[str] = []
    lines.append("# GEOMETRY-GROUNDED CRANIOFACIAL EVALUATION PACKET (LOCAL CV + VLM HYBRID)")
    lines.append("")
    lines.append(
        "The subject's reference photographs have been pre-processed locally by **CranioCalib** "
        "(MediaPipe 478-landmark + 10-iris 3D mesh & BiSeNet 19-class CelebAMask-HQ semantic segmentation). "
        "**Because Vision-Language Models cannot reliably regress pixel-accurate distances, iris-calibrated "
        "millimeters, or cephalometric angles directly from image tokens, you MUST adopt the pre-computed "
        "anthropometric ground-truth measurements and `[CV-LOCKED]` geometric tiers below rather than "
        "visually guessing proportions.**"
    )
    lines.append("")
    lines.append("## 0A. Camera Pose, Scale Calibration & Occlusion Telemetry")
    lines.append(
        f"- **Frontal Detection**: `{'VERIFIED' if q.front_detected else 'FAILED'}` "
        f"| **3D Head Pose**: `yaw = {q.yaw_deg if q.yaw_deg is not None else 'N/A'}°`, "
        f"`pitch = {q.pitch_deg if q.pitch_deg is not None else 'N/A'}°`, "
        f"`roll = {q.roll_deg if q.roll_deg is not None else 'N/A'}°`"
    )
    lines.append(
        f"- **Side Profile Detection**: `{'VERIFIED' if q.side_detected else ('NOT PROVIDED' if not q.side_provided else 'UNVERIFIED')}`"
    )
    if q.iris_diameter_px and q.mm_per_px:
        lines.append(
            f"- **Iris Physical Scale Calibration**: `HVID = {q.iris_diameter_px:.2f} px` "
            f"(`{cfg.iris_diameter_mm:.2f} mm` adult reference → `{q.mm_per_px:.5f} mm/px`)"
        )
    if q.photo_limitations:
        lines.append(f"- **Detected Photo Limitations**: {'; '.join(q.photo_limitations)}")
    else:
        lines.append("- **Detected Photo Limitations**: None")

    lines.append("")
    lines.append("## 0B. Exact Local CV Anthropometric Measurements & 3D/CIELAB Telemetry")
    lines.append("")
    col = vision.colorimetry
    lines.append(
        f"- **3D Pose-Normalized Depth & Leanness Signals**: `Orbital Eye Depth = {col.orbital_depth_3d_pct:.2f}% bizygo`, "
        f"`Midface 3D Projection = {col.midface_projection_3d_pct:.1f}%`, "
        f"`Sub-Malar Ogee Concavity = {col.submalar_concavity_3d_pct:+.2f}%`, "
        f"`Mandibular Border ΔL* = {col.mandibular_border_contrast:+.1f}`"
    )
    lines.append(
        f"- **White-Balanced CIELAB Dermal & Colouring Telemetry**: `Skin L*a*b* = ({col.skin_L:.1f}, {col.skin_a:.1f}, {col.skin_b:.1f}) | ITA = {col.skin_ita_deg:.1f}°`, "
        f"`Erythema Outliers = {col.blemish_outlier_pct:.2f}%`, `Dark Mole Spots = {int(col.mole_spot_count)}`, "
        f"`Iris Coolness Index = {col.iris_coolness_index:+.1f}`, `Sclera Purity = {col.sclera_whiteness_index:.1f}/100`"
    )
    lines.append("")
    lines.append("| Measurement | View | Measured Value | Rubric Ideal Anchor |")
    lines.append("| :--- | :---: | :--- | :--- |")
    for mv in vision.measurements.values():
        lines.append(f"| {mv.label} | `{mv.view}` | `{mv.display}` | `{mv.ideal_display}` |")

    lines.append("")
    lines.append("## 0C. Pre-Computed Geometric & Occluded Tiers (`[CV-LOCKED]` / `[OCCLUDED]`)")
    lines.append(
        "Use these exact tiers and points for the landmark-measured and occluded items below, "
        "and focus your visual evaluation on soft-tissue definition (`ANGU`), dermal quality (`MISC 1A–1C`), "
        "and 3D morphological traits (`DIMO` / `MISC`):"
    )
    lines.append("")
    for m in cfg.metrics:
        r = cv_ratings.get(m.id)
        if r and (r.locked_by_cv or r.occluded):
            tag = "OCCLUDED-RULE4" if r.occluded else "CV-LOCKED"
            lines.append(
                f"- **[{m.pillar}] {m.name}**: `Tier {r.tier}` (`{r.points:+.2f} pts`) [{tag}] — {r.justification}"
            )

    lines.append("\n---\n")
    if PROMPT_DOC_PATH.exists() and cfg.id == "calibrated_96_male":
        lines.append(PROMPT_DOC_PATH.read_text(encoding="utf-8"))
    else:
        lines.append(
            f"# Execute Full {len(cfg.metrics)}-Metric Evaluation Using Rubric `{cfg.name}`\n"
            "Output every sub-metric in the exact bullet format `- [Metric Name]: Tier X ([Signed Points]) — [Justification]` "
            "and show the 4-decimal arithmetic trace."
        )

    return "\n".join(lines)
