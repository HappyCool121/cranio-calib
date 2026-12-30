"""End-to-end geometric invariance, CV pipeline, FastAPI studio, and CLI tests."""

from __future__ import annotations

import math
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from cranio_calib.auto_grader import auto_grade_from_vision
from cranio_calib.cli import app as cli_app
from cranio_calib.server import app as fastapi_app
from cranio_calib.vision import analyze_images, load_bgr_image
from cranio_calib.vision.geometry import compute_anthropometry
from cranio_calib.vision.schemas import LandmarkPoint, LandmarkSet, PhotoQualityReport

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_FRONT = REPO_ROOT / "samples" / "demo_front.jpg"
DEMO_SIDE = REPO_ROOT / "samples" / "demo_side.jpg"


def _pt(pid: str, x: float, y: float, occluded: bool = False) -> LandmarkPoint:
    return LandmarkPoint(id=pid, label=pid, x=x, y=y, occluded=occluded)


def test_exact_synthetic_geometry_and_head_roll_invariance() -> None:
    """
    Construct a synthetic face with analytically known FWHR = 2.00, ESR = 46.0%,
    Lateral Canthal Tilt = +7.0°, Chin-to-Philtrum = 2.30×, and Gonial Angle = 118.0°,
    and verify exact values AND 100% invariance when the camera is rolled by +14°.
    """
    # Canonical unrotated frontal coordinates centered at x=500
    # Bizygomatic width = 200 px (400..600); mid_brow y=300, labiale_superius y=400 => height=100 => FWHR = 2.00
    # IPD = 92 px (454..546) => ESR = 92 / 200 = 46.0%
    # Iris HVID = 23.70 px => mm_per_px = 11.85 / 23.70 = 0.50 mm/px
    # Canthi: PFL horizontal = 54 px, upward rise = 54 * tan(7°) => LCT = +7.0°
    tan7 = math.tan(math.radians(7.0))
    dy_lct = 54.0 * tan7

    raw_pts = {
        "trichion": (500.0, 180.0),
        "glabella": (500.0, 290.0),
        "mid_brow": (500.0, 300.0),
        "nasion": (500.0, 320.0),
        "pronasale_front": (500.0, 365.0),
        "subnasale": (500.0, 376.0),  # philtrum: 376 -> 400 = 24 px = 12.0 mm
        "labiale_superius": (500.0, 400.0),
        "stomion_upper": (500.0, 412.0),
        "stomion_lower": (500.0, 412.0),
        "labiale_inferius": (500.0, 426.0),
        "menton": (500.0, 426.0 + 24.0 * 2.30),  # chin = 55.2 px => chin/philtrum = 2.30×
        "zygo_r": (400.0, 345.0),
        "zygo_l": (600.0, 345.0),
        "gonion_r": (410.0, 425.0),  # bigonial = 180 px => 90.0% of bizygomatic
        "gonion_l": (590.0, 425.0),
        "chin_r": (468.0, 476.0),
        "chin_l": (532.0, 476.0),
        "temp_r": (412.0, 290.0),  # bitemporal = 176 px => 88.0%
        "temp_l": (588.0, 290.0),
        "neck_r": (414.5, 500.0),  # neck = 171 px => 171/180 = 95.0%
        "neck_l": (585.5, 500.0),
        "alar_r": (480.0, 374.0),  # alar = 40 px => 0.200× bizygo
        "alar_l": (520.0, 374.0),
        "cheilion_r": (470.0, 412.0),  # mouth = 60 px => 1.50× alar
        "cheilion_l": (530.0, 412.0),
        "iris_center_r": (454.0, 325.0),
        "iris_lat_r": (454.0 - 11.85, 325.0),
        "iris_med_r": (454.0 + 11.85, 325.0),
        "iris_inf_r": (454.0, 336.85),
        "iris_center_l": (546.0, 325.0),
        "iris_med_l": (546.0 - 11.85, 325.0),
        "iris_lat_l": (546.0 + 11.85, 325.0),
        "iris_inf_l": (546.0, 336.85),
        "endo_r": (481.0, 327.0),
        "exo_r": (481.0 - 54.0, 327.0 - dy_lct),
        "endo_l": (519.0, 327.0),
        "exo_l": (519.0 + 54.0, 327.0 - dy_lct),
        "upper_lid_r": (454.0, 317.0),
        "lower_lid_r": (454.0, 333.0),
        "upper_lid_l": (546.0, 317.0),
        "lower_lid_l": (546.0, 333.0),
    }

    # Apply a +14° 2D camera roll around (500, 350)
    theta = math.radians(14.0)
    ct, st = math.cos(theta), math.sin(theta)
    rot_pts = {}
    for k, (x, y) in raw_pts.items():
        dx, dy = x - 500.0, y - 350.0
        rx = 500.0 + dx * ct - dy * st
        ry = 350.0 + dx * st + dy * ct
        rot_pts[k] = _pt(k, rx, ry)

    front_rot = LandmarkSet(view="front", image_width=1000, image_height=1000, points=rot_pts)

    # Construct side profile with exact 118.0° Gonial Angle and 122.0° Nasofrontal Angle
    # Gonion at (400, 500), Articulare straight up at (400, 400) (angle -90°),
    # Menton at angle (-90° + 118° = +28°) => (400 + 140*cos(28°), 500 + 140*sin(28°))
    ang_m = math.radians(-90.0 + 118.0)
    side_pts = {
        "glabella_side": _pt("glabella_side", 520.0, 280.0),
        "nasion_side": _pt("nasion_side", 510.0, 320.0),
        "pronasale_side": _pt("pronasale_side", 550.0, 380.0),
        "subnasale_side": _pt("subnasale_side", 525.0, 392.0),
        "labiale_superius_side": _pt("labiale_superius_side", 530.0, 415.0),
        "pogonion_side": _pt("pogonion_side", 516.0, 520.0),
        "articulare_side": _pt("articulare_side", 400.0, 400.0),
        "gonion_side": _pt("gonion_side", 400.0, 500.0),
        "menton_side": _pt(
            "menton_side", 400.0 + 140.0 * math.cos(ang_m), 500.0 + 140.0 * math.sin(ang_m)
        ),
    }
    side_lm = LandmarkSet(
        view="side", image_width=1000, image_height=1000, facing="right", points=side_pts
    )

    meas = compute_anthropometry(front_rot, side_lm, PhotoQualityReport(front_detected=True, side_detected=True))
    assert abs(meas["fwhr"].value - 2.00) < 0.005
    assert abs(meas["esr_pct"].value - 46.0) < 0.05
    assert abs(meas["lateral_canthal_tilt_deg"].value - 7.0) < 0.05
    assert abs(meas["chin_to_philtrum_ratio"].value - 2.30) < 0.01
    assert abs(meas["philtrum_mm"].value - 12.0) < 0.05
    assert abs(meas["jaw_width_pct"].value - 90.0) < 0.05
    assert abs(meas["neck_width_pct"].value - 95.0) < 0.05
    assert abs(meas["mouth_to_nose_ratio"].value - 1.50) < 0.01
    assert abs(meas["gonial_angle_deg"].value - 118.0) < 0.05


def test_real_cv_pipeline_front_and_side_plus_occlusion_rule4() -> None:
    front = load_bgr_image(DEMO_FRONT)
    side = load_bgr_image(DEMO_SIDE)

    vis_both = analyze_images(front, side)
    assert vis_both.quality.front_detected is True
    assert vis_both.quality.side_detected is True
    assert vis_both.front_landmarks is not None
    assert vis_both.side_landmarks is not None

    ratings_both = auto_grade_from_vision(vis_both)
    assert len(ratings_both) == 96
    assert ratings_both["harm_gonial_angle"].occluded is False
    assert ratings_both["harm_nasofrontal_angle"].occluded is False

    # Now omit side profile -> Rule 4 must assign neutral fallback Tier 4 to side-only HARM/MISC/DIMO/ANGU metrics
    vis_front_only = analyze_images(front, None)
    ratings_fo = auto_grade_from_vision(vis_front_only)
    assert ratings_fo["harm_gonial_angle"].occluded is True
    assert ratings_fo["harm_gonial_angle"].tier == 4
    assert ratings_fo["harm_nasofrontal_angle"].occluded is True
    assert ratings_fo["harm_nasofrontal_angle"].tier == 4
    assert ratings_fo["misc_1f_nasal_tip"].occluded is True
    assert ratings_fo["misc_1f_nasal_tip"].tier == 4


def test_fastapi_web_studio_endpoints() -> None:
    client = TestClient(fastapi_app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "CranioCalib Studio" in r_home.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    st_json = r_status.json()
    assert st_json["demo_available"] is True
    assert len(st_json["rubrics"]) >= 2

    # Test demo analysis
    r_demo = client.post("/api/analyze-demo?rubric_id=calibrated_96_male")
    assert r_demo.status_code == 200
    payload = r_demo.json()
    orig_score = payload["report"]["true_score_4dp"]
    assert 3.0 < orig_score < 9.5
    assert len(payload["report"]["ratings"]) == 96
    assert "DETERMINISTIC LOCAL CV" in payload["prompt_packet"] or "GEOMETRY-GROUNDED" in payload["prompt_packet"]

    # Test /api/recompute after nudging gonion_l outward and overriding 1 soft-tissue tier
    edited_front = payload["vision"]["front_landmarks"]
    edited_front["points"]["gonion_l"]["x"] += 12.0
    r_recomp = client.post(
        "/api/recompute",
        json={
            "rubric_id": "calibrated_96_male",
            "front_raw_url": payload["front_raw_url"],
            "side_raw_url": payload["side_raw_url"],
            "front_landmarks": edited_front,
            "side_landmarks": payload["vision"]["side_landmarks"],
            "quality": payload["vision"]["quality"],
            "colorimetry": payload["vision"]["colorimetry"],
            "manual_tier_overrides": {"angu_ogee_curve": 2},
        },
    )
    assert r_recomp.status_code == 200
    recomp_json = r_recomp.json()
    ogee = next(x for x in recomp_json["report"]["ratings"] if x["metric_id"] == "angu_ogee_curve")
    assert ogee["tier"] == 2
    assert ogee["source"] == "manual_override"

    # Test /api/analyze multipart upload
    with DEMO_FRONT.open("rb") as f_fh, DEMO_SIDE.open("rb") as s_fh:
        r_up = client.post(
            "/api/analyze",
            files={
                "front": ("demo_front.jpg", f_fh, "image/jpeg"),
                "side": ("demo_side.jpg", s_fh, "image/jpeg"),
            },
            data={"rubric_id": "ureca_sea_east_asian_male_experimental"},
        )
    assert r_up.status_code == 200
    assert r_up.json()["rubric"]["id"] == "ureca_sea_east_asian_male_experimental"

    # Test /api/audit-ai
    r_audit = client.post(
        "/api/audit-ai",
        json={
            "rubric_id": "calibrated_96_male",
            "ai_text": payload["report"]["formatted_markdown"],
            "cv_ratings": payload["report"]["ratings"],
            "enforce_cv_locks": True,
        },
    )
    assert r_audit.status_code == 200
    assert r_audit.json()["matched_count"] == 96


def test_cli_commands_end_to_end(tmp_path: Path) -> None:
    runner = CliRunner()

    res_models = runner.invoke(cli_app, ["models"])
    assert res_models.exit_code == 0
    assert "face_landmarker" in res_models.stdout

    res_rubrics = runner.invoke(cli_app, ["rubrics"])
    assert res_rubrics.exit_code == 0
    assert "calibrated_96_male" in res_rubrics.stdout

    out_single = tmp_path / "single_out"
    res_an = runner.invoke(
        cli_app,
        [
            "analyze",
            "--front",
            str(DEMO_FRONT),
            "--side",
            str(DEMO_SIDE),
            "--out-dir",
            str(out_single),
        ],
    )
    assert res_an.exit_code == 0
    assert (out_single / "report.md").exists()
    assert (out_single / "grounded_prompt_packet.md").exists()
    assert (out_single / "analysis.json").exists()
    assert (out_single / "front_annotated.jpg").exists()
    assert (out_single / "side_annotated.jpg").exists()

    # Audit generated report via CLI
    res_aud = runner.invoke(
        cli_app,
        [
            "audit-ai",
            "--ai-file",
            str(out_single / "report.md"),
            "--front",
            str(DEMO_FRONT),
            "--side",
            str(DEMO_SIDE),
        ],
    )
    assert res_aud.exit_code == 0
    assert "96/96" in res_aud.stdout

    # Batch run on samples/ directory
    out_batch = tmp_path / "batch_out"
    res_batch = runner.invoke(
        cli_app,
        ["batch", "--input", str(REPO_ROOT / "samples"), "--out-dir", str(out_batch)],
    )
    assert res_batch.exit_code == 0
    assert (out_batch / "summary_metrics.csv").exists()
