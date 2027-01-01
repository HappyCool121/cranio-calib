"""FastAPI backend serving the CranioCalib Local Web Studio and JSON APIs."""

from __future__ import annotations

import base64
from pathlib import Path
import tempfile
from typing import Any

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field
import yaml

from cranio_calib.auto_grader import auto_grade_from_vision
from cranio_calib.local_vlm import is_mlx_vlm_available, run_local_mlx_vlm_grading
from cranio_calib.models import (
    DEFAULT_LOCAL_VLM_REPO,
    VALID_LANDMARK_BACKENDS,
    get_landmark_backend,
    get_models_status,
    set_landmark_backend,
)
from cranio_calib.prompt_packet import build_grounded_prompt_packet
from cranio_calib.rubric import RubricConfig, list_builtin_rubrics, load_rubric
from cranio_calib.scoring import (
    MetricRating,
    compute_score_report,
    parse_and_audit_ai_output,
)
from cranio_calib.vision import (
    VisionAnalysisResult,
    analyze_images,
    load_bgr_image,
    recompute_from_edited_landmarks,
    render_front_overlay,
    render_side_overlay,
)
from cranio_calib.vision.schemas import ColorimetrySignals, LandmarkSet, PhotoQualityReport

STATIC_DIR = Path(__file__).parent / "static"
SAMPLES_DIR = Path(__file__).resolve().parents[2] / "samples"


def _encode_jpg_data_url(bgr: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode image")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _decode_data_url_to_bgr(data_url: str) -> np.ndarray:
    raw = data_url.split(",", 1)[1] if "," in data_url else data_url
    img_bytes = base64.b64decode(raw)
    return load_bgr_image(img_bytes)


def _resolve_rubric(rubric_id_or_yaml: str | None = None, custom_yaml: str | None = None) -> RubricConfig:
    if custom_yaml and custom_yaml.strip():
        data = yaml.safe_load(custom_yaml)
        return RubricConfig.model_validate(data)
    if rubric_id_or_yaml:
        return load_rubric(rubric_id_or_yaml)
    return load_rubric()


def _build_session_payload(
    front_bgr: np.ndarray,
    side_bgr: np.ndarray | None,
    vision: VisionAnalysisResult,
    ratings: dict[str, MetricRating],
    rubric: RubricConfig,
    include_raw_images: bool = True,
) -> dict[str, Any]:
    report = compute_score_report(
        ratings,
        rubric=rubric,
        photo_limitations=vision.quality.photo_limitations,
    )
    prompt_packet = build_grounded_prompt_packet(vision, ratings, rubric=rubric)

    front_overlay_url = (
        _encode_jpg_data_url(render_front_overlay(front_bgr, vision.front_landmarks, vision.measurements))
        if vision.front_landmarks is not None
        else None
    )
    side_overlay_url = (
        _encode_jpg_data_url(render_side_overlay(side_bgr, vision.side_landmarks, vision.measurements))
        if (side_bgr is not None and vision.side_landmarks is not None)
        else None
    )

    payload: dict[str, Any] = {
        "landmark_backend": get_landmark_backend(),
        "rubric": {
            "id": rubric.id,
            "name": rubric.name,
            "iris_diameter_mm": rubric.iris_diameter_mm,
            "metrics": [m.model_dump() for m in rubric.metrics],
        },
        "vision": vision.model_dump(),
        "report": report.model_dump(),
        "prompt_packet": prompt_packet,
        "front_overlay_url": front_overlay_url,
        "side_overlay_url": side_overlay_url,
    }
    if include_raw_images:
        payload["front_raw_url"] = _encode_jpg_data_url(front_bgr, quality=92)
        payload["side_raw_url"] = _encode_jpg_data_url(side_bgr, quality=92) if side_bgr is not None else None
    return payload


class RecomputeRequest(BaseModel):
    rubric_id: str | None = None
    custom_rubric_yaml: str | None = None
    front_raw_url: str
    side_raw_url: str | None = None
    front_landmarks: LandmarkSet | None = None
    side_landmarks: LandmarkSet | None = None
    quality: PhotoQualityReport
    colorimetry: ColorimetrySignals
    manual_tier_overrides: dict[str, int] = Field(default_factory=dict)


class ScoreOnlyRequest(BaseModel):
    rubric_id: str | None = None
    custom_rubric_yaml: str | None = None
    ratings: list[MetricRating]
    photo_limitations: list[str] = Field(default_factory=list)


class AuditAIRequest(BaseModel):
    rubric_id: str | None = None
    custom_rubric_yaml: str | None = None
    ai_text: str
    cv_ratings: list[MetricRating] = Field(default_factory=list)
    enforce_cv_locks: bool = True


class LocalVLMRequest(BaseModel):
    rubric_id: str | None = None
    custom_rubric_yaml: str | None = None
    front_raw_url: str
    side_raw_url: str | None = None
    vision: VisionAnalysisResult
    current_ratings: list[MetricRating]
    vlm_model: str = DEFAULT_LOCAL_VLM_REPO


class LandmarkBackendRequest(BaseModel):
    backend: str


def create_app() -> FastAPI:
    app = FastAPI(
        title="CranioCalib Local Research Studio",
        version="0.1.0",
        description="Local CV landmark + monotonic 96-metric craniofacial calibration studio",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        demo_ready = (SAMPLES_DIR / "demo_front.jpg").exists()
        return {
            "models": [m.model_dump() for m in get_models_status()],
            "landmark_backend": get_landmark_backend(),
            "valid_landmark_backends": list(VALID_LANDMARK_BACKENDS),
            "mlx_vlm_available": is_mlx_vlm_available(),
            "default_vlm_repo": DEFAULT_LOCAL_VLM_REPO,
            "rubrics": list_builtin_rubrics(),
            "demo_available": demo_ready,
        }

    @app.post("/api/landmark-backend")
    def api_set_landmark_backend(req: LandmarkBackendRequest) -> dict[str, Any]:
        try:
            set_landmark_backend(req.backend)
            return api_status()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/analyze")
    async def api_analyze(
        front: UploadFile = File(...),
        side: UploadFile | None = File(default=None),
        rubric_id: str = Form(default="calibrated_96_male"),
        custom_rubric_yaml: str = Form(default=""),
        landmark_backend: str = Form(default=""),
    ) -> dict[str, Any]:
        try:
            if landmark_backend.strip():
                set_landmark_backend(landmark_backend)
            cfg = _resolve_rubric(rubric_id, custom_rubric_yaml or None)
            front_bytes = await front.read()
            front_bgr = load_bgr_image(front_bytes)
            side_bgr = None
            if side is not None and side.filename:
                side_bytes = await side.read()
                if side_bytes:
                    side_bgr = load_bgr_image(side_bytes)

            vision = analyze_images(front_bgr, side_bgr, iris_diameter_mm=cfg.iris_diameter_mm)
            ratings = auto_grade_from_vision(vision, rubric=cfg)
            return _build_session_payload(front_bgr, side_bgr, vision, ratings, cfg, include_raw_images=True)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/analyze-demo")
    def api_analyze_demo(
        rubric_id: str = "calibrated_96_male",
        include_side: bool = True,
        landmark_backend: str | None = None,
    ) -> dict[str, Any]:
        front_path = SAMPLES_DIR / "demo_front.jpg"
        side_path = SAMPLES_DIR / "demo_side.jpg"
        if not front_path.exists():
            raise HTTPException(status_code=404, detail="Demo sample front image not found in samples/")
        try:
            if landmark_backend and landmark_backend.strip():
                set_landmark_backend(landmark_backend)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        cfg = _resolve_rubric(rubric_id)
        front_bgr = load_bgr_image(front_path)
        side_bgr = load_bgr_image(side_path) if (include_side and side_path.exists()) else None
        vision = analyze_images(front_bgr, side_bgr, iris_diameter_mm=cfg.iris_diameter_mm)
        ratings = auto_grade_from_vision(vision, rubric=cfg)
        return _build_session_payload(front_bgr, side_bgr, vision, ratings, cfg, include_raw_images=True)

    @app.post("/api/recompute")
    def api_recompute(req: RecomputeRequest) -> dict[str, Any]:
        try:
            cfg = _resolve_rubric(req.rubric_id, req.custom_rubric_yaml)
            front_bgr = _decode_data_url_to_bgr(req.front_raw_url)
            side_bgr = _decode_data_url_to_bgr(req.side_raw_url) if req.side_raw_url else None

            vision = recompute_from_edited_landmarks(
                front_landmarks=req.front_landmarks,
                side_landmarks=req.side_landmarks,
                quality=req.quality,
                colorimetry=req.colorimetry,
                iris_diameter_mm=cfg.iris_diameter_mm,
            )
            ratings = auto_grade_from_vision(vision, rubric=cfg)
            by_id = cfg.metric_by_id()
            for mid, tier_val in req.manual_tier_overrides.items():
                if mid in ratings and mid in by_id:
                    mspec = by_id[mid]
                    t = max(1, min(mspec.num_tiers, int(tier_val)))
                    ratings[mid] = ratings[mid].model_copy(
                        update={
                            "tier": t,
                            "points": mspec.points_for_tier(t),
                            "source": "manual_override",
                            "locked_by_cv": False,
                            "justification": f"[MANUAL OVERRIDE] Set to Tier {t} in Web Studio ({ratings[mid].justification})",
                        }
                    )
            return _build_session_payload(
                front_bgr, side_bgr, vision, ratings, cfg, include_raw_images=False
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/score-ratings")
    def api_score_ratings(req: ScoreOnlyRequest) -> dict[str, Any]:
        try:
            cfg = _resolve_rubric(req.rubric_id, req.custom_rubric_yaml)
            rmap = {r.metric_id: r for r in req.ratings}
            rep = compute_score_report(rmap, rubric=cfg, photo_limitations=req.photo_limitations)
            return {"report": rep.model_dump()}
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/audit-ai")
    def api_audit_ai(req: AuditAIRequest) -> dict[str, Any]:
        try:
            cfg = _resolve_rubric(req.rubric_id, req.custom_rubric_yaml)
            cv_map = {r.metric_id: r for r in req.cv_ratings} if req.cv_ratings else None
            audit = parse_and_audit_ai_output(
                raw_text=req.ai_text,
                rubric=cfg,
                cv_baseline_ratings=cv_map,
                enforce_cv_locks=req.enforce_cv_locks,
            )
            return audit.model_dump()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/run-local-vlm")
    def api_run_local_vlm(req: LocalVLMRequest) -> dict[str, Any]:
        try:
            cfg = _resolve_rubric(req.rubric_id, req.custom_rubric_yaml)
            front_bgr = _decode_data_url_to_bgr(req.front_raw_url)
            side_bgr = _decode_data_url_to_bgr(req.side_raw_url) if req.side_raw_url else None
            with tempfile.TemporaryDirectory() as tmpdir:
                fp = Path(tmpdir) / "front.jpg"
                cv2.imwrite(str(fp), front_bgr)
                sp: Path | None = None
                if side_bgr is not None:
                    sp = Path(tmpdir) / "side.jpg"
                    cv2.imwrite(str(sp), side_bgr)
                cur_map = {r.metric_id: r for r in req.current_ratings}
                updated = run_local_mlx_vlm_grading(
                    front_image_path=fp,
                    side_image_path=sp,
                    vision=req.vision,
                    cv_ratings=cur_map,
                    rubric=cfg,
                    model_repo=req.vlm_model,
                )
            rep = compute_score_report(
                updated, rubric=cfg, photo_limitations=req.vision.quality.photo_limitations
            )
            pkt = build_grounded_prompt_packet(req.vision, updated, rubric=cfg)
            return {"report": rep.model_dump(), "prompt_packet": pkt}
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
