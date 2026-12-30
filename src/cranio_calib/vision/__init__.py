"""High-level vision pipeline orchestration (front + optional side profile)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cranio_calib.vision.frontal import extract_frontal_analysis
from cranio_calib.vision.geometry import compute_anthropometry
from cranio_calib.vision.overlays import render_front_overlay, render_side_overlay
from cranio_calib.vision.profile import extract_profile_analysis
from cranio_calib.vision.schemas import (
    ColorimetrySignals,
    LandmarkSet,
    PhotoQualityReport,
    VisionAnalysisResult,
)


def load_bgr_image(path_or_bytes: str | Path | bytes) -> np.ndarray:
    if isinstance(path_or_bytes, (bytes, bytearray)):
        arr = np.frombuffer(path_or_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(str(path_or_bytes), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode input image")
    return img


def analyze_images(
    front_bgr: np.ndarray,
    side_bgr: np.ndarray | None = None,
    iris_diameter_mm: float = 11.85,
) -> VisionAnalysisResult:
    """Run full local CV extraction on frontal and optional side profile photographs."""
    front_lms, quality, colorimetry, _ = extract_frontal_analysis(
        front_bgr, iris_diameter_mm=iris_diameter_mm
    )
    side_lms: LandmarkSet | None = None
    if side_bgr is not None:
        side_lms, _ = extract_profile_analysis(side_bgr, quality)
    else:
        quality.side_provided = False
        quality.photo_limitations.append(
            "Side profile photograph omitted; profile-only metrics assigned neutral Rule 4 fallback tier"
        )

    measurements = compute_anthropometry(
        front=front_lms,
        side=side_lms,
        quality=quality,
        iris_diameter_mm=iris_diameter_mm,
    )
    return VisionAnalysisResult(
        front_landmarks=front_lms,
        side_landmarks=side_lms,
        quality=quality,
        colorimetry=colorimetry,
        measurements=measurements,
    )


def recompute_from_edited_landmarks(
    front_landmarks: LandmarkSet | None,
    side_landmarks: LandmarkSet | None,
    quality: PhotoQualityReport,
    colorimetry: ColorimetrySignals,
    iris_diameter_mm: float = 11.85,
) -> VisionAnalysisResult:
    """Recompute all anthropometric measurements instantly after manual landmark adjustments."""
    measurements = compute_anthropometry(
        front=front_landmarks,
        side=side_landmarks,
        quality=quality,
        iris_diameter_mm=iris_diameter_mm,
    )
    return VisionAnalysisResult(
        front_landmarks=front_landmarks,
        side_landmarks=side_landmarks,
        quality=quality,
        colorimetry=colorimetry,
        measurements=measurements,
    )


__all__ = [
    "VisionAnalysisResult",
    "analyze_images",
    "load_bgr_image",
    "recompute_from_edited_landmarks",
    "render_front_overlay",
    "render_side_overlay",
]
