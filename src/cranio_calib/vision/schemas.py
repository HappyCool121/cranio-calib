"""Pydantic data models for landmarks, photo quality, colorimetry, and anthropometry."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LandmarkPoint(BaseModel):
    id: str
    label: str
    x: float
    y: float
    group: str = "general"
    occluded: bool = False
    editable: bool = True


class LandmarkSet(BaseModel):
    view: Literal["front", "side"]
    image_width: int
    image_height: int
    facing: Literal["front", "left", "right"] = "front"
    points: dict[str, LandmarkPoint] = Field(default_factory=dict)

    def pt(self, key: str) -> LandmarkPoint | None:
        return self.points.get(key)

    def xy(self, key: str) -> tuple[float, float] | None:
        p = self.points.get(key)
        if p is None or p.occluded:
            return None
        return (p.x, p.y)


class PhotoQualityReport(BaseModel):
    front_detected: bool = False
    side_provided: bool = False
    side_detected: bool = False
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None
    iris_diameter_px: float | None = None
    mm_per_px: float | None = None
    focal_distortion_warning: str | None = None
    pose_warnings: list[str] = Field(default_factory=list)
    expression_warnings: list[str] = Field(default_factory=list)
    occluded_regions: list[str] = Field(default_factory=list)
    photo_limitations: list[str] = Field(default_factory=list)


class ColorimetrySignals(BaseModel):
    skin_L: float = 65.0
    skin_a: float = 9.0
    skin_b: float = 16.0
    skin_ita_deg: float = 32.0
    skin_L_std: float = 6.0
    skin_a_std: float = 2.5
    blemish_outlier_pct: float = 1.2
    mole_spot_count: float = 1.0
    skin_laplacian_roughness: float = 2.4
    nasolabial_fold_gradient: float = 12.0
    periorbital_delta_L: float = 4.0
    tear_trough_gradient: float = 12.0
    sclera_L: float = 78.0
    sclera_a: float = 2.0
    sclera_b: float = 4.0
    sclera_whiteness_index: float = 78.0
    iris_L: float = 38.0
    iris_chroma: float = 12.0
    iris_coolness_index: float = 0.0
    lip_delta_a: float = 11.0
    lip_smoothness_std: float = 5.5
    brow_contrast_delta_L: float = 28.0
    lash_contrast_delta_L: float = 30.0
    hair_L: float = 24.0
    glabellar_brow_fraction: float = 0.01
    nostril_dark_fraction: float = 0.03
    lower_jaw_shadow_gradient: float = 14.0
    cheek_ogee_gradient: float = 8.0
    stubble_delta_L: float = 2.0
    # 3D pose-normalized & silhouette angularity / leanness / dimorphism signals
    orbital_depth_3d_pct: float = 10.5
    midface_projection_3d_pct: float = 36.0
    submalar_concavity_3d_pct: float = 9.5
    cheek_silhouette_concavity_pct: float = 0.0
    mandibular_border_contrast: float = 10.0
    gonial_corner_sharpness: float = 45.0
    submental_leanness_index: float = 52.0


class MeasurementValue(BaseModel):
    key: str
    label: str
    value: float | None = None
    unit: str = ""
    display: str = "[OCCLUDED/UNVERIFIED]"
    ideal_display: str = ""
    view: Literal["front", "side", "both"] = "front"
    occluded: bool = False
    notes: str = ""


class VisionAnalysisResult(BaseModel):
    front_landmarks: LandmarkSet | None = None
    side_landmarks: LandmarkSet | None = None
    quality: PhotoQualityReport
    colorimetry: ColorimetrySignals
    measurements: dict[str, MeasurementValue] = Field(default_factory=dict)
