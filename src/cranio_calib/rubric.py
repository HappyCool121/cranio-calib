"""Modular rubric configuration loader and invariant validator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

PillarId = Literal["HARM", "MISC", "ANGU", "DIMO"]
RequiredView = Literal["front", "side", "both"]
Modality = Literal["geometric", "colorimetric", "morphological"]

DEFAULT_CONFIG_DIR = Path(__file__).parent / "configs"
DEFAULT_RUBRIC_PATH = DEFAULT_CONFIG_DIR / "calibrated_96_male.yaml"


class PenaltyConfig(BaseModel):
    clamp_min: float = 2.5000
    clamp_max: float = 8.0000
    numerator: float = 8.2500
    offset: float = 0.2500


class SubsectionSpec(BaseModel):
    name: str
    max_raw: float
    min_raw: float


class PillarSpec(BaseModel):
    name: str
    base_weight: float
    max_raw: float
    min_raw: float
    span: float
    neutral_tier: int = 4
    subsections: dict[str, SubsectionSpec] = Field(default_factory=dict)


class RarityBand(BaseModel):
    min: float
    max: float
    label: str


class MetricSpec(BaseModel):
    id: str
    name: str
    pillar: PillarId
    subsection: str | None = None
    tiers: list[float]
    required_view: RequiredView = "front"
    modality: Modality = "morphological"
    measurement_key: str | None = None
    ideal_range: tuple[float, float] | None = None
    unit: str | None = None
    ideal_anchor: str

    @property
    def num_tiers(self) -> int:
        return len(self.tiers)

    def points_for_tier(self, tier: int) -> float:
        if tier < 1 or tier > len(self.tiers):
            raise ValueError(
                f"Tier {tier} out of bounds for metric '{self.id}' (1..{len(self.tiers)})"
            )
        return float(self.tiers[tier - 1])

    def neutral_fallback_tier(self, pillar_default: int = 4) -> int:
        """Rule 4 neutral fallback tier for occluded or unverified anatomy."""
        n = len(self.tiers)
        if self.pillar == "MISC":
            if n == 3:
                return 2
            if n == 4:
                return 3
            return min(4, n)
        return min(pillar_default, n)


class RubricConfig(BaseModel):
    id: str
    name: str
    version: str = "1.0.0"
    subject_profile: str = "adult_male"
    iris_diameter_mm: float = 11.85
    penalty: PenaltyConfig = Field(default_factory=PenaltyConfig)
    pillars: dict[PillarId, PillarSpec]
    rarity_bands: list[RarityBand]
    metrics: list[MetricSpec]

    @model_validator(mode="after")
    def validate_invariants(self) -> "RubricConfig":
        ids = [m.id for m in self.metrics]
        if len(ids) != len(set(ids)):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"Duplicate metric IDs in rubric: {dupes}")

        total_base_weight = sum(p.base_weight for p in self.pillars.values())
        if abs(total_base_weight - 1.0) > 1e-6:
            raise ValueError(f"Pillar base weights must sum to 1.0, got {total_base_weight}")

        for pillar_id, p_spec in self.pillars.items():
            if abs((p_spec.max_raw - p_spec.min_raw) - p_spec.span) > 1e-2:
                raise ValueError(
                    f"Pillar {pillar_id} span {p_spec.span} != max-min ({p_spec.max_raw - p_spec.min_raw})"
                )
            p_metrics = [m for m in self.metrics if m.pillar == pillar_id]
            if not p_metrics:
                raise ValueError(f"Pillar {pillar_id} has zero metrics")

            for m in p_metrics:
                # Verify monotonic non-increasing tier points (Tier 1 >= Tier 2 >= ...)
                for idx in range(len(m.tiers) - 1):
                    if m.tiers[idx] < m.tiers[idx + 1]:
                        raise ValueError(
                            f"Metric {m.id} tiers are not monotonically non-increasing: {m.tiers}"
                        )

            calc_max = round(sum(m.tiers[0] for m in p_metrics), 2)
            calc_min = round(sum(m.tiers[-1] for m in p_metrics), 2)
            if abs(calc_max - p_spec.max_raw) > 1e-2:
                raise ValueError(
                    f"Pillar {pillar_id} max_raw mismatch: config={p_spec.max_raw}, sum(T1)={calc_max}"
                )
            if abs(calc_min - p_spec.min_raw) > 1e-2:
                raise ValueError(
                    f"Pillar {pillar_id} min_raw mismatch: config={p_spec.min_raw}, sum(Tworst)={calc_min}"
                )

            for sub_id, sub_spec in p_spec.subsections.items():
                sub_metrics = [m for m in p_metrics if m.subsection == sub_id]
                sub_max = round(sum(m.tiers[0] for m in sub_metrics), 2)
                sub_min = round(sum(m.tiers[-1] for m in sub_metrics), 2)
                if abs(sub_max - sub_spec.max_raw) > 1e-2 or abs(sub_min - sub_spec.min_raw) > 1e-2:
                    raise ValueError(
                        f"Subsection {pillar_id}.{sub_id} bounds mismatch: "
                        f"expected [{sub_spec.min_raw}, {sub_spec.max_raw}], got [{sub_min}, {sub_max}]"
                    )
        return self

    def metric_by_id(self) -> dict[str, MetricSpec]:
        return {m.id: m for m in self.metrics}

    def rarity_for_score(self, true_score: float) -> str:
        for band in self.rarity_bands:
            if band.min <= true_score < band.max:
                return band.label
        if true_score >= 9.0:
            return self.rarity_bands[-1].label
        return self.rarity_bands[0].label


def load_rubric(path: str | Path | None = None) -> RubricConfig:
    """Load and validate a YAML or JSON rubric configuration."""
    target = Path(path) if path is not None else DEFAULT_RUBRIC_PATH
    if not target.exists():
        candidate = DEFAULT_CONFIG_DIR / f"{target.stem}.yaml"
        if candidate.exists():
            target = candidate
        else:
            raise FileNotFoundError(f"Rubric config not found: {target}")
    raw_text = target.read_text(encoding="utf-8")
    if target.suffix.lower() == ".json":
        data = json.loads(raw_text)
    else:
        data = yaml.safe_load(raw_text)
    return RubricConfig.model_validate(data)


def list_builtin_rubrics() -> list[dict[str, str]]:
    """Return metadata for all built-in rubric configs."""
    items: list[dict[str, str]] = []
    for p in sorted(DEFAULT_CONFIG_DIR.glob("*.yaml")):
        cfg = load_rubric(p)
        items.append(
            {
                "id": cfg.id,
                "name": cfg.name,
                "subject_profile": cfg.subject_profile,
                "num_metrics": str(len(cfg.metrics)),
                "path": str(p),
            }
        )
    return items
