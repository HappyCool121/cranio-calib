"""Optional 100% offline Apple Silicon MLX VLM grader for soft-tissue and morphological metrics."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re

from cranio_calib.models import DEFAULT_LOCAL_VLM_REPO
from cranio_calib.rubric import RubricConfig, load_rubric
from cranio_calib.scoring import MetricRating
from cranio_calib.vision.schemas import VisionAnalysisResult


def is_mlx_vlm_available() -> bool:
    return importlib.util.find_spec("mlx_vlm") is not None


def run_local_mlx_vlm_grading(
    front_image_path: str | Path,
    side_image_path: str | Path | None,
    vision: VisionAnalysisResult,
    cv_ratings: dict[str, MetricRating],
    rubric: RubricConfig | None = None,
    model_repo: str = DEFAULT_LOCAL_VLM_REPO,
    max_tokens: int = 2200,
) -> dict[str, MetricRating]:
    """
    Use a small quantized Apple Silicon VLM (default: mlx-community/Qwen2.5-VL-3B-Instruct-4bit)
    to grade non-locked soft-tissue, dermal, and morphological metrics locally while preserving
    exact CV-locked geometric tiers and Rule 4 occlusion fallbacks.
    """
    if not is_mlx_vlm_available():
        raise RuntimeError(
            "Optional local VLM package `mlx-vlm` is not installed in `.venv`. "
            "Install it on Apple Silicon with: `uv sync --extra vlm`"
        )

    import mlx_vlm  # type: ignore[import-not-found]
    from mlx_vlm.prompt_utils import apply_chat_template  # type: ignore[import-not-found]

    cfg = rubric or load_rubric()

    # Collect only unlocked, non-occluded soft-tissue / colorimetric metrics for VLM inspection
    target_metrics = [
        m
        for m in cfg.metrics
        if not (cv_ratings.get(m.id) and (cv_ratings[m.id].locked_by_cv or cv_ratings[m.id].occluded))
    ]
    if not target_metrics:
        return dict(cv_ratings)

    model, processor = mlx_vlm.load(model_repo)
    img_paths = [str(front_image_path)]
    if side_image_path is not None and Path(side_image_path).exists():
        img_paths.append(str(side_image_path))

    metric_lines = [
        f'- "{m.id}" ({m.pillar} - {m.name}): choose integer tier 1..{m.num_tiers} '
        f'(1=best, {min(4, m.num_tiers)}=population average, {m.num_tiers}=worst). Ideal: {m.ideal_anchor}'
        for m in target_metrics
    ]
    prompt = (
        "You are an objective craniofacial morphology evaluator calibrating soft-tissue and skin metrics "
        "where population average = Tier 4 (do NOT inflate; apply conservative tie-breaking). "
        "Inspect the reference photo(s) and return ONLY valid JSON mapping each metric_id to "
        '{"tier": <int>, "justification": "<concise 1-sentence visual observation>"}.\n\n'
        "Metrics to rate:\n" + "\n".join(metric_lines)
    )

    formatted_prompt = apply_chat_template(
        processor, model.config, prompt, num_images=len(img_paths)
    )
    gen_out = mlx_vlm.generate(
        model,
        processor,
        formatted_prompt,
        image=img_paths,
        max_tokens=max_tokens,
        temperature=0.0,
        verbose=False,
    )
    raw_text = gen_out.text if hasattr(gen_out, "text") else str(gen_out)

    # Extract JSON object from model output
    updated = dict(cv_ratings)
    m_json = re.search(r"\{[\s\S]*\}", raw_text)
    if not m_json:
        return updated

    try:
        parsed = json.loads(m_json.group(0))
    except json.JSONDecodeError:
        return updated

    by_id = {m.id: m for m in target_metrics}
    if isinstance(parsed, dict):
        for mid, val in parsed.items():
            if mid not in by_id:
                continue
            mspec = by_id[mid]
            if isinstance(val, dict):
                t = int(val.get("tier", mspec.neutral_fallback_tier()))
                just = str(val.get("justification", "Evaluated by local MLX VLM."))
            elif isinstance(val, (int, float)):
                t = int(val)
                just = "Evaluated by local MLX VLM."
            else:
                continue
            t = max(1, min(mspec.num_tiers, t))
            updated[mid] = MetricRating(
                metric_id=mid,
                name=mspec.name,
                pillar=mspec.pillar,
                subsection=mspec.subsection,
                tier=t,
                points=mspec.points_for_tier(t),
                max_tier=mspec.num_tiers,
                source="local_vlm",
                occluded=False,
                locked_by_cv=False,
                justification=f"[LOCAL-VLM] {just}",
            )

    return updated
