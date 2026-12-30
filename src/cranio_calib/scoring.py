"""Deterministic Step 1–5 monotonic penalty calculator and external AI response auditor."""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field

from cranio_calib.rubric import PillarId, RubricConfig, load_rubric

RatingSource = Literal[
    "cv_exact",
    "cv_signal",
    "cv_fallback",
    "occluded_fallback",
    "local_vlm",
    "external_ai",
    "manual_override",
]


class MetricRating(BaseModel):
    metric_id: str
    name: str
    pillar: PillarId
    subsection: str | None = None
    tier: int
    points: float
    max_tier: int
    source: RatingSource = "cv_fallback"
    occluded: bool = False
    locked_by_cv: bool = False
    measured_value: float | None = None
    measured_display: str | None = None
    justification: str


class PillarScoreTrace(BaseModel):
    pillar: PillarId
    raw_sum: float
    min_raw: float
    max_raw: float
    span: float
    subsection_sums: dict[str, float] = Field(default_factory=dict)
    score_10: float
    clamped_score_10: float
    penalty_factor: float
    base_weight: float
    raw_penalized_weight: float
    normalized_weight: float
    weighted_contribution: float


class ScoreReport(BaseModel):
    rubric_id: str
    rubric_name: str
    photo_limitations: list[str] = Field(default_factory=list)
    ratings: list[MetricRating]
    pillars: dict[PillarId, PillarScoreTrace]
    w_total: float
    true_score_4dp: float
    true_score_2dp: float
    rarity_label: str
    formatted_markdown: str


class ParsedAIAudit(BaseModel):
    matched_count: int
    missing_metric_ids: list[str]
    point_mismatches: list[str]
    cv_lock_overrides: list[str]
    claimed_true_score: float | None = None
    verified_ai_report: ScoreReport
    cv_hybrid_report: ScoreReport | None = None


def compute_score_report(
    ratings_by_id: dict[str, MetricRating],
    rubric: RubricConfig | None = None,
    photo_limitations: list[str] | None = None,
) -> ScoreReport:
    """Execute exact Steps 1–5 from calibrated_facial_analysis_prompt.md."""
    cfg = rubric or load_rubric()
    limitations = list(photo_limitations or [])

    ordered_ratings: list[MetricRating] = []
    for m in cfg.metrics:
        if m.id in ratings_by_id:
            r = ratings_by_id[m.id]
            exact_pts = m.points_for_tier(r.tier)
            ordered_ratings.append(
                r.model_copy(
                    update={
                        "name": m.name,
                        "pillar": m.pillar,
                        "subsection": m.subsection,
                        "points": exact_pts,
                        "max_tier": m.num_tiers,
                    }
                )
            )
        else:
            neutral_t = m.neutral_fallback_tier(cfg.pillars[m.pillar].neutral_tier)
            ordered_ratings.append(
                MetricRating(
                    metric_id=m.id,
                    name=m.name,
                    pillar=m.pillar,
                    subsection=m.subsection,
                    tier=neutral_t,
                    points=m.points_for_tier(neutral_t),
                    max_tier=m.num_tiers,
                    source="occluded_fallback",
                    occluded=True,
                    justification="[OCCLUDED/UNVERIFIED] Missing rating; assigned neutral population baseline tier.",
                )
            )

    # Step 1, 2, 3, 4 raw weights
    pillar_order: list[PillarId] = ["HARM", "MISC", "ANGU", "DIMO"]
    interim: dict[PillarId, dict] = {}
    w_total = 0.0

    for pid in pillar_order:
        pspec = cfg.pillars[pid]
        p_items = [r for r in ordered_ratings if r.pillar == pid]
        sub_sums: dict[str, float] = {}
        if pspec.subsections:
            for sub_key in pspec.subsections:
                sub_val = round(sum(r.points for r in p_items if r.subsection == sub_key), 4)
                sub_sums[sub_key] = sub_val
            raw_sum = round(sum(sub_sums.values()), 4)
        else:
            raw_sum = round(sum(r.points for r in p_items), 4)

        if raw_sum < pspec.min_raw - 1e-3 or raw_sum > pspec.max_raw + 1e-3:
            raise ValueError(
                f"Raw {pid} sum {raw_sum} outside valid bounds [{pspec.min_raw}, {pspec.max_raw}]"
            )

        # Step 2: Normalize to 0–10 (carry 4 decimal precision / full float64)
        score_10 = ((raw_sum - pspec.min_raw) / pspec.span) * 10.0

        # Step 3: Clamp to [2.5000, 8.0000] and compute continuous rational penalty factor
        s_clamped = min(cfg.penalty.clamp_max, max(cfg.penalty.clamp_min, score_10))
        pf = cfg.penalty.numerator / (s_clamped + cfg.penalty.offset)

        # Step 4: Raw penalized weight (base_weight * pf ONLY; never multiply by score_10 here)
        w_raw = pspec.base_weight * pf
        w_total += w_raw

        interim[pid] = {
            "raw_sum": raw_sum,
            "sub_sums": sub_sums,
            "score_10": score_10,
            "s_clamped": s_clamped,
            "pf": pf,
            "w_raw": w_raw,
        }

    # Normalize weights and compute Step 5 TRUE_SCORE
    pillar_traces: dict[PillarId, PillarScoreTrace] = {}
    true_score = 0.0
    for pid in pillar_order:
        pspec = cfg.pillars[pid]
        d = interim[pid]
        norm_w = d["w_raw"] / w_total
        contrib = d["score_10"] * norm_w
        true_score += contrib
        pillar_traces[pid] = PillarScoreTrace(
            pillar=pid,
            raw_sum=round(d["raw_sum"], 4),
            min_raw=pspec.min_raw,
            max_raw=pspec.max_raw,
            span=pspec.span,
            subsection_sums=d["sub_sums"],
            score_10=round(d["score_10"], 4),
            clamped_score_10=round(d["s_clamped"], 4),
            penalty_factor=round(d["pf"], 4),
            base_weight=pspec.base_weight,
            raw_penalized_weight=round(d["w_raw"], 4),
            normalized_weight=round(norm_w, 4),
            weighted_contribution=round(contrib, 4),
        )

    true_score_4dp = round(true_score, 4)
    true_score_2dp = round(true_score, 2)
    rarity = cfg.rarity_for_score(true_score_2dp)

    md = format_mandatory_output(
        cfg=cfg,
        ratings=ordered_ratings,
        pillars=pillar_traces,
        w_total=round(w_total, 4),
        true_score_4dp=true_score_4dp,
        true_score_2dp=true_score_2dp,
        rarity_label=rarity,
        photo_limitations=limitations,
    )

    return ScoreReport(
        rubric_id=cfg.id,
        rubric_name=cfg.name,
        photo_limitations=limitations,
        ratings=ordered_ratings,
        pillars=pillar_traces,
        w_total=round(w_total, 4),
        true_score_4dp=true_score_4dp,
        true_score_2dp=true_score_2dp,
        rarity_label=rarity,
        formatted_markdown=md,
    )


def _fmt_signed(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        ival = int(round(val))
        return f"+{ival}" if ival > 0 else f"{ival}"
    return f"+{val:.2f}" if val > 0 else f"{val:.2f}"


def format_mandatory_output(
    cfg: RubricConfig,
    ratings: list[MetricRating],
    pillars: dict[PillarId, PillarScoreTrace],
    w_total: float,
    true_score_4dp: float,
    true_score_2dp: float,
    rarity_label: str,
    photo_limitations: list[str],
) -> str:
    """Render the exact Section 5 Mandatory Output Structure from the prompt."""
    lines: list[str] = []
    lines.append(f"# {cfg.name} — Quantitative Evaluation Report\n")

    # Section 1: MISC with subsections
    lines.append("## 1. MISC Pillar (50 Sub-Metrics)")
    misc_trace = pillars["MISC"]
    for sub_key, sub_spec in cfg.pillars["MISC"].subsections.items():
        lines.append(f"\n### {sub_key}. {sub_spec.name}")
        for r in [x for x in ratings if x.pillar == "MISC" and x.subsection == sub_key]:
            lines.append(f"- {r.name}: Tier {r.tier} ({_fmt_signed(r.points)}) — {r.justification}")
        lines.append(
            f"**Subsection {sub_key} Subtotal:** `{_fmt_signed(misc_trace.subsection_sums[sub_key])}` "
            f"(bounds `[{_fmt_signed(sub_spec.min_raw)}, {_fmt_signed(sub_spec.max_raw)}]`)"
        )

    for idx, pid in enumerate(["ANGU", "DIMO", "HARM"], start=2):
        p_items = [x for x in ratings if x.pillar == pid]
        lines.append(f"\n## {idx}. {pid} Pillar ({len(p_items)} Sub-Metrics)\n")
        for r in p_items:
            lines.append(f"- {r.name}: Tier {r.tier} ({_fmt_signed(r.points)}) — {r.justification}")
        ptr = pillars[pid]
        lines.append(
            f"\n**{pid} Raw Subtotal:** `{ptr.raw_sum:.2f}` "
            f"(bounds `[{ptr.min_raw:.2f}, {ptr.max_raw:.2f}]`)"
        )

    # 4-Decimal Arithmetic Trace
    lines.append("\n## 5. Step-by-Step 4-Decimal Arithmetic Trace\n")
    for pid in ["HARM", "MISC", "ANGU", "DIMO"]:
        p = pillars[pid]
        lines.append(
            f"- **{pid}**: `raw = {p.raw_sum:.4f}` → `S_10 = {p.score_10:.4f}` → "
            f"`S_clamped = {p.clamped_score_10:.4f}` → `pf = {p.penalty_factor:.4f}` → "
            f"`w_raw = {p.raw_penalized_weight:.4f}` → `weight = {p.normalized_weight:.4f}` → "
            f"`contrib = {p.weighted_contribution:.4f}`"
        )
    lines.append(f"- **`W_total`**: `{w_total:.4f}`")
    lines.append(f"- **`TRUE_SCORE` (4 d.p.)**: `{true_score_4dp:.4f}`\n")

    lim_str = "; ".join(photo_limitations) if photo_limitations else "None (front and lateral views verified)"
    sub_summary = " | ".join(
        f"{k}: {_fmt_signed(misc_trace.subsection_sums[k])}"
        for k in ["1A", "1B", "1C", "1D", "1E", "1F", "1G"]
        if k in misc_trace.subsection_sums
    )

    lines.append("```text")
    lines.append(f"PHOTO LIMITATIONS: {lim_str}\n")
    lines.append("RAW PILLAR SUMS:")
    lines.append(
        f"YOUR_HARM: {pillars['HARM'].raw_sum:.2f} / {pillars['HARM'].max_raw:.2f} "
        f"(min {pillars['HARM'].min_raw:.2f})"
    )
    lines.append(
        f"YOUR_MISC: {pillars['MISC'].raw_sum:.2f} / {pillars['MISC'].max_raw:.2f} "
        f"(min {pillars['MISC'].min_raw:.2f}) [{sub_summary}]"
    )
    lines.append(
        f"YOUR_ANGU: {pillars['ANGU'].raw_sum:.2f} / {pillars['ANGU'].max_raw:.2f} "
        f"(min {pillars['ANGU'].min_raw:.2f})"
    )
    lines.append(
        f"YOUR_DIMO: {pillars['DIMO'].raw_sum:.2f} / {pillars['DIMO'].max_raw:.2f} "
        f"(min {pillars['DIMO'].min_raw:.2f})\n"
    )
    lines.append("PILLAR SCORES (0-10):")
    for pid in ["HARM", "MISC", "ANGU", "DIMO"]:
        p = pillars[pid]
        lines.append(f"{pid}: {p.score_10:.2f}/10 (pf = {p.penalty_factor:.4f})")
    lines.append("\nPOST-PENALTY WEIGHTS:")
    for pid in ["HARM", "MISC", "ANGU", "DIMO"]:
        p = pillars[pid]
        lines.append(f"{pid}_weight: {p.normalized_weight:.2f} (base {p.base_weight:.2f})")
    lines.append(f"\nTRUE_SCORE: {true_score_2dp:.2f}/10")
    lines.append(f"Looks rating: {true_score_2dp:.2f}/10 (~{rarity_label})")
    lines.append("```")

    return "\n".join(lines)


def _normalize_label(s: str) -> str:
    s = s.lower().strip().replace("+", " ").replace("’", "'")
    s = re.sub(r"[*_`]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def parse_and_audit_ai_output(
    raw_text: str,
    rubric: RubricConfig | None = None,
    cv_baseline_ratings: dict[str, MetricRating] | None = None,
    enforce_cv_locks: bool = True,
) -> ParsedAIAudit:
    """
    Parse either a JSON ratings object or a Markdown response formatted per
    calibrated_facial_analysis_prompt.md, audit arithmetic/tier hallucinations,
    and recompute deterministic TRUE_SCORE.
    """
    cfg = rubric or load_rubric()
    parsed_ratings: dict[str, MetricRating] = {}
    point_mismatches: list[str] = []
    claimed_true_score: float | None = None

    # Check if raw_text contains a claimed TRUE_SCORE
    m_true = re.search(r"TRUE_SCORE\s*:\s*([0-9]+\.[0-9]+)", raw_text)
    if m_true:
        claimed_true_score = float(m_true.group(1))

    # Try JSON first if text starts with { or contains a JSON ratings block
    stripped = raw_text.strip()
    json_obj = None
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            json_obj = json.loads(stripped)
        except json.JSONDecodeError:
            json_obj = None

    if json_obj is not None:
        items = json_obj.get("ratings", json_obj) if isinstance(json_obj, dict) else json_obj
        by_id = cfg.metric_by_id()
        if isinstance(items, dict):
            for mid, entry in items.items():
                if mid in by_id:
                    m = by_id[mid]
                    tier = int(entry["tier"]) if isinstance(entry, dict) else int(entry)
                    tier = max(1, min(m.num_tiers, tier))
                    just = (
                        str(entry.get("justification", "Imported from JSON rating."))
                        if isinstance(entry, dict)
                        else "Imported from JSON rating."
                    )
                    parsed_ratings[mid] = MetricRating(
                        metric_id=mid,
                        name=m.name,
                        pillar=m.pillar,
                        subsection=m.subsection,
                        tier=tier,
                        points=m.points_for_tier(tier),
                        max_tier=m.num_tiers,
                        source="external_ai",
                        justification=just,
                    )
        elif isinstance(items, list):
            for entry in items:
                if isinstance(entry, dict) and entry.get("metric_id") in by_id:
                    mid = entry["metric_id"]
                    m = by_id[mid]
                    tier = max(1, min(m.num_tiers, int(entry.get("tier", 4))))
                    parsed_ratings[mid] = MetricRating(
                        metric_id=mid,
                        name=m.name,
                        pillar=m.pillar,
                        subsection=m.subsection,
                        tier=tier,
                        points=m.points_for_tier(tier),
                        max_tier=m.num_tiers,
                        source="external_ai",
                        justification=str(entry.get("justification", "Imported from JSON list.")),
                    )
    else:
        # Parse Markdown bullet lines: - [Metric Name]: Tier X ([Signed Points]) — [Justification]
        # Note: some metric names appear in two pillars (Chin shape, Ramus length, Lip fullness),
        # so track current pillar context from headers as we scan top-to-bottom!
        current_pillar: PillarId | None = None
        metrics_by_pillar_and_name: dict[tuple[PillarId, str], list] = {}
        metrics_by_name: dict[str, list] = {}
        for m in cfg.metrics:
            nl = _normalize_label(m.name)
            metrics_by_pillar_and_name.setdefault((m.pillar, nl), []).append(m)
            metrics_by_name.setdefault(nl, []).append(m)

        line_re = re.compile(
            r"^\s*[-*•]\s*(?:\[)?(?P<name>[^:\]]+?)(?:\])?\s*:\s*Tier\s*(?P<tier>\d+)"
            r"(?:\s*\(\s*(?P<pts>[+\-−]?\d+(?:\.\d+)?)\s*(?:pts|points)?\s*\))?"
            r"(?:\s*(?:—|--|-|:)\s*(?P<just>.+))?$",
            re.IGNORECASE,
        )

        for raw_line in raw_text.splitlines():
            upper = raw_line.upper()
            if re.search(r"^\s*#{1,4}\s+.*\bMISC\b", upper) or "MISC PILLAR" in upper:
                current_pillar = "MISC"
            elif re.search(r"^\s*#{1,4}\s+.*\bANGU\b", upper) or "ANGU PILLAR" in upper:
                current_pillar = "ANGU"
            elif re.search(r"^\s*#{1,4}\s+.*\bDIMO\b", upper) or "DIMO PILLAR" in upper:
                current_pillar = "DIMO"
            elif re.search(r"^\s*#{1,4}\s+.*\bHARM\b", upper) or "HARM PILLAR" in upper:
                current_pillar = "HARM"

            match = line_re.match(raw_line)
            if not match:
                continue

            norm_name = _normalize_label(match.group("name"))
            tier_raw = int(match.group("tier"))
            pts_raw = match.group("pts")
            just_raw = (match.group("just") or "Imported from AI evaluation.").strip()

            candidates = []
            if current_pillar and (current_pillar, norm_name) in metrics_by_pillar_and_name:
                candidates = [
                    m
                    for m in metrics_by_pillar_and_name[(current_pillar, norm_name)]
                    if m.id not in parsed_ratings
                ]
            if not candidates and norm_name in metrics_by_name:
                candidates = [m for m in metrics_by_name[norm_name] if m.id not in parsed_ratings]

            if not candidates:
                continue

            m = candidates[0]
            clamped_tier = max(1, min(m.num_tiers, tier_raw))
            true_pts = m.points_for_tier(clamped_tier)
            if pts_raw is not None:
                claimed_pts = float(pts_raw.replace("−", "-"))
                if abs(claimed_pts - true_pts) > 0.02:
                    point_mismatches.append(
                        f"{m.pillar}.{m.name} (Tier {clamped_tier}): AI wrote {claimed_pts:+.2f}, rubric specifies {true_pts:+.2f}"
                    )

            parsed_ratings[m.id] = MetricRating(
                metric_id=m.id,
                name=m.name,
                pillar=m.pillar,
                subsection=m.subsection,
                tier=clamped_tier,
                points=true_pts,
                max_tier=m.num_tiers,
                source="external_ai",
                occluded="[OCCLUDED" in just_raw.upper(),
                justification=just_raw,
            )

    missing_ids = [m.id for m in cfg.metrics if m.id not in parsed_ratings]
    verified_ai_report = compute_score_report(parsed_ratings, rubric=cfg)

    cv_hybrid_report: ScoreReport | None = None
    cv_lock_overrides: list[str] = []
    if cv_baseline_ratings:
        merged: dict[str, MetricRating] = {}
        for m in cfg.metrics:
            cv_r = cv_baseline_ratings.get(m.id)
            ai_r = parsed_ratings.get(m.id)
            if enforce_cv_locks and cv_r and (cv_r.locked_by_cv or cv_r.occluded):
                merged[m.id] = cv_r
                if ai_r and ai_r.tier != cv_r.tier:
                    cv_lock_overrides.append(
                        f"{m.pillar}.{m.name}: AI guessed Tier {ai_r.tier}, locked CV ground-truth is Tier {cv_r.tier}"
                    )
            elif ai_r:
                merged[m.id] = ai_r
            elif cv_r:
                merged[m.id] = cv_r
        cv_hybrid_report = compute_score_report(merged, rubric=cfg)

    return ParsedAIAudit(
        matched_count=len(parsed_ratings),
        missing_metric_ids=missing_ids,
        point_mismatches=point_mismatches,
        cv_lock_overrides=cv_lock_overrides,
        claimed_true_score=claimed_true_score,
        verified_ai_report=verified_ai_report,
        cv_hybrid_report=cv_hybrid_report,
    )
