"""Unit tests verifying 100% mathematical fidelity to calibrated_facial_analysis_prompt.md."""

from __future__ import annotations

from cranio_calib.rubric import load_rubric
from cranio_calib.scoring import MetricRating, compute_score_report, parse_and_audit_ai_output


def test_rubric_exact_96_metrics_and_bounds() -> None:
    cfg = load_rubric()
    assert len(cfg.metrics) == 96
    assert len([m for m in cfg.metrics if m.pillar == "MISC"]) == 50
    assert len([m for m in cfg.metrics if m.pillar == "ANGU"]) == 9
    assert len([m for m in cfg.metrics if m.pillar == "DIMO"]) == 11
    assert len([m for m in cfg.metrics if m.pillar == "HARM"]) == 26


def test_prompt_rule_2_population_baselines() -> None:
    """Verify every calibration checkpoint stated in Rule 2 of calibrated_facial_analysis_prompt.md."""
    cfg = load_rubric()

    # Check 5.0/10 raw midpoints from Rule 2:
    # HARM 5.0/10 raw = -10.09
    assert round(cfg.pillars["HARM"].min_raw + 0.5 * cfg.pillars["HARM"].span, 2) == -10.09
    # MISC 5.0/10 raw = +285.50
    assert round(cfg.pillars["MISC"].min_raw + 0.5 * cfg.pillars["MISC"].span, 2) == 285.50
    # ANGU 5.0/10 raw = +84.43
    assert round(cfg.pillars["ANGU"].min_raw + 0.5 * cfg.pillars["ANGU"].span, 2) == 84.43
    # DIMO 5.0/10 raw = +26.28
    assert round(cfg.pillars["DIMO"].min_raw + 0.5 * cfg.pillars["DIMO"].span, 2) == 26.28

    # Check "Tier 3 across all HARM items equals 7.28/10"
    t3_harm_ratings = {
        m.id: MetricRating(
            metric_id=m.id,
            name=m.name,
            pillar=m.pillar,
            subsection=m.subsection,
            tier=3 if m.pillar == "HARM" else m.neutral_fallback_tier(),
            points=m.points_for_tier(3 if m.pillar == "HARM" else m.neutral_fallback_tier()),
            max_tier=m.num_tiers,
            justification="Test",
        )
        for m in cfg.metrics
    }
    rep_t3 = compute_score_report(t3_harm_ratings, rubric=cfg)
    assert round(rep_t3.pillars["HARM"].score_10, 2) == 7.28

    # Check "Tier 2 across all HARM items equals 9.05/10"
    t2_harm_ratings = {
        m.id: MetricRating(
            metric_id=m.id,
            name=m.name,
            pillar=m.pillar,
            subsection=m.subsection,
            tier=2 if m.pillar == "HARM" else m.neutral_fallback_tier(),
            points=m.points_for_tier(2 if m.pillar == "HARM" else m.neutral_fallback_tier()),
            max_tier=m.num_tiers,
            justification="Test",
        )
        for m in cfg.metrics
    }
    rep_t2 = compute_score_report(t2_harm_ratings, rubric=cfg)
    assert round(rep_t2.pillars["HARM"].score_10, 2) == 9.05

    # Check "All Tier 4 DIMO = 4.91/10"
    rep_neutral = compute_score_report({}, rubric=cfg)
    assert round(rep_neutral.pillars["DIMO"].score_10, 2) == 4.91


def test_global_strict_monotonicity_and_extremes() -> None:
    cfg = load_rubric()

    # All Tier 1 => 10.00/10, pf = 1.0000, weights = 0.32, 0.26, 0.22, 0.20
    all_t1 = {
        m.id: MetricRating(
            metric_id=m.id,
            name=m.name,
            pillar=m.pillar,
            subsection=m.subsection,
            tier=1,
            points=m.points_for_tier(1),
            max_tier=m.num_tiers,
            justification="Ideal",
        )
        for m in cfg.metrics
    }
    rep_max = compute_score_report(all_t1, rubric=cfg)
    assert rep_max.true_score_4dp == 10.0000
    assert rep_max.pillars["HARM"].penalty_factor == 1.0000
    assert rep_max.pillars["HARM"].normalized_weight == 0.3200

    # All worst tier => 0.00/10, pf = 3.0000
    all_worst = {
        m.id: MetricRating(
            metric_id=m.id,
            name=m.name,
            pillar=m.pillar,
            subsection=m.subsection,
            tier=m.num_tiers,
            points=m.points_for_tier(m.num_tiers),
            max_tier=m.num_tiers,
            justification="Worst",
        )
        for m in cfg.metrics
    }
    rep_min = compute_score_report(all_worst, rubric=cfg)
    assert rep_min.true_score_4dp == 0.0000
    assert rep_min.pillars["HARM"].penalty_factor == 3.0000

    # Verify strict monotonicity when improving any single metric from Tier 5 -> 4 -> 3 -> 2 -> 1
    current = {
        m.id: MetricRating(
            metric_id=m.id,
            name=m.name,
            pillar=m.pillar,
            subsection=m.subsection,
            tier=min(5, m.num_tiers),
            points=m.points_for_tier(min(5, m.num_tiers)),
            max_tier=m.num_tiers,
            justification="Base",
        )
        for m in cfg.metrics
    }
    prev_score = compute_score_report(current, rubric=cfg).true_score_4dp
    for m in cfg.metrics:
        if m.points_for_tier(1) > current[m.id].points:
            current[m.id] = current[m.id].model_copy(
                update={"tier": 1, "points": m.points_for_tier(1)}
            )
            next_score = compute_score_report(current, rubric=cfg).true_score_4dp
            assert next_score > prev_score, f"Non-monotonic jump on {m.id}: {prev_score} -> {next_score}"
            prev_score = next_score


def test_markdown_roundtrip_and_ai_auditor() -> None:
    cfg = load_rubric()
    rep = compute_score_report({}, rubric=cfg)
    # Round-trip parse our own formatted mandatory output markdown
    audit = parse_and_audit_ai_output(rep.formatted_markdown, rubric=cfg)
    assert audit.matched_count == 96
    assert audit.missing_metric_ids == []
    assert audit.point_mismatches == []
    assert audit.verified_ai_report.true_score_4dp == rep.true_score_4dp

    # Now simulate an AI hallucinating wrong points (+20 instead of +6.18 on Jaw Width) and wrong TRUE_SCORE
    corrupted = rep.formatted_markdown.replace(
        "- Jaw Width: Tier 4 (+6.18)", "- Jaw Width: Tier 4 (+20.00)"
    ).replace(f"TRUE_SCORE: {rep.true_score_2dp:.2f}/10", "TRUE_SCORE: 8.99/10")
    audit_bad = parse_and_audit_ai_output(corrupted, rubric=cfg)
    assert len(audit_bad.point_mismatches) == 1
    assert audit_bad.claimed_true_score == 8.99
    assert audit_bad.verified_ai_report.true_score_4dp == rep.true_score_4dp
