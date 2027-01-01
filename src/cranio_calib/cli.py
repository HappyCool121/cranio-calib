"""Typer CLI for CranioCalib (single analysis, batch URECA dataset runner, AI auditor, Web Studio)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Annotated

import cv2
from rich.console import Console
from rich.table import Table
import typer
import uvicorn

from cranio_calib.auto_grader import auto_grade_from_vision
from cranio_calib.local_vlm import run_local_mlx_vlm_grading
from cranio_calib.models import DEFAULT_LOCAL_VLM_REPO, ensure_core_cv_models, get_models_status
from cranio_calib.prompt_packet import build_grounded_prompt_packet
from cranio_calib.rubric import list_builtin_rubrics, load_rubric
from cranio_calib.scoring import compute_score_report, parse_and_audit_ai_output
from cranio_calib.vision import (
    analyze_images,
    load_bgr_image,
    render_front_overlay,
    render_side_overlay,
)

app = typer.Typer(
    name="cranio-calib",
    help="Local CV craniofacial anthropometry & 96-metric monotonic calibration engine.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def analyze(
    front: Annotated[Path, typer.Option("--front", "-f", exists=True, help="Neutral Front View photo")],
    side: Annotated[Path | None, typer.Option("--side", "-s", exists=True, help="Neutral Lateral Side Profile photo")] = None,
    rubric: Annotated[str | None, typer.Option("--rubric", "-r", help="Built-in rubric ID or path to custom YAML/JSON")] = None,
    mode: Annotated[str, typer.Option("--mode", "-m", help="Grading mode: 'cv' (instant deterministic) or 'local-vlm' (offline Apple MLX VLM)")] = "cv",
    out_dir: Annotated[Path | None, typer.Option("--out-dir", "-o", help="Directory to write report.md, grounded_prompt_packet.md, analysis.json, and overlays")] = None,
    vlm_model: Annotated[str, typer.Option("--vlm-model", help="HuggingFace repo ID for Apple MLX VLM")] = DEFAULT_LOCAL_VLM_REPO,
) -> None:
    """Analyze front (+ optional side) reference photographs and compute the 96-metric TRUE_SCORE."""
    cfg = load_rubric(rubric)
    front_bgr = load_bgr_image(front)
    side_bgr = load_bgr_image(side) if side else None

    vision = analyze_images(front_bgr, side_bgr, iris_diameter_mm=cfg.iris_diameter_mm)
    ratings = auto_grade_from_vision(vision, rubric=cfg)

    if mode.lower() == "local-vlm":
        console.print(f"[cyan]Running offline MLX VLM pass ({vlm_model}) on soft-tissue metrics…[/cyan]")
        ratings = run_local_mlx_vlm_grading(
            front_image_path=front,
            side_image_path=side,
            vision=vision,
            cv_ratings=ratings,
            rubric=cfg,
            model_repo=vlm_model,
        )

    report = compute_score_report(
        ratings, rubric=cfg, photo_limitations=vision.quality.photo_limitations
    )
    prompt_packet = build_grounded_prompt_packet(vision, ratings, rubric=cfg)

    # Rich summary output
    m_table = Table(title=f"CranioCalib Anthropometry — {cfg.name}")
    m_table.add_column("Measurement", style="bold")
    m_table.add_column("View")
    m_table.add_column("Measured", style="cyan")
    m_table.add_column("Ideal Anchor", style="dim")
    for mv in list(vision.measurements.values())[:20]:
        m_table.add_row(mv.label, mv.view, mv.display, mv.ideal_display)
    console.print(m_table)

    p_table = Table(title="Monotonic Step 1–5 Pillar Breakdown")
    p_table.add_column("Pillar", style="bold")
    p_table.add_column("Raw Sum", justify="right")
    p_table.add_column("0–10 Score", justify="right", style="cyan")
    p_table.add_column("Penalty pf", justify="right")
    p_table.add_column("Base → Post Weight", justify="right")
    for pid in ["HARM", "MISC", "ANGU", "DIMO"]:
        p = report.pillars[pid]
        p_table.add_row(
            pid,
            f"{p.raw_sum:+.2f} / {p.max_raw:.2f}",
            f"{p.score_10:.2f}/10",
            f"{p.penalty_factor:.4f}",
            f"{p.base_weight:.2f} → {p.normalized_weight:.4f}",
        )
    console.print(p_table)
    console.print(
        f"[bold green]TRUE_SCORE:[/bold green] {report.true_score_2dp:.2f}/10 "
        f"(4-d.p.: {report.true_score_4dp:.4f}) — [bold]{report.rarity_label}[/bold]"
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.md").write_text(report.formatted_markdown, encoding="utf-8")
        (out_dir / "grounded_prompt_packet.md").write_text(prompt_packet, encoding="utf-8")
        (out_dir / "analysis.json").write_text(
            json.dumps(
                {
                    "rubric_id": cfg.id,
                    "vision": vision.model_dump(),
                    "report": report.model_dump(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if vision.front_landmarks:
            cv2.imwrite(
                str(out_dir / "front_annotated.jpg"),
                render_front_overlay(front_bgr, vision.front_landmarks, vision.measurements),
            )
        if side_bgr is not None and vision.side_landmarks:
            cv2.imwrite(
                str(out_dir / "side_annotated.jpg"),
                render_side_overlay(side_bgr, vision.side_landmarks, vision.measurements),
            )
        console.print(f"[dim]Saved report, prompt packet, JSON, and overlays to {out_dir}[/dim]")


@app.command("batch")
def batch_run(
    input_path: Annotated[Path, typer.Option("--input", "-i", exists=True, help="Directory of *_front.{jpg,png} pairs OR CSV manifest (subject_id,front,side)")],
    out_dir: Annotated[Path, typer.Option("--out-dir", "-o", help="Output directory for per-subject artifacts and summary_metrics.csv")],
    rubric: Annotated[str | None, typer.Option("--rubric", "-r", help="Rubric ID or YAML path")] = None,
) -> None:
    """Batch-evaluate a dataset of subjects for URECA research benchmarking and export summary_metrics.csv."""
    cfg = load_rubric(rubric)
    subjects: list[tuple[str, Path, Path | None]] = []

    if input_path.is_file() and input_path.suffix.lower() == ".csv":
        with input_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                sid = row["subject_id"].strip()
                fp = (input_path.parent / row["front"].strip()).resolve()
                sp_raw = (row.get("side") or "").strip()
                sp = (input_path.parent / sp_raw).resolve() if sp_raw else None
                subjects.append((sid, fp, sp if (sp and sp.exists()) else None))
    else:
        for fp in sorted(input_path.glob("*front*.*")):
            if fp.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            sid = fp.stem.replace("_front", "").replace("-front", "").replace("front", "subject")
            side_candidates = [
                fp.with_name(fp.name.replace("front", "side")),
                fp.with_name(fp.name.replace("Front", "Side")),
            ]
            sp = next((c for c in side_candidates if c.exists() and c != fp), None)
            subjects.append((sid, fp, sp))

    if not subjects:
        console.print("[red]No subjects found in input.[/red]")
        raise typer.Exit(code=1)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []

    for sid, fp, sp in subjects:
        sub_dir = out_dir / sid
        sub_dir.mkdir(parents=True, exist_ok=True)
        fbgr = load_bgr_image(fp)
        sbgr = load_bgr_image(sp) if sp else None
        vis = analyze_images(fbgr, sbgr, iris_diameter_mm=cfg.iris_diameter_mm)
        rat = auto_grade_from_vision(vis, rubric=cfg)
        rep = compute_score_report(rat, rubric=cfg, photo_limitations=vis.quality.photo_limitations)

        (sub_dir / "report.md").write_text(rep.formatted_markdown, encoding="utf-8")
        (sub_dir / "grounded_prompt_packet.md").write_text(
            build_grounded_prompt_packet(vis, rat, rubric=cfg), encoding="utf-8"
        )
        if vis.front_landmarks:
            cv2.imwrite(
                str(sub_dir / "front_annotated.jpg"),
                render_front_overlay(fbgr, vis.front_landmarks, vis.measurements),
            )
        if sbgr is not None and vis.side_landmarks:
            cv2.imwrite(
                str(sub_dir / "side_annotated.jpg"),
                render_side_overlay(sbgr, vis.side_landmarks, vis.measurements),
            )

        row: dict[str, object] = {
            "subject_id": sid,
            "side_provided": bool(sp),
            "true_score_4dp": rep.true_score_4dp,
            "true_score_2dp": rep.true_score_2dp,
            "HARM_10": rep.pillars["HARM"].score_10,
            "MISC_10": rep.pillars["MISC"].score_10,
            "ANGU_10": rep.pillars["ANGU"].score_10,
            "DIMO_10": rep.pillars["DIMO"].score_10,
        }
        for mk, mv in vis.measurements.items():
            row[mk] = mv.value if not mv.occluded else ""
        summary_rows.append(row)
        console.print(f"  [green]✓[/green] {sid}: TRUE_SCORE = {rep.true_score_2dp:.2f}/10")

    csv_path = out_dir / "summary_metrics.csv"
    fieldnames = list(summary_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    console.print(f"[bold green]Batch complete:[/bold green] {len(summary_rows)} subjects → {csv_path}")


@app.command("audit-ai")
def audit_ai(
    ai_file: Annotated[Path, typer.Option("--ai-file", "-a", exists=True, help="Markdown or JSON file output by external AI")],
    front: Annotated[Path | None, typer.Option("--front", "-f", exists=True, help="Optional Front View photo for CV lock grounding")] = None,
    side: Annotated[Path | None, typer.Option("--side", "-s", exists=True, help="Optional Side Profile photo for CV lock grounding")] = None,
    rubric: Annotated[str | None, typer.Option("--rubric", "-r", help="Rubric ID or YAML path")] = None,
    enforce_cv_locks: Annotated[bool, typer.Option("--enforce-cv-locks/--no-enforce-cv-locks")] = True,
) -> None:
    """Audit an external AI's 96-metric response for point/arithmetic drift and geometric hallucinations."""
    cfg = load_rubric(rubric)
    cv_ratings = None
    if front is not None:
        vis = analyze_images(
            load_bgr_image(front),
            load_bgr_image(side) if side else None,
            iris_diameter_mm=cfg.iris_diameter_mm,
        )
        cv_ratings = auto_grade_from_vision(vis, rubric=cfg)

    raw_text = ai_file.read_text(encoding="utf-8")
    audit = parse_and_audit_ai_output(
        raw_text=raw_text,
        rubric=cfg,
        cv_baseline_ratings=cv_ratings,
        enforce_cv_locks=enforce_cv_locks,
    )
    console.print(f"Matched sub-metrics: [bold]{audit.matched_count}/96[/bold] (missing: {len(audit.missing_metric_ids)})")
    console.print(f"AI Claimed TRUE_SCORE: [yellow]{audit.claimed_true_score}[/yellow]")
    console.print(f"Arithmetic-Verified AI TRUE_SCORE: [cyan]{audit.verified_ai_report.true_score_2dp:.2f}/10[/cyan] ({audit.verified_ai_report.true_score_4dp:.4f})")
    if audit.cv_hybrid_report:
        console.print(f"CV-Grounded Hybrid TRUE_SCORE: [bold green]{audit.cv_hybrid_report.true_score_2dp:.2f}/10[/bold green] ({audit.cv_hybrid_report.true_score_4dp:.4f})")
    for mismatch in audit.point_mismatches:
        console.print(f"  [red]Point Mismatch:[/red] {mismatch}")
    for ov in audit.cv_lock_overrides[:15]:
        console.print(f"  [yellow]CV Override:[/yellow] {ov}")


@app.command()
def models(
    download_cv: Annotated[bool, typer.Option("--download-cv", help="Ensure MediaPipe, BiSeNet & Dual 384px DSNT ONNX models are downloaded")] = False,
) -> None:
    """Check local CV and optional Apple MLX VLM model status."""
    if download_cv:
        ensure_core_cv_models()
    tbl = Table(title="CranioCalib Local Model Registry")
    tbl.add_column("Key", style="bold")
    tbl.add_column("Model")
    tbl.add_column("Cached")
    tbl.add_column("Size (MB)", justify="right")
    tbl.add_column("Details")
    for st in get_models_status():
        tbl.add_row(
            st.key,
            st.name,
            "[green]Yes[/green]" if st.cached else "[yellow]No[/yellow]",
            f"{st.size_mb:.2f}" if st.size_mb else "—",
            st.detail,
        )
    console.print(tbl)


@app.command()
def rubrics(
    validate: Annotated[Path | None, typer.Option("--validate", exists=True, help="Validate a custom YAML/JSON rubric file")] = None,
) -> None:
    """List built-in YAML rubric profiles or validate a custom URECA rubric config."""
    if validate is not None:
        cfg = load_rubric(validate)
        console.print(f"[green]✓ Valid rubric:[/green] {cfg.id} — {cfg.name} ({len(cfg.metrics)} metrics)")
        return
    tbl = Table(title="Available Rubric Profiles")
    tbl.add_column("ID", style="bold cyan")
    tbl.add_column("Name")
    tbl.add_column("Profile")
    tbl.add_column("Metrics", justify="right")
    for r in list_builtin_rubrics():
        tbl.add_row(r["id"], r["name"], r["subject_profile"], r["num_metrics"])
    console.print(tbl)


@app.command()
def studio(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p")] = 8765,
) -> None:
    """Launch the interactive CranioCalib Local Web Studio in your browser."""
    console.print(f"[bold green]Starting CranioCalib Local Web Studio at http://{host}:{port}[/bold green]")
    uvicorn.run("cranio_calib.server:app", host=host, port=port, reload=False)
