# CranioCalib — Local Craniofacial Anthropometry & 96-Metric Calibration Studio

**CranioCalib** is a local-first computer-vision and quantitative scoring workbench built to complement [`docs/calibrated_facial_analysis_prompt.md`](docs/calibrated_facial_analysis_prompt.md) for URECA student-led craniofacial research.

General-purpose Vision-Language Models (VLMs) tokenize photographs into coarse image patches without regressing pixel-accurate coordinates, physical iris scale, or 3D head pose—causing geometric hallucination, halo/horn generalization, and arithmetic drift across multi-pillar rubrics. **CranioCalib** decouples objective geometry from subjective soft-tissue morphology using two lightweight local CV models (`~54 MB` total, `<350 ms` on Apple Silicon) plus an optional offline Apple MLX VLM (`~1.9 GB` 4-bit) and a deterministic 4-decimal monotonic calculator.

---

## Architecture & Small Local Models

1. **MediaPipe Face Landmarker (`face_landmarker.task`, `3.6 MB`, float16)**
   - Regresses **478 3D facial landmarks** + **10 dedicated iris rim/center landmarks** (`468..477`), **52 facial expression blendshapes** (detecting squinting, smiling, or jaw opening), and the **4×4 3D facial transformation matrix** (`yaw`, `pitch`, `roll`).
   - Calibrates physical millimeter dimensions against horizontal visible iris diameter (`HVID ≈ 11.85 mm` in adult males; configurable per rubric) and projects frontal ratios along roll-corrected inter-medial-canthal axes.
2. **BiSeNet ResNet-18 CelebAMask-HQ (`bisenet_resnet18.onnx`, `50.7 MB` via ONNX Runtime)**
   - Segments **19 semantic classes** (`skin`, `hair`, `hat`, `neck`, `l_ear`, `r_ear`, `nose`, `u_lip`, `l_lip`, `l_brow`, `r_brow`, `l_eye`, `r_eye`, `eyeglass`, `cloth`).
   - Solves landmarks outside standard face meshes: true **`trichion` (hairline)**, **`Neck Width` vs. `Bigonial Width`**, **ear height/protrusion**, **automatic occlusion detection** (Rule 4 neutral fallbacks when bangs, collars, hair, or missing side views hide anatomy), **90° lateral profile cephalometric ridge tracing** (`Glabella`, `Nasion`, `Dorsum`, `Pronasale`, `Columella`, `Subnasale`, `Labiale Superius/Inferius`, `Supramentale`, `Pogonion`, `Menton`, `Gonion`, `Articulare`, plus **Frankfort Horizontal Plane** `Porion → Orbitale` pitch compensation), and **CIELAB colorimetry/texture signals**.
3. **Optional 100% Offline Apple Silicon VLM (`mlx-vlm`, default `mlx-community/Qwen2.5-VL-3B-Instruct-4bit`)**
   - Grades unlocked soft-tissue and morphological sub-metrics (`ANGU`, dermal texture, deep-set eye contour) completely offline on Apple Silicon Metal—keeping human-face images 100% local for IRB/privacy compliance while locking exact CV geometric tiers.
4. **Deterministic Monotonic Step 1–5 Engine & External AI Auditor**
   - Executes exact 4-decimal intermediate math (`HARM`, `MISC 1A–1G`, `ANGU`, `DIMO`), continuous rational penalty factors `pf_i = 8.2500 / (clamp(S_i, 2.5, 8.0) + 0.2500)`, post-penalty weight normalization, `TRUE_SCORE`, and Section 4 population rarity mapping.
   - Generates a **Geometry-Grounded Prompt Packet** for external AI models and audits pasted AI responses to catch tier-point mismatches, arithmetic drift, and geometric hallucinations.

---

## Quickstart (macOS / Apple Silicon with `uv`)

```bash
cd /Users/ahmadzuhri/antigravity/cranio-calib

# 1. Install core dependencies (CV + FastAPI Studio + CLI)
uv sync

# 2. (Optional) Enable 100% offline Apple Silicon MLX VLM (~1.9 GB 4-bit weights downloaded on first VLM run)
uv sync --extra vlm

# 3. Verify local CV model cache (~54 MB auto-cached in ~/.cache/cranio-calib/models/)
uv run cranio-calib models --download-cv
```

### Launch the Interactive Local Web Studio

```bash
uv run cranio-calib studio --port 8765
```

Open **`http://127.0.0.1:8765`** in your browser:
- Click **Load IRB-Safe Demo Subject** to immediately inspect the synthetic front + 90° side profile reference pair (`samples/demo_front.jpg`, `samples/demo_side.jpg`).
- **Drag any landmark dot** on the Front View or Side Profile canvas to refine cephalometric placement (or **Shift+Click** a dot to toggle `[OCCLUDED]` Rule 4 fallback) — all ratios, angles, 96 tiers, and `TRUE_SCORE` recompute live.
- Switch between **Overview & Anthropometry**, **96-Metric Inspector**, **Grounded Prompt Packet**, and **External AI Auditor**.

---

## CLI Workflows (Single Subject, Batch URECA Datasets, AI Auditing)

```bash
# Single subject analysis (writes report.md, grounded_prompt_packet.md, analysis.json, and annotated overlays)
uv run cranio-calib analyze \
  --front samples/demo_front.jpg \
  --side samples/demo_side.jpg \
  --out-dir ./output/demo_run

# Run with an experimental demographic/anthropometric YAML norm profile
uv run cranio-calib analyze \
  --front samples/demo_front.jpg \
  --side samples/demo_side.jpg \
  --rubric ureca_sea_east_asian_male_experimental

# Batch URECA dataset run -> exports per-subject artifacts + summary_metrics.csv
uv run cranio-calib batch \
  --input ./samples \
  --out-dir ./output/batch_study

# Audit an external AI's 96-metric response against rubric math & CV-locked geometry
uv run cranio-calib audit-ai \
  --ai-file ./output/demo_run/report.md \
  --front samples/demo_front.jpg \
  --side samples/demo_side.jpg

# List or validate custom YAML/JSON rubric profiles
uv run cranio-calib rubrics
uv run cranio-calib rubrics --validate src/cranio_calib/configs/calibrated_96_male.yaml
```

---

## Customizing Rubric Norm Profiles for URECA Experiments

All 96 sub-metrics, pillar weights, penalty parameters, iris scale reference (`iris_diameter_mm`), and ideal geometric intervals live in [`src/cranio_calib/configs/calibrated_96_male.yaml`](src/cranio_calib/configs/calibrated_96_male.yaml) (with an experimental multi-ethnic example in [`src/cranio_calib/configs/ureca_sea_east_asian_male_experimental.yaml`](src/cranio_calib/configs/ureca_sea_east_asian_male_experimental.yaml)). Copy either YAML file, adjust `ideal_range`, `tiers`, or `iris_diameter_mm`, validate with `uv run cranio-calib rubrics --validate my_norms.yaml`, and load it via `--rubric my_norms.yaml` or the **Custom YAML/JSON** picker in Web Studio.

## Running Tests

```bash
uv run pytest -v
```
