# CranioCalib — Local Craniofacial Anthropometry & 96-Metric Calibration Studio

**CranioCalib** is a local-first computer-vision and quantitative scoring workbench built to complement [`docs/calibrated_facial_analysis_prompt.md`](docs/calibrated_facial_analysis_prompt.md) for URECA student-led craniofacial research.

General-purpose Vision-Language Models (VLMs) tokenize photographs into coarse image patches without regressing pixel-accurate coordinates, physical iris scale, or 3D head pose—causing geometric hallucination, halo/horn generalization, and arithmetic drift across multi-pillar rubrics. **CranioCalib** decouples objective geometry from subjective soft-tissue morphology using four lightweight local CV models (`~62.8 MB` total, `~115 ms` combined CPU inference on Apple Silicon) plus an optional offline Apple MLX VLM (`~1.9 GB` 4-bit) and a deterministic 4-decimal monotonic calculator.

---

## Model Suite & Hugging Face Registry ([`HappyCool121/cranio-calib-onnx`](https://huggingface.co/HappyCool121/cranio-calib-onnx))

All **4 required runtime CV models (`62.82 MB` total)** are explicitly hosted, checksum-labelled, and auto-downloaded from [`HappyCool121/cranio-calib-onnx`](https://huggingface.co/HappyCool121/cranio-calib-onnx) into `~/.cache/cranio-calib/models/` (with zero PyTorch runtime dependency):

| Asset File | Requirement | Pipeline Stage & Role | Architecture & Input Tensor | Size | M4 CPU Latency | License |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| **`face_landmarker.task`** | **`REQUIRED`** | Stage 1: 478 3D Mesh, Head Pose & `11.85 mm` Iris Scale | MediaPipe Face Landmarker (`float16` LiteRT) | `3.58 MB` | `~14.0 ms` | Apache-2.0 |
| **`bisenet_resnet18.onnx`** | **`REQUIRED`** | Stage 2: 19-Class Semantic Face/Hair/Neck/Ear Parser | BiSeNet `ResNet-18` (`1 × 3 × 512 × 512`) | `50.74 MB` | `59.24 ms` | MIT |
| **`profile_ceph_v2.onnx`** | **`REQUIRED`** | Stage 3A: Lateral 17-Pt Cephalometric & Rule-4 Occlusion Refiner | `MobileNetV3-Small + Lite-FPN + 96×96 DSNT` (`1 × 3 × 384 × 384`) | `4.24 MB` | `8.00 ms` | MIT |
| **`frontal_boundary_v2.onnx`** | **`REQUIRED`** | Stage 3B: Frontal 22-Pt Boundary Residual & Rule-4 Occlusion Refiner | `7`-Ch Prior-Guided `MobileNetV3-Small + Lite-FPN + 96×96 DSNT` (`2 × 7 × 384 × 384` Mirror-TTA) | `4.25 MB` | `34.50 ms` | MIT |
| `profile_ceph_v1.onnx` / `frontal_boundary_v1.onnx` | `ARCHIVED` | Run 1 & Run 3 URECA Ablation Pilot Checkpoints | `256px` / `384px` DSNT ONNX (hosted on HF for benchmark reproduction) | `8.29 MB` | — | MIT |
| `Qwen2.5-VL-3B-Instruct-4bit` | `OPTIONAL` | Offline Soft-Tissue Morphological Grader (`--mode local-vlm`) | Apple MLX 4-bit VLM ([`mlx-community/Qwen2.5-VL-3B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-VL-3B-Instruct-4bit)) | `~1.9 GB` | Metal GPU | Apache-2.0 |

### How Each Model Contributes

1. **`[REQUIRED]` MediaPipe Face Landmarker (`face_landmarker.task`, `3.58 MB`, float16)**
   - Regresses **478 3D facial landmarks** + **10 dedicated iris rim/center landmarks** (`468..477`), **52 facial expression blendshapes** (detecting squinting, smiling, or jaw opening), and the **4×4 3D facial transformation matrix** (`yaw`, `pitch`, `roll`).
   - Calibrates physical millimeter dimensions against horizontal visible iris diameter (`HVID ≈ 11.85 mm` in adult males; configurable per rubric), compensates **3D camera pitch & yaw foreshortening/parallax** (fixing downward/upward camera pitch skew on `FWHR`, `Midface Ratio`, and `Symmetry`), extracts **pose-normalized 3D orbital depth & sub-malar ogee concavity** (`DIMO` & `ANGU`), and refines **inferior iris limbus coordinates photometrically** to catch true inferior `Sclera Show`.
2. **`[REQUIRED]` BiSeNet ResNet-18 CelebAMask-HQ (`bisenet_resnet18.onnx`, `50.74 MB` via ONNX Runtime)**
   - Segments **19 semantic classes** (`skin`, `hair`, `hat`, `neck`, `l_ear`, `r_ear`, `nose`, `u_lip`, `l_lip`, `mouth`, `l_brow`, `r_brow`, `l_eye`, `r_eye`, `eyeglass`, `earring`, `necklace`, `cloth`).
   - Solves outer-silhouette landmarks without MediaPipe's inward Procrustes template bias: **15-ray central forehead `trichion` (hairline)** resilient to stray curls, **upper-midface malar apex height (`Cheekbone Setness`)**, **anatomical gonial corners (`Bigonial Width`)** with anti-bloating soft-tissue jowl discounting, **connected sub-mental cervical `Neck Width`**, **sub-pixel chromaticity-weighted CIELAB lateral cephalometric contour tracing**, and **sclera-white-balanced CIELAB dermal/iris/spot colorimetry**.
3. **`[REQUIRED]` Dual 384×384 DSNT Cephalometric & Frontal Boundary ONNX Refiners (`profile_ceph_v2.onnx` `4.24 MB` + `frontal_boundary_v2.onnx` `4.25 MB`)**
   - Trained iteratively across 4 runs on `452` visually audited multi-ethnic open-dataset portraits (`232` lateral profiles + `220` frontal portraits across `FairFace 1.25`, `CelebAMask-HQ` 19-class human polygons, and `HeadPose`; evaluated against `83` SHA-256-disjoint Frozen Gold Holdout portraits and `72` zero-shot `iBUG 300-W` portraits).
   - Confidence-gated **`hybrid` mode** (default; switchable live between `Hybrid (ONNX + CV)`, `Heuristic CV`, and `Neural ONNX` in Web Studio or via `CRANIO_CALIB_LANDMARK_BACKEND`) reduces Frozen Gold lateral side-profile `NME_NaMe` by **`-19.00%`** (`gonion_side` **`-38.73%`**, Gonial Angle MAE **`-29.47%`**), cuts frontal `Neck Width %` MAE by **`-74.82%`** (`13.465 -> 3.391`), boosts frontal `Rule 4` Occlusion F1 from **`0.690 -> 0.869`** (`92.9%` recall), and preserves **`0.000000` drift** across MediaPipe's `10` internal `11.85 mm` iris calibration points.
4. **`[OPTIONAL]` 100% Offline Apple Silicon VLM (`mlx-vlm`, default `mlx-community/Qwen2.5-VL-3B-Instruct-4bit`)**
   - Grades unlocked soft-tissue and morphological sub-metrics (`ANGU`, dermal texture, deep-set eye contour) completely offline on Apple Silicon Metal—keeping human-face images 100% local for IRB/privacy compliance while locking exact CV geometric tiers.
5. **Deterministic Monotonic Step 1–5 Engine & External AI Auditor**
   - Executes exact 4-decimal intermediate math (`HARM`, `MISC 1A–1G`, `ANGU`, `DIMO`), continuous rational penalty factors `pf_i = 8.2500 / (clamp(S_i, 2.5, 8.0) + 0.2500)`, post-penalty weight normalization, `TRUE_SCORE`, and Section 4 population rarity mapping.
   - Generates a **Geometry-Grounded Prompt Packet** for external AI models and audits pasted AI responses to catch tier-point mismatches, arithmetic drift, and geometric hallucinations.

---

## Quickstart (macOS / Apple Silicon with `uv`)

```bash
git clone https://github.com/HappyCool121/cranio-calib.git
cd cranio-calib

# 1. Install core dependencies (CV + FastAPI Studio + CLI)
uv sync

# 2. (Optional) Enable 100% offline Apple Silicon MLX VLM (~1.9 GB 4-bit weights downloaded on first VLM run)
uv sync --extra vlm

# 3. Verify local CV model cache (~62.8 MB auto-cached in ~/.cache/cranio-calib/models/)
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
