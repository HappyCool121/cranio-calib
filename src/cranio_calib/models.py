"""Local small-model registry, atomic downloader, and runtime status checks."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import httpx
import onnxruntime as ort
from pydantic import BaseModel

CRANIO_CALIB_HF_ONNX_REPO = "HappyCool121/cranio-calib-onnx"

FACE_LANDMARKER_URLS = [
    f"https://huggingface.co/{CRANIO_CALIB_HF_ONNX_REPO}/resolve/main/face_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
]

BISENET_ONNX_URLS = [
    f"https://huggingface.co/{CRANIO_CALIB_HF_ONNX_REPO}/resolve/main/bisenet_resnet18.onnx",
    "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx",
    "https://huggingface.co/PayamFard123/dermaintel-face-parsing/resolve/main/resnet18.onnx",
]

PROFILE_CEPH_V2_ONNX_URLS = [
    f"https://huggingface.co/{CRANIO_CALIB_HF_ONNX_REPO}/resolve/main/profile_ceph_v2.onnx",
]

FRONTAL_BOUNDARY_V2_ONNX_URLS = [
    f"https://huggingface.co/{CRANIO_CALIB_HF_ONNX_REPO}/resolve/main/frontal_boundary_v2.onnx",
]

DEFAULT_LOCAL_VLM_REPO = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
VALID_LANDMARK_BACKENDS = ("heuristic", "hybrid", "neural")

_PROFILE_CEPH_SESSION_CACHE: tuple[str, float, ort.InferenceSession] | None = None
_FRONTAL_BOUNDARY_SESSION_CACHE: tuple[str, float, ort.InferenceSession] | None = None


def get_landmark_backend() -> str:
    raw = os.environ.get("CRANIO_CALIB_LANDMARK_BACKEND", "hybrid").strip().lower()
    return raw if raw in VALID_LANDMARK_BACKENDS else "hybrid"


def set_landmark_backend(mode: str) -> str:
    clean = mode.strip().lower()
    if clean not in VALID_LANDMARK_BACKENDS:
        raise ValueError(f"Unsupported landmark backend '{mode}'; expected one of {VALID_LANDMARK_BACKENDS}")
    os.environ["CRANIO_CALIB_LANDMARK_BACKEND"] = clean
    return clean


def get_profile_ceph_onnx_path() -> Path:
    override = os.environ.get("CRANIO_CALIB_PROFILE_ONNX")
    if override:
        return Path(override)
    v2 = get_model_cache_dir() / "profile_ceph_v2.onnx"
    if v2.exists() and v2.stat().st_size >= 100_000:
        return v2
    return get_model_cache_dir() / "profile_ceph_v1.onnx"


def get_frontal_boundary_onnx_path() -> Path:
    override = os.environ.get("CRANIO_CALIB_FRONTAL_ONNX")
    if override:
        return Path(override)
    v2 = get_model_cache_dir() / "frontal_boundary_v2.onnx"
    if v2.exists() and v2.stat().st_size >= 100_000:
        return v2
    return get_model_cache_dir() / "frontal_boundary_v1.onnx"


class ModelAssetStatus(BaseModel):
    key: str
    name: str
    kind: str
    cached: bool
    path: str | None = None
    size_mb: float | None = None
    runtime_ready: bool
    detail: str


def get_model_cache_dir() -> Path:
    override = os.environ.get("CRANIO_CALIB_MODEL_DIR")
    base = Path(override) if override else (Path.home() / ".cache" / "cranio-calib" / "models")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _resolve_optional_hf_token() -> str | None:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    tok_file = Path.home() / ".cache" / "huggingface" / "token"
    if tok_file.exists():
        try:
            raw = tok_file.read_text(encoding="utf-8").strip()
            return raw or None
        except OSError:
            return None
    return None


def _download_with_fallbacks(urls: list[str], dest: Path, min_bytes: int = 100_000) -> Path:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    hf_token = _resolve_optional_hf_token()

    for url in urls:
        header_attempts: list[dict[str, str]] = [{}]
        if "huggingface.co" in url and hf_token:
            header_attempts = [{"Authorization": f"Bearer {hf_token}"}, {}]

        for headers in header_attempts:
            try:
                with httpx.Client(follow_redirects=True, timeout=120.0, headers=headers) as client:
                    with client.stream("GET", url) as resp:
                        resp.raise_for_status()
                        with tmp.open("wb") as fh:
                            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                                fh.write(chunk)
                if tmp.stat().st_size < min_bytes:
                    raise RuntimeError(
                        f"Downloaded file from {url} too small ({tmp.stat().st_size} bytes)"
                    )
                tmp.replace(dest)
                return dest
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if tmp.exists():
                    tmp.unlink(missing_ok=True)

    raise RuntimeError(f"Failed to download model asset {dest.name}: {last_err}")


def ensure_face_landmarker_model() -> Path:
    dest = get_model_cache_dir() / "face_landmarker.task"
    return _download_with_fallbacks(FACE_LANDMARKER_URLS, dest, min_bytes=1_500_000)


def ensure_bisenet_onnx_model() -> Path:
    dest = get_model_cache_dir() / "bisenet_resnet18.onnx"
    return _download_with_fallbacks(BISENET_ONNX_URLS, dest, min_bytes=20_000_000)


def ensure_profile_ceph_onnx_model() -> Path:
    dest = get_model_cache_dir() / "profile_ceph_v2.onnx"
    return _download_with_fallbacks(PROFILE_CEPH_V2_ONNX_URLS, dest, min_bytes=1_000_000)


def ensure_frontal_boundary_onnx_model() -> Path:
    dest = get_model_cache_dir() / "frontal_boundary_v2.onnx"
    return _download_with_fallbacks(FRONTAL_BOUNDARY_V2_ONNX_URLS, dest, min_bytes=1_000_000)


def ensure_core_cv_models() -> dict[str, Path]:
    return {
        "face_landmarker": ensure_face_landmarker_model(),
        "bisenet_onnx": ensure_bisenet_onnx_model(),
        "profile_ceph_onnx": ensure_profile_ceph_onnx_model(),
        "frontal_boundary_onnx": ensure_frontal_boundary_onnx_model(),
    }


def _check_hf_cached_repo(repo_id: str) -> tuple[bool, str | None, float | None]:
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    folder_name = "models--" + repo_id.replace("/", "--")
    repo_dir = hf_hub / folder_name
    if not repo_dir.exists():
        return False, None, None
    safetensors = list(repo_dir.rglob("*.safetensors"))
    if not safetensors:
        return False, str(repo_dir), None
    total_bytes = sum(p.stat().st_size for p in safetensors if p.exists())
    if total_bytes < 50_000_000:
        return False, str(repo_dir), round(total_bytes / (1024 * 1024), 2)
    return True, str(repo_dir), round(total_bytes / (1024 * 1024), 1)


def get_models_status(vlm_repo: str = DEFAULT_LOCAL_VLM_REPO) -> list[ModelAssetStatus]:
    cache_dir = get_model_cache_dir()
    mp_path = cache_dir / "face_landmarker.task"
    bi_path = cache_dir / "bisenet_resnet18.onnx"
    pc_path = get_profile_ceph_onnx_path()
    fb_path = get_frontal_boundary_onnx_path()

    mp_cached = mp_path.exists() and mp_path.stat().st_size >= 1_500_000
    bi_cached = bi_path.exists() and bi_path.stat().st_size >= 20_000_000
    pc_cached = pc_path.exists() and pc_path.stat().st_size >= 500_000
    fb_cached = fb_path.exists() and fb_path.stat().st_size >= 500_000
    providers = ort.get_available_providers()
    preferred_provider = (
        "CoreMLExecutionProvider" if "CoreMLExecutionProvider" in providers else "CPUExecutionProvider"
    )
    active_backend = get_landmark_backend()

    mlx_installed = importlib.util.find_spec("mlx_vlm") is not None
    vlm_cached, vlm_dir, vlm_mb = _check_hf_cached_repo(vlm_repo)
    if mlx_installed and vlm_cached:
        vlm_detail = f"mlx-vlm ready; {vlm_repo} cached ({vlm_mb} MB)"
    elif mlx_installed:
        vlm_detail = f"mlx-vlm installed; {vlm_repo} weights will download on first local-vlm run (~1.9 GB)"
    else:
        vlm_detail = (
            "Optional Apple Silicon VLM not installed yet. Run `uv sync --extra vlm` "
            f"to enable 100% offline `{vlm_repo}` soft-tissue grading."
        )

    return [
        ModelAssetStatus(
            key="face_landmarker",
            name="[REQUIRED] MediaPipe Face Landmarker (478 3D + 10 Iris + 52 Blendshapes)",
            kind="cv_landmarks",
            cached=mp_cached,
            path=str(mp_path) if mp_cached else None,
            size_mb=round(mp_path.stat().st_size / (1024 * 1024), 2) if mp_cached else 3.58,
            runtime_ready=mp_cached,
            detail=(
                f"Float16 task bundle ({CRANIO_CALIB_HF_ONNX_REPO}/face_landmarker.task) for 11.85 mm iris calibration, 3D head pose, and internal facial landmarks"
            ),
        ),
        ModelAssetStatus(
            key="bisenet_onnx",
            name="[REQUIRED] BiSeNet ResNet-18 CelebAMask-HQ (19-Class Semantic Face/Hair/Neck/Ear Parser)",
            kind="cv_segmentation",
            cached=bi_cached,
            path=str(bi_path) if bi_cached else None,
            size_mb=round(bi_path.stat().st_size / (1024 * 1024), 2) if bi_cached else 50.74,
            runtime_ready=bi_cached,
            detail=(
                f"ONNX Runtime ({preferred_provider}, {CRANIO_CALIB_HF_ONNX_REPO}/bisenet_resnet18.onnx) for hairline/trichion, cervical neck cylinder, ears, lateral silhouette, and CIELAB skin masks"
            ),
        ),
        ModelAssetStatus(
            key="profile_ceph_onnx",
            name="[REQUIRED] Side-Profile 17-Point Cephalometric DSNT Landmarker v2 (MobileNetV3-Small ONNX)",
            kind="cv_landmarks_neural",
            cached=pc_cached,
            path=str(pc_path) if pc_cached else None,
            size_mb=round(pc_path.stat().st_size / (1024 * 1024), 2) if pc_cached else 4.24,
            runtime_ready=pc_cached,
            detail=(
                f"384px 17-pt + Rule-4 occlusion DSNT active ({CRANIO_CALIB_HF_ONNX_REPO}/profile_ceph_v2.onnx, backend={active_backend})"
                if pc_cached
                else f"384px 17-pt DSNT will auto-download from {CRANIO_CALIB_HF_ONNX_REPO}/profile_ceph_v2.onnx (backend={active_backend})"
            ),
        ),
        ModelAssetStatus(
            key="frontal_boundary_onnx",
            name="[REQUIRED] Frontal 22-Point Boundary Residual & Occlusion DSNT Landmarker v2 (ONNX)",
            kind="cv_landmarks_neural",
            cached=fb_cached,
            path=str(fb_path) if fb_cached else None,
            size_mb=round(fb_path.stat().st_size / (1024 * 1024), 2) if fb_cached else 4.25,
            runtime_ready=fb_cached,
            detail=(
                f"384px 22-pt prior-guided boundary + Rule-4 occlusion DSNT active ({CRANIO_CALIB_HF_ONNX_REPO}/frontal_boundary_v2.onnx, backend={active_backend})"
                if fb_cached
                else f"384px 22-pt DSNT will auto-download from {CRANIO_CALIB_HF_ONNX_REPO}/frontal_boundary_v2.onnx (backend={active_backend})"
            ),
        ),
        ModelAssetStatus(
            key="local_mlx_vlm",
            name=f"[OPTIONAL] Apple MLX Offline Soft-Tissue VLM ({vlm_repo})",
            kind="optional_local_vlm",
            cached=vlm_cached,
            path=vlm_dir,
            size_mb=vlm_mb,
            runtime_ready=mlx_installed,
            detail=vlm_detail,
        ),
    ]


def load_bisenet_session() -> ort.InferenceSession:
    onnx_path = ensure_bisenet_onnx_model()
    avail = ort.get_available_providers()
    # CPUExecutionProvider on M4 runs 512x512 ResNet18 in ~28ms without CoreML graph-compile warmup lag
    providers: list[Any] = ["CPUExecutionProvider"]
    if "CoreMLExecutionProvider" in avail and os.environ.get("CRANIO_CALIB_USE_COREML") == "1":
        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(str(onnx_path), providers=providers)


def load_profile_ceph_session() -> ort.InferenceSession | None:
    global _PROFILE_CEPH_SESSION_CACHE  # noqa: PLW0603
    onnx_path = get_profile_ceph_onnx_path()
    if (
        (not onnx_path.exists() or onnx_path.stat().st_size < 100_000)
        and not os.environ.get("CRANIO_CALIB_PROFILE_ONNX")
        and os.environ.get("CRANIO_CALIB_AUTO_DOWNLOAD_ONNX", "1") != "0"
    ):
        try:
            onnx_path = ensure_profile_ceph_onnx_model()
        except Exception:  # noqa: BLE001
            return None
    if not onnx_path.exists() or onnx_path.stat().st_size < 100_000:
        return None
    key_path = str(onnx_path.resolve())
    mtime = onnx_path.stat().st_mtime
    if (
        _PROFILE_CEPH_SESSION_CACHE is not None
        and _PROFILE_CEPH_SESSION_CACHE[0] == key_path
        and _PROFILE_CEPH_SESSION_CACHE[1] == mtime
    ):
        return _PROFILE_CEPH_SESSION_CACHE[2]
    sess = ort.InferenceSession(key_path, providers=["CPUExecutionProvider"])
    _PROFILE_CEPH_SESSION_CACHE = (key_path, mtime, sess)
    return sess


def load_frontal_boundary_session() -> ort.InferenceSession | None:
    global _FRONTAL_BOUNDARY_SESSION_CACHE  # noqa: PLW0603
    onnx_path = get_frontal_boundary_onnx_path()
    if (
        (not onnx_path.exists() or onnx_path.stat().st_size < 100_000)
        and not os.environ.get("CRANIO_CALIB_FRONTAL_ONNX")
        and os.environ.get("CRANIO_CALIB_AUTO_DOWNLOAD_ONNX", "1") != "0"
    ):
        try:
            onnx_path = ensure_frontal_boundary_onnx_model()
        except Exception:  # noqa: BLE001
            return None
    if not onnx_path.exists() or onnx_path.stat().st_size < 100_000:
        return None
    key_path = str(onnx_path.resolve())
    mtime = onnx_path.stat().st_mtime
    if (
        _FRONTAL_BOUNDARY_SESSION_CACHE is not None
        and _FRONTAL_BOUNDARY_SESSION_CACHE[0] == key_path
        and _FRONTAL_BOUNDARY_SESSION_CACHE[1] == mtime
    ):
        return _FRONTAL_BOUNDARY_SESSION_CACHE[2]
    sess = ort.InferenceSession(key_path, providers=["CPUExecutionProvider"])
    _FRONTAL_BOUNDARY_SESSION_CACHE = (key_path, mtime, sess)
    return sess
