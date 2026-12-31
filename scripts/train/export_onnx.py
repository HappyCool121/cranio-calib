"""Export trained ProfileCephDSNTNet (v1 256px or v2 384px) checkpoint to ONNX and verify <1e-4 parity."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train"))

from cranio_calib.models import get_model_cache_dir  # noqa: E402
from model_dsnt import ProfileCephDSNTNet  # noqa: E402


def export_profile_onnx(ckpt_path: Path, out_onnx: Path) -> dict[str, float]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    roi_size = int(ckpt.get("roi_size", 384))
    fpn_ch = int(ckpt.get("fpn_ch", 112))
    grid_size = roi_size // 4

    model = ProfileCephDSNTNet(
        num_keypoints=17, fpn_ch=fpn_ch, grid_size=grid_size, pretrained=False
    )
    model.load_state_dict(state_dict)
    model.eval()

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, roi_size, roi_size, dtype=torch.float32)

    with torch.no_grad():
        pt_coords, pt_conf, pt_occ = model(dummy)

    torch.onnx.export(
        model,
        (dummy,),
        str(out_onnx),
        input_names=["rgb_roi"],
        output_names=["coords", "conf", "occ_prob"],
        opset_version=18,
        dynamo=False,
    )

    size_mb = out_onnx.stat().st_size / (1024.0 * 1024.0)
    assert size_mb <= 12.0, f"ONNX model exceeded conservative size gate: {size_mb:.2f} MB"

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    ort_coords, ort_conf, ort_occ = sess.run(None, {"rgb_roi": dummy.numpy()})

    max_coord_diff = float(np.max(np.abs(pt_coords.numpy() - ort_coords)))
    max_conf_diff = float(np.max(np.abs(pt_conf.numpy() - ort_conf)))
    max_occ_diff = float(np.max(np.abs(pt_occ.numpy() - ort_occ)))
    assert max_coord_diff < 1e-4, f"Coord parity failed: {max_coord_diff}"
    assert max_conf_diff < 1e-4, f"Conf parity failed: {max_conf_diff}"
    assert max_occ_diff < 1e-4, f"Occ parity failed: {max_occ_diff}"

    inp = dummy.numpy()
    for _ in range(5):
        sess.run(None, {"rgb_roi": inp})
    t0 = time.perf_counter()
    n_runs = 25
    for _ in range(n_runs):
        sess.run(None, {"rgb_roi": inp})
    avg_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0

    summary = {
        "roi_size": roi_size,
        "grid_size": grid_size,
        "size_mb": round(size_mb, 3),
        "max_coord_diff_px": round(max_coord_diff * roi_size, 6),
        "avg_cpu_ms": round(avg_ms, 2),
    }
    print(f"[ONNX Export OK] {out_onnx} -> {summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=get_model_cache_dir() / "profile_ceph_v2.onnx",
    )
    args = parser.parse_args()
    export_profile_onnx(args.ckpt, args.out)


if __name__ == "__main__":
    main()
