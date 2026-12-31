"""Unit tests for confidence-gated hybrid/neural profile landmark refinement and safe fallback."""

from __future__ import annotations

import numpy as np
import pytest

from cranio_calib.vision.neural_refine import (
    PROFILE_LANDMARK_SPECS,
    PROFILE_ROI_SIZE,
    compute_canonical_profile_roi,
    image_xy_to_roi_norm,
    maybe_refine_profile_landmarks,
    roi_norm_to_image_xy,
)
from cranio_calib.vision.schemas import LandmarkPoint, LandmarkSet


def _dummy_side_landmarks(facing: str = "right") -> LandmarkSet:
    pts = {}
    sign = 1.0 if facing == "right" else -1.0
    cx = 260.0
    for idx, (pid, label, group) in enumerate(PROFILE_LANDMARK_SPECS):
        pts[pid] = LandmarkPoint(
            id=pid,
            label=label,
            x=cx + sign * (30.0 if "nose" in group else -20.0),
            y=120.0 + idx * 12.0,
            group=group,
            occluded=False,
        )
    return LandmarkSet(view="side", image_width=512, image_height=512, facing=facing, points=pts)


@pytest.mark.parametrize("facing_right", [True, False])
def test_canonical_profile_roi_coordinate_roundtrip(facing_right: bool) -> None:
    img = np.full((512, 512, 3), 128, dtype=np.uint8)
    lm = _dummy_side_landmarks("right" if facing_right else "left")
    roi_bgr, meta = compute_canonical_profile_roi(img, facing_right=facing_right, heuristic_lm=lm)
    assert roi_bgr.shape == (PROFILE_ROI_SIZE, PROFILE_ROI_SIZE, 3)

    for pt in lm.points.values():
        nx, ny = image_xy_to_roi_norm(pt.x, pt.y, meta)
        assert 0.0 <= nx <= 1.0
        assert 0.0 <= ny <= 1.0
        rx, ry = roi_norm_to_image_xy(nx, ny, meta)
        assert abs(rx - pt.x) < 1e-4
        assert abs(ry - pt.y) < 1e-4


def test_hybrid_fallback_when_onnx_missing_or_low_confidence(monkeypatch: pytest.MonkeyPatch) -> None:
    img = np.full((512, 512, 3), 140, dtype=np.uint8)
    seg = np.ones((512, 512), dtype=np.uint8)
    lm = _dummy_side_landmarks("right")

    # 1. Missing ONNX session -> returns exact heuristic LandmarkSet
    monkeypatch.setattr("cranio_calib.vision.neural_refine.predict_profile_onnx_raw", lambda *a, **kw: None)
    out_missing = maybe_refine_profile_landmarks(img, lm, seg, backend="hybrid")
    assert out_missing.points["nasion_side"].x == lm.points["nasion_side"].x

    # 2. Low-confidence neural prediction (< 0.58) -> keeps heuristic coordinate;
    #    high-confidence outlier rescue (>11.5% head_span drift) rescues washed-out nasion_side,
    #    high-confidence gonion_side refines mandibular corner, and porion_side sets Rule-4 occlusion!
    xy_pred = np.array(
        [[pt.x + 2.0, pt.y - 1.0] for pid, _, _ in PROFILE_LANDMARK_SPECS for pt in [lm.points[pid]]],
        dtype=np.float32,
    )
    # Simulate washed-out forehead_sup (idx 0, 36px away > 18% of 120px head_span) & earlobe-trapped gonion_side (idx 13)
    xy_pred[0] = [lm.points["forehead_sup"].x + 36.0, lm.points["forehead_sup"].y]
    xy_pred[13] = [lm.points["gonion_side"].x + 18.0, lm.points["gonion_side"].y + 22.0]
    conf_pred = np.full(len(PROFILE_LANDMARK_SPECS), 0.25, dtype=np.float32)
    occ_pred = np.zeros(len(PROFILE_LANDMARK_SPECS), dtype=np.float32)
    conf_pred[0] = 0.92
    conf_pred[13] = 0.90
    occ_pred[15] = 0.85

    monkeypatch.setattr(
        "cranio_calib.vision.neural_refine.predict_profile_onnx_raw",
        lambda *a, **kw: (xy_pred, conf_pred, occ_pred),
    )
    out_hybrid = maybe_refine_profile_landmarks(img, lm, seg, backend="hybrid")
    # Low-confidence glabella_side (idx 1) stays at exact heuristic x
    assert out_hybrid.points["glabella_side"].x == lm.points["glabella_side"].x
    # High-confidence corridor rescue pulls washed-out forehead_sup toward neural prediction
    assert out_hybrid.points["forehead_sup"].x > lm.points["forehead_sup"].x + 22.0
    # High-confidence gonion_side moves downward/anterior off trapped earlobe anchor
    assert out_hybrid.points["gonion_side"].y > lm.points["gonion_side"].y + 10.0
    # High occlusion probability on porion_side sets Rule-4 occluded=True
    assert out_hybrid.points["porion_side"].occluded is True
