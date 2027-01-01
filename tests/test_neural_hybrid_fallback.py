"""Unit tests for confidence-gated hybrid/neural profile landmark refinement and safe fallback."""

from __future__ import annotations

import numpy as np
import pytest

from cranio_calib.vision.neural_refine import (
    FRONTAL_BOUNDARY_SPECS,
    FRONTAL_FLIP_PERM,
    FRONTAL_ROI_SIZE,
    PROFILE_LANDMARK_SPECS,
    PROFILE_ROI_SIZE,
    compute_canonical_frontal_roi,
    compute_canonical_profile_roi,
    compute_frontal_prior_anchors_image_xy,
    ensure_complete_frontal_22_landmarks,
    image_xy_to_roi_norm,
    maybe_refine_frontal_landmarks,
    maybe_refine_profile_landmarks,
    render_frontal_prior_heatmaps,
    roi_norm_to_image_xy,
)
from cranio_calib.vision.schemas import LandmarkPoint, LandmarkSet, PhotoQualityReport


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


def _dummy_front_landmarks() -> LandmarkSet:
    pts = {
        "iris_center_r": LandmarkPoint(id="iris_center_r", label="Iris Center (R)", x=204.0, y=210.0, group="eyes"),
        "iris_center_l": LandmarkPoint(id="iris_center_l", label="Iris Center (L)", x=308.0, y=210.0, group="eyes"),
        "iris_sup_r": LandmarkPoint(id="iris_sup_r", label="Iris Sup (R)", x=204.0, y=202.0, group="eyes"),
        "iris_sup_l": LandmarkPoint(id="iris_sup_l", label="Iris Sup (L)", x=308.0, y=202.0, group="eyes"),
        "iris_inf_r": LandmarkPoint(id="iris_inf_r", label="Iris Inf (R)", x=204.0, y=218.2, group="eyes"),
        "iris_inf_l": LandmarkPoint(id="iris_inf_l", label="Iris Inf (L)", x=308.0, y=218.2, group="eyes"),
        "exo_r": LandmarkPoint(id="exo_r", label="Exo (R)", x=182.0, y=210.0, group="eyes"),
        "exo_l": LandmarkPoint(id="exo_l", label="Exo (L)", x=330.0, y=210.0, group="eyes"),
        "glabella": LandmarkPoint(id="glabella", label="Glabella", x=256.0, y=184.0, group="midline"),
        "subnasale": LandmarkPoint(id="subnasale", label="Subnasale", x=256.0, y=276.0, group="nose"),
        "labiale_inferius": LandmarkPoint(id="labiale_inferius", label="Lab Inf", x=256.0, y=322.0, group="lips"),
        "cheilion_r": LandmarkPoint(id="cheilion_r", label="Cheilion (R)", x=224.0, y=308.0, group="lips"),
        "cheilion_l": LandmarkPoint(id="cheilion_l", label="Cheilion (L)", x=288.0, y=308.0, group="lips"),
    }
    base = LandmarkSet(view="front", image_width=512, image_height=512, facing="front", points=pts)
    complete = ensure_complete_frontal_22_landmarks(base)
    pts.update(complete)
    return LandmarkSet(view="front", image_width=512, image_height=512, facing="front", points=pts)


def test_frontal_roi_priors_and_mirror_flip_involution() -> None:
    # Verify FRONTAL_FLIP_PERM is a strict involution swapping R <-> L
    assert len(FRONTAL_FLIP_PERM) == len(FRONTAL_BOUNDARY_SPECS) == 22
    for idx, mapped in enumerate(FRONTAL_FLIP_PERM):
        assert FRONTAL_FLIP_PERM[mapped] == idx

    img = np.full((512, 512, 3), 132, dtype=np.uint8)
    lm = _dummy_front_landmarks()
    roi_bgr, meta = compute_canonical_frontal_roi(img, lm)
    assert roi_bgr.shape == (FRONTAL_ROI_SIZE, FRONTAL_ROI_SIZE, 3)

    priors_img = compute_frontal_prior_anchors_image_xy(lm)
    assert priors_img.shape == (22, 2)
    priors_norm = np.array(
        [image_xy_to_roi_norm(float(priors_img[k, 0]), float(priors_img[k, 1]), meta) for k in range(22)],
        dtype=np.float32,
    )
    assert np.all((priors_norm >= 0.0) & (priors_norm <= 1.0))

    prior_maps = render_frontal_prior_heatmaps(priors_norm, out_size=FRONTAL_ROI_SIZE)
    assert prior_maps.shape == (4, FRONTAL_ROI_SIZE, FRONTAL_ROI_SIZE)
    assert float(prior_maps.max()) > 0.85


def test_frontal_hybrid_preserves_iris_and_syncs_turtleneck_occlusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img = np.full((512, 512, 3), 120, dtype=np.uint8)
    # CLS_CLOTH = 16 covering submental neck zone
    seg = np.full((512, 512), 1, dtype=np.uint8)
    seg[345:, :] = 16
    lm = _dummy_front_landmarks()
    q = PhotoQualityReport(front_detected=True)

    # 1. Missing ONNX session -> exact heuristic landmarks preserved
    monkeypatch.setattr("cranio_calib.vision.neural_refine.predict_frontal_onnx_raw", lambda *a, **kw: None)
    out_none = maybe_refine_frontal_landmarks(img, lm, q, seg, backend="hybrid")
    assert out_none.points["gonion_r"].x == lm.points["gonion_r"].x

    # 2. High-confidence gonion flare + turtleneck neck occlusion, while iris_inf_r/l stay 100% locked
    xy_pred = np.array(
        [[lm.points[pid].x, lm.points[pid].y] for pid, _, _ in FRONTAL_BOUNDARY_SPECS],
        dtype=np.float32,
    )
    xy_pred[6] = [lm.points["gonion_r"].x - 28.0, lm.points["gonion_r"].y + 10.0]  # >24% IPD jaw outlier rescue
    xy_pred[20] = [lm.points["iris_inf_r"].x + 9.0, lm.points["iris_inf_r"].y + 9.0]  # attempted iris drift
    conf_pred = np.full(22, 0.91, dtype=np.float32)
    occ_pred = np.zeros(22, dtype=np.float32)
    occ_pred[10] = 0.82  # neck_r occluded by turtleneck

    monkeypatch.setattr(
        "cranio_calib.vision.neural_refine.predict_frontal_onnx_raw",
        lambda *a, **kw: (xy_pred, conf_pred, occ_pred),
    )
    out_hy = maybe_refine_frontal_landmarks(img, lm, q, seg, backend="hybrid")
    # Sub-pixel photometric iris limbus and iris center remain 100% untouched!
    assert out_hy.points["iris_inf_r"].x == lm.points["iris_inf_r"].x
    assert out_hy.points["iris_inf_r"].y == lm.points["iris_inf_r"].y
    assert out_hy.points["iris_center_r"].x == lm.points["iris_center_r"].x
    # Gonion refined outward & downward within bounded residual radius
    assert out_hy.points["gonion_r"].x < lm.points["gonion_r"].x - 6.0
    # Bilateral neck occlusion synchronized
    assert out_hy.points["neck_r"].occluded is True
    assert out_hy.points["neck_l"].occluded is True


def test_empty_model_cache_offline_graceful_fallback(
    tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cranio_calib import models

    monkeypatch.setenv("CRANIO_CALIB_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("CRANIO_CALIB_AUTO_DOWNLOAD_ONNX", "0")
    monkeypatch.delenv("CRANIO_CALIB_PROFILE_ONNX", raising=False)
    monkeypatch.delenv("CRANIO_CALIB_FRONTAL_ONNX", raising=False)

    assert models.load_profile_ceph_session() is None
    assert models.load_frontal_boundary_session() is None

