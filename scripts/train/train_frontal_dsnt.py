"""Apple M4 MPS trainer for 22-point Prior-Guided Frontal Boundary DSNT + Rule-4 Occlusion (384px)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train"))

from cranio_calib.vision.neural_refine import (  # noqa: E402
    FRONTAL_BOUNDARY_IDS,
    FRONTAL_FLIP_PERM,
    compute_canonical_frontal_roi,
    compute_frontal_prior_anchors_image_xy,
    ensure_complete_frontal_22_landmarks,
    image_xy_to_roi_norm,
    render_frontal_prior_heatmaps,
)
from cranio_calib.vision.schemas import LandmarkPoint, LandmarkSet  # noqa: E402
from model_frontal_dsnt import (  # noqa: E402
    FrontalBoundaryDSNTNet,
    frontal_anthropometric_span_loss,
    js_divergence_2d,
    wing_loss,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_verified_records(
    manifest_paths: list[Path], forbidden_gold_manifest: Path | None = None
) -> list[dict[str, Any]]:
    gold_shas: set[str] = set()
    if forbidden_gold_manifest is not None and forbidden_gold_manifest.exists():
        with forbidden_gold_manifest.open("r", encoding="utf-8") as gfh:
            for line in gfh:
                if line.strip():
                    gold_shas.add(json.loads(line).get("sha256", ""))

    recs = []
    seen_shas: set[str] = set()
    for mp_path in manifest_paths:
        with mp_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("audit_status") in ("approved", "adjusted_verified"):
                    sha = r.get("sha256", r["id"])
                    if sha in gold_shas:
                        raise RuntimeError(f"Holdout leakage detected on {r['id']} ({sha})!")
                    if sha not in seen_shas:
                        seen_shas.add(sha)
                        recs.append(r)
    return recs


class AuditedFrontalDataset(Dataset):
    def __init__(
        self, records: list[dict[str, Any]], roi_size: int = 384, augment: bool = False
    ) -> None:
        self.records = records
        self.roi_size = roi_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read {rec['image_path']}")

        pts = {k: LandmarkPoint(**v) for k, v in rec["landmarks"].items()}
        lm = LandmarkSet(
            view="front",
            image_width=int(rec["width"]),
            image_height=int(rec["height"]),
            facing="front",
            points=pts,
        )
        complete_22 = ensure_complete_frontal_22_landmarks(lm)

        scale_mult = random.uniform(0.86, 1.24) if self.augment else 1.0
        roi_bgr, meta = compute_canonical_frontal_roi(
            bgr, lm, scale_mult=scale_mult, out_size=self.roi_size
        )

        priors_img = compute_frontal_prior_anchors_image_xy(lm)
        priors_norm = np.zeros((22, 2), dtype=np.float32)
        coords = np.zeros((22, 2), dtype=np.float32)
        occ = np.zeros(22, dtype=np.float32)

        for k, pid in enumerate(FRONTAL_BOUNDARY_IDS):
            priors_norm[k] = image_xy_to_roi_norm(
                float(priors_img[k, 0]), float(priors_img[k, 1]), meta
            )
            pt = complete_22[pid]
            nx, ny = image_xy_to_roi_norm(pt.x, pt.y, meta)
            coords[k, 0] = nx
            coords[k, 1] = ny
            occ[k] = 1.0 if pt.occluded else 0.0

        if self.augment:
            roi_bgr, priors_norm, coords, occ = self._apply_augmentations(
                roi_bgr, priors_norm, coords, occ
            )

        coords = np.clip(coords, 0.01, 0.99)
        priors_norm = np.clip(priors_norm, 0.01, 0.99)

        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_chw = (np.transpose(rgb, (2, 0, 1)) - IMAGENET_MEAN) / IMAGENET_STD
        prior_maps = render_frontal_prior_heatmaps(priors_norm, out_size=self.roi_size)
        inp_7ch = np.concatenate([rgb_chw.astype(np.float32), prior_maps], axis=0)

        return (
            torch.from_numpy(inp_7ch),
            torch.from_numpy(coords),
            torch.from_numpy(occ),
        )

    def _apply_augmentations(
        self,
        roi_bgr: np.ndarray,
        priors_norm: np.ndarray,
        coords: np.ndarray,
        occ: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sz = float(self.roi_size)
        is_sz = int(self.roi_size)

        # 1. 50% Bilateral Mirror Flip (permuting R/L landmark pairs on both priors and targets!)
        if random.random() < 0.50:
            roi_bgr = cv2.flip(roi_bgr, 1)
            coords = coords[FRONTAL_FLIP_PERM].copy()
            coords[:, 0] = 1.0 - coords[:, 0]
            priors_norm = priors_norm[FRONTAL_FLIP_PERM].copy()
            priors_norm[:, 0] = 1.0 - priors_norm[:, 0]
            occ = occ[FRONTAL_FLIP_PERM].copy()

        # 2. Random 2D similarity warp applied identically to RGB, prior anchors, and targets
        ang = random.uniform(-14.0, 14.0)
        sc = random.uniform(0.92, 1.08)
        tx = random.uniform(-0.07, 0.07) * sz
        ty = random.uniform(-0.07, 0.07) * sz
        m = cv2.getRotationMatrix2D((0.5 * sz, 0.5 * sz), ang, sc)
        m[0, 2] += tx
        m[1, 2] += ty
        roi_bgr = cv2.warpAffine(
            roi_bgr, m, (is_sz, is_sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        ones = np.ones((22, 1), dtype=np.float32)
        coords = ((m @ np.hstack([coords * sz, ones]).T).T / sz).astype(np.float32)
        priors_norm = ((m @ np.hstack([priors_norm * sz, ones]).T).T / sz).astype(np.float32)
        # Small independent prior anchor noise (±0.5% ROI) so CNN relies on RGB contours rather than copying priors
        priors_norm += np.random.uniform(-0.005, 0.005, size=priors_norm.shape).astype(np.float32)

        # 3. Illumination & Warm/Cool Tone Jitter
        img_f = roi_bgr.astype(np.float32)
        img_f = img_f * random.uniform(0.82, 1.18) + random.uniform(-18.0, 18.0)
        if random.random() < 0.32:
            img_f[:, :, 2] *= random.uniform(0.95, 1.12)
            img_f[:, :, 0] *= random.uniform(0.88, 1.05)
        roi_bgr = np.clip(img_f, 0, 255).astype(np.uint8)

        # 4. Realistic Rule-4 Frontal Occlusion Inoculation (Bangs/Hat, High Turtleneck, Hair-Over-Ears)
        occ = occ.copy()
        r_occ = random.random()
        if r_occ < 0.12:
            # High rolled turtleneck / scarf covering cervical neck right up to menton
            me_y = int(np.clip(round(coords[1, 1] * sz), 20, is_sz - 12))
            ch_rx = int(np.clip(round(coords[8, 0] * sz), 10, is_sz - 10))
            ch_lx = int(np.clip(round(coords[9, 0] * sz), 10, is_sz - 10))
            go_rx = int(np.clip(round(coords[6, 0] * sz), 6, is_sz - 6))
            go_lx = int(np.clip(round(coords[7, 0] * sz), 6, is_sz - 6))
            y_rim = max(24, me_y + random.randint(-3, 5))
            if y_rim < is_sz - 10:
                col = random.choice([(16, 17, 20), (34, 38, 46), (48, 36, 92), (195, 195, 202)])
                poly = np.array(
                    [
                        [max(0, go_rx - 28), is_sz],
                        [max(0, go_rx - 14), y_rim + random.randint(2, 10)],
                        [ch_rx, y_rim],
                        [ch_lx, y_rim],
                        [min(is_sz, go_lx + 14), y_rim + random.randint(2, 10)],
                        [min(is_sz, go_lx + 28), is_sz],
                    ],
                    dtype=np.int32,
                )
                overlay = roi_bgr.copy()
                cv2.fillPoly(overlay, [poly], col)
                for sy in range(y_rim + 4, is_sz, 5):
                    rib = tuple(int(np.clip(c + random.randint(-12, 12), 0, 255)) for c in col)
                    cv2.line(overlay, (max(0, go_rx - 22), sy), (min(is_sz, go_lx + 22), sy), rib, 2)
                roi_bgr = cv2.addWeighted(overlay, 0.95, roi_bgr, 0.05, 0)
                occ[10] = 1.0  # neck_r
                occ[11] = 1.0  # neck_l
        elif r_occ < 0.23:
            # Full bangs / beanie / hat brim covering forehead trichion (and optionally temples)
            tr_y = int(np.clip(round(coords[0, 1] * sz), 4, is_sz - 40))
            tm_ry = int(np.clip(round(coords[2, 1] * sz), 12, is_sz - 30))
            cover_temples = random.random() < 0.45
            y_low = (tm_ry + random.randint(4, 12)) if cover_temples else max(tr_y + 16, (tr_y + tm_ry) // 2)
            y_low = min(is_sz - 25, y_low)
            if y_low > 12:
                col = random.choice([(20, 22, 26), (36, 54, 84), (78, 128, 174), (185, 190, 198)])
                poly = np.array(
                    [
                        [0, 0],
                        [is_sz, 0],
                        [is_sz, y_low - random.randint(0, 8)],
                        [is_sz // 2, y_low + random.randint(0, 8)],
                        [0, y_low - random.randint(0, 8)],
                    ],
                    dtype=np.int32,
                )
                mask_m = np.zeros((is_sz, is_sz), dtype=np.uint8)
                cv2.fillPoly(mask_m, [poly], 255)
                overlay = roi_bgr.copy()
                cv2.fillPoly(overlay, [poly], col)
                for sx in range(8, is_sz - 8, 5):
                    s_col = tuple(int(np.clip(c + random.randint(-15, 15), 0, 255)) for c in col)
                    cv2.line(overlay, (sx, 0), (sx + random.randint(-6, 6), y_low), s_col, 2)
                roi_bgr = cv2.addWeighted(overlay, 0.94, roi_bgr, 0.06, 0)
                for k_chk in (0, 2, 3):
                    kx = int(np.clip(round(coords[k_chk, 0] * sz), 0, is_sz - 1))
                    ky = int(np.clip(round(coords[k_chk, 1] * sz), 0, is_sz - 1))
                    if mask_m[ky, kx] > 0:
                        occ[k_chk] = 1.0
        elif r_occ < 0.34:
            # Lateral hair curtain obscuring right and/or left ears (indices 14..19)
            col = random.choice([(22, 28, 38), (38, 58, 88), (82, 132, 178)])
            overlay = roi_bgr.copy()
            mask_e = np.zeros((is_sz, is_sz), dtype=np.uint8)
            for side in ("r", "l"):
                if random.random() < 0.75:
                    zy_idx = 4 if side == "r" else 5
                    et_idx = 16 if side == "r" else 17
                    eb_idx = 18 if side == "r" else 19
                    zx = int(np.clip(round(coords[zy_idx, 0] * sz), 10, is_sz - 10))
                    y0_e = max(0, int(round(coords[et_idx, 1] * sz)) - 22)
                    y1_e = min(is_sz, int(round(coords[eb_idx, 1] * sz)) + 22)
                    if side == "r":
                        cv2.rectangle(mask_e, (0, y0_e), (max(8, zx + 3), y1_e), 255, -1)
                        cv2.rectangle(overlay, (0, y0_e), (max(8, zx + 3), y1_e), col, -1)
                    else:
                        cv2.rectangle(mask_e, (min(is_sz - 8, zx - 3), y0_e), (is_sz, y1_e), 255, -1)
                        cv2.rectangle(overlay, (min(is_sz - 8, zx - 3), y0_e), (is_sz, y1_e), col, -1)
            roi_bgr = cv2.addWeighted(overlay, 0.93, roi_bgr, 0.07, 0)
            for k_chk in (14, 15, 16, 17, 18, 19):
                kx = int(np.clip(round(coords[k_chk, 0] * sz), 0, is_sz - 1))
                ky = int(np.clip(round(coords[k_chk, 1] * sz), 0, is_sz - 1))
                if mask_e[ky, kx] > 0:
                    occ[k_chk] = 1.0

        return roi_bgr, priors_norm, coords, occ


def compute_batch_nme_bizygo(
    pred_coords: torch.Tensor, gt_coords: torch.Tensor, gt_occ: torch.Tensor
) -> float:
    zy_r = gt_coords[:, 4, :]
    zy_l = gt_coords[:, 5, :]
    norm_d = torch.clamp(torch.norm(zy_l - zy_r, dim=-1, keepdim=True), min=0.18)
    err = torch.norm(pred_coords - gt_coords, dim=-1) / norm_d
    vis = 1.0 - gt_occ
    vis_sum = torch.clamp(vis.sum(dim=-1), min=1.0)
    per_img = (err * vis).sum(dim=-1) / vis_sum
    return float(per_img.mean().item() * 100.0)


def train_frontal_model(
    manifest_paths: list[Path],
    out_dir: Path,
    gold_manifest: Path | None = None,
    roi_size: int = 384,
    fpn_ch: int = 112,
    epochs_warmup: int = 15,
    epochs_finetune: int = 75,
    batch_size: int = 16,
    seed: int = 42,
) -> Path:
    seed_everything(seed)
    recs = load_verified_records(manifest_paths, forbidden_gold_manifest=gold_manifest)
    if len(recs) < 40:
        raise RuntimeError(f"Expected >=40 audited frontal records, got {len(recs)}")

    recs_sorted = sorted(
        recs,
        key=lambda r: (r.get("demographics", {}).get("ethnicity", ""), r["source"], r["id"]),
    )
    train_recs, val_recs = [], []
    for idx, r in enumerate(recs_sorted):
        if idx % 7 == 3:
            val_recs.append(r)
        else:
            train_recs.append(r)

    grid_size = roi_size // 4
    print(
        f"[Train Frontal DSNT v1] Audited={len(recs)} -> train={len(train_recs)}, val={len(val_recs)} | ROI={roi_size}x{roi_size}"
    )
    train_ds = AuditedFrontalDataset(train_recs, roi_size=roi_size, augment=True)
    val_ds = AuditedFrontalDataset(val_recs, roi_size=roi_size, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Train Frontal DSNT v1] Using device: {device}")

    model = FrontalBoundaryDSNTNet(
        num_keypoints=22,
        in_channels=7,
        fpn_ch=fpn_ch,
        grid_size=grid_size,
        pretrained=True,
    ).to(device)

    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "frontal_boundary_best.pt"
    best_val_nme = 999.0
    history: list[dict[str, float]] = []

    kp_weights = torch.ones(22, dtype=torch.float32, device=device)
    kp_weights[0] = 1.40   # trichion
    kp_weights[1] = 1.30   # menton
    kp_weights[2] = 1.25   # temp_r
    kp_weights[3] = 1.25   # temp_l
    kp_weights[4] = 1.45   # zygo_r
    kp_weights[5] = 1.45   # zygo_l
    kp_weights[6] = 1.80   # gonion_r
    kp_weights[7] = 1.80   # gonion_l
    kp_weights[8] = 1.25   # chin_r
    kp_weights[9] = 1.25   # chin_l
    kp_weights[10] = 1.35  # neck_r
    kp_weights[11] = 1.35  # neck_l

    total_epochs = epochs_warmup + epochs_finetune
    model.freeze_early_backbone(True)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1.2e-3, weight_decay=1e-2
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs_warmup, eta_min=3.2e-4
    )

    for epoch in range(1, total_epochs + 1):
        if epoch == epochs_warmup + 1:
            model.freeze_early_backbone(False)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3.4e-4, weight_decay=1e-2)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs_finetune, eta_min=1.2e-5
            )

        model.train()
        tr_loss_sum = 0.0
        for x_b, gt_c, gt_o in train_loader:
            x_b = x_b.to(device)
            gt_c = gt_c.to(device)
            gt_o = gt_o.to(device)

            optimizer.zero_grad()
            pred_c, _, occ_logits, prob = model.forward_with_maps(x_b)

            vis_w = (1.0 - 0.80 * gt_o) * kp_weights.unsqueeze(0)
            w_loss = (wing_loss(pred_c, gt_c).mean(dim=-1) * vis_w).mean()
            js_loss = (
                js_divergence_2d(prob, gt_c, model.grid_x, model.grid_y, sigma_cells=1.75) * vis_w
            ).mean()
            span_loss = frontal_anthropometric_span_loss(pred_c, gt_c, gt_o)
            pos_weight = torch.tensor(1.15, device=device)
            occ_loss = F.binary_cross_entropy_with_logits(occ_logits, gt_o, pos_weight=pos_weight)

            loss = w_loss + 0.35 * js_loss + 0.10 * span_loss + 0.22 * occ_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(x_b)

        scheduler.step()
        tr_loss = tr_loss_sum / max(1, len(train_ds))

        model.eval()
        val_nmes = []
        occ_tp, occ_fp, occ_fn = 0, 0, 0
        with torch.no_grad():
            for x_b, gt_c, gt_o in val_loader:
                x_b = x_b.to(device)
                gt_c = gt_c.to(device)
                gt_o = gt_o.to(device)
                pred_c, _, pred_o = model(x_b)
                val_nmes.append(compute_batch_nme_bizygo(pred_c, gt_c, gt_o) * len(x_b))
                po_bin = (pred_o >= 0.52).float()
                occ_tp += int(((po_bin == 1) & (gt_o == 1)).sum().item())
                occ_fp += int(((po_bin == 1) & (gt_o == 0)).sum().item())
                occ_fn += int(((po_bin == 0) & (gt_o == 1)).sum().item())

        val_nme = sum(val_nmes) / max(1, len(val_ds))
        occ_f1 = (2.0 * occ_tp) / max(1.0, 2.0 * occ_tp + occ_fp + occ_fn)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "val_nme_bizygo_pct": round(val_nme, 3),
                "val_occ_f1": round(occ_f1, 3),
            }
        )

        if val_nme < best_val_nme:
            best_val_nme = val_nme
            torch.save(
                {
                    "epoch": epoch,
                    "roi_size": roi_size,
                    "fpn_ch": fpn_ch,
                    "val_nme_bizygo_pct": round(best_val_nme, 4),
                    "val_occ_f1": round(occ_f1, 4),
                    "train_samples": len(train_ds),
                    "val_samples": len(val_ds),
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt,
            )

        if epoch in (1, epochs_warmup, total_epochs) or epoch % 15 == 0:
            print(
                f"  Epoch {epoch:02d}/{total_epochs} | loss={tr_loss:.4f} | val_NME_bizygo={val_nme:.2f}% (best={best_val_nme:.2f}%) | val_occ_F1={occ_f1:.3f}"
            )

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[Train Frontal DSNT v1 Done] Best Val NME = {best_val_nme:.2f}% -> {best_ckpt}")
    return best_ckpt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--gold-manifest", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--roi-size", type=int, default=384)
    parser.add_argument("--fpn-ch", type=int, default=112)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--finetune", type=int, default=75)
    args = parser.parse_args()
    train_frontal_model(
        args.manifests,
        args.out_dir,
        gold_manifest=args.gold_manifest,
        roi_size=args.roi_size,
        fpn_ch=args.fpn_ch,
        epochs_warmup=args.warmup,
        epochs_finetune=args.finetune,
    )


if __name__ == "__main__":
    main()
