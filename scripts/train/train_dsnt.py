"""Apple M4 MPS trainer for 17-point Side-Profile DSNT + Cephalometric Vector Loss + Rule-4 Occlusion (v2 384px)."""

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
    PROFILE_LANDMARK_IDS,
    compute_canonical_profile_roi,
    image_xy_to_roi_norm,
)
from cranio_calib.vision.schemas import LandmarkPoint, LandmarkSet  # noqa: E402
from model_dsnt import (  # noqa: E402
    ProfileCephDSNTNet,
    cephalometric_vector_loss,
    js_divergence_2d,
    wing_loss,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_verified_records(manifest_paths: list[Path]) -> list[dict[str, Any]]:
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
                    if sha not in seen_shas:
                        seen_shas.add(sha)
                        recs.append(r)
    return recs


class AuditedProfileDataset(Dataset):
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
            view="side",
            image_width=int(rec["width"]),
            image_height=int(rec["height"]),
            facing=rec.get("facing", "right"),
            points=pts,
        )
        facing_right = lm.facing != "left"

        scale_mult = random.uniform(0.80, 1.32) if self.augment else 1.0
        roi_bgr, meta = compute_canonical_profile_roi(
            bgr,
            facing_right=facing_right,
            heuristic_lm=lm,
            scale_mult=scale_mult,
            out_size=self.roi_size,
        )

        coords = np.zeros((len(PROFILE_LANDMARK_IDS), 2), dtype=np.float32)
        occ = np.zeros(len(PROFILE_LANDMARK_IDS), dtype=np.float32)
        for k, pid in enumerate(PROFILE_LANDMARK_IDS):
            pt = lm.points[pid]
            nx, ny = image_xy_to_roi_norm(pt.x, pt.y, meta)
            coords[k, 0] = nx
            coords[k, 1] = ny
            occ[k] = 1.0 if pt.occluded else 0.0

        if self.augment:
            roi_bgr, coords, occ = self._apply_augmentations(roi_bgr, coords, occ)

        coords = np.clip(coords, 0.01, 0.99)
        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = (np.transpose(rgb, (2, 0, 1)) - IMAGENET_MEAN) / IMAGENET_STD
        return (
            torch.from_numpy(chw.astype(np.float32)),
            torch.from_numpy(coords),
            torch.from_numpy(occ),
        )

    def _apply_augmentations(
        self, roi_bgr: np.ndarray, coords: np.ndarray, occ: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sz = float(self.roi_size)
        is_sz = int(self.roi_size)

        # 1. Random 2D similarity warp
        ang = random.uniform(-16.0, 16.0)
        sc = random.uniform(0.91, 1.09)
        tx = random.uniform(-0.09, 0.09) * sz
        ty = random.uniform(-0.09, 0.09) * sz
        m = cv2.getRotationMatrix2D((0.5 * sz, 0.5 * sz), ang, sc)
        m[0, 2] += tx
        m[1, 2] += ty
        roi_bgr = cv2.warpAffine(
            roi_bgr, m, (is_sz, is_sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        pts_px = coords * sz
        ones = np.ones((pts_px.shape[0], 1), dtype=np.float32)
        pts_aug = (m @ np.hstack([pts_px, ones]).T).T
        coords = (pts_aug / sz).astype(np.float32)

        # 2. Warm Sand / Skin-Toned Background & Illumination Inoculation
        img_f = roi_bgr.astype(np.float32)
        img_f = img_f * random.uniform(0.82, 1.20) + random.uniform(-20.0, 20.0)
        if random.random() < 0.36:
            img_f[:, :, 2] *= random.uniform(1.02, 1.15)
            img_f[:, :, 1] *= random.uniform(0.98, 1.06)
            img_f[:, :, 0] *= random.uniform(0.85, 0.98)
        roi_bgr = np.clip(img_f, 0, 255).astype(np.uint8)

        # 3. Realistic Hair-Curtain, Hoodie, Headscarf, and Cap Occlusion Augmentation (Rule 4)
        occ = occ.copy()
        r_draw = random.random()
        if r_draw < 0.32:
            # Posterior hair curtain OR dark hoodie/headscarf covering ear (Porion/Articulare) and optionally Gonion
            po_x, po_y = int(coords[15, 0] * sz), int(coords[15, 1] * sz)
            go_x, go_y = int(coords[13, 0] * sz), int(coords[13, 1] * sz)
            cover_gonion = random.random() < 0.50
            base_col = random.choice(
                [
                    (14, 15, 18),   # black hoodie / dark hair
                    (32, 46, 72),   # dark brown hair
                    (85, 138, 182), # blonde curls
                    (42, 32, 128),  # red/burgundy headscarf
                    (195, 195, 205),# light scarf/turban
                ]
            )
            target_x = max(po_x, go_x if cover_gonion else po_x)
            x_hi = min(is_sz - 6, target_x + random.randint(14, 34))
            y_lo = max(0, po_y - random.randint(36, 68))
            y_hi = min(
                is_sz,
                (go_y + random.randint(18, 42)) if cover_gonion else (po_y + random.randint(32, 58)),
            )
            if x_hi > 16 and y_hi > y_lo + 18:
                overlay = roi_bgr.copy()
                # Curved polygon drape (mimics hoodie rim / hair sweep rather than axis-aligned box)
                pts_poly = np.array(
                    [
                        [0, y_lo],
                        [x_hi - random.randint(0, 12), y_lo],
                        [x_hi + random.randint(0, 10), (y_lo + y_hi) // 2],
                        [x_hi - random.randint(4, 18), y_hi],
                        [0, y_hi],
                    ],
                    dtype=np.int32,
                )
                mask_occ = np.zeros((is_sz, is_sz), dtype=np.uint8)
                cv2.fillPoly(mask_occ, [pts_poly], 255)
                cv2.fillPoly(overlay, [pts_poly], base_col)
                for sy in range(y_lo, y_hi, 4):
                    jit = random.randint(-15, 15)
                    scol = tuple(int(np.clip(c + jit, 0, 255)) for c in base_col)
                    cv2.line(overlay, (0, sy), (x_hi, sy + random.randint(-6, 6)), scol, 2, cv2.LINE_AA)
                roi_bgr = cv2.addWeighted(overlay, 0.94, roi_bgr, 0.06, 0)
                for k_check in (15, 14, 13):
                    kx = int(np.clip(round(coords[k_check, 0] * sz), 0, is_sz - 1))
                    ky = int(np.clip(round(coords[k_check, 1] * sz), 0, is_sz - 1))
                    if mask_occ[ky, kx] > 0:
                        occ[k_check] = 1.0
        elif r_draw < 0.40:
            # Cap / headband / turban brim covering Superior Forehead (idx 0)
            fh_x, fh_y = int(coords[0, 0] * sz), int(coords[0, 1] * sz)
            gl_y = int(coords[1, 1] * sz)
            y_brim = min(max(fh_y + 6, (fh_y + gl_y) // 2), is_sz - 10)
            if y_brim > 12:
                cap_col = random.choice([(22, 24, 28), (210, 215, 220), (45, 70, 115)])
                cv2.rectangle(roi_bgr, (0, 0), (min(is_sz, fh_x + 42), y_brim), cap_col, -1)
                occ[0] = 1.0

        return roi_bgr, coords, occ


def compute_batch_nme_na_me(
    pred_coords: torch.Tensor, gt_coords: torch.Tensor, gt_occ: torch.Tensor
) -> float:
    na = gt_coords[:, 2, :]
    me = gt_coords[:, 12, :]
    norm_d = torch.clamp(torch.norm(me - na, dim=-1, keepdim=True), min=0.15)
    err = torch.norm(pred_coords - gt_coords, dim=-1) / norm_d
    vis = 1.0 - gt_occ
    vis_sum = torch.clamp(vis.sum(dim=-1), min=1.0)
    per_img = (err * vis).sum(dim=-1) / vis_sum
    return float(per_img.mean().item() * 100.0)


def train_model(
    manifest_paths: list[Path],
    out_dir: Path,
    roi_size: int = 384,
    fpn_ch: int = 112,
    epochs_warmup: int = 15,
    epochs_finetune: int = 75,
    batch_size: int = 16,
    seed: int = 42,
) -> Path:
    seed_everything(seed)
    recs = load_verified_records(manifest_paths)
    if len(recs) < 40:
        raise RuntimeError(f"Expected >=40 audited records, got {len(recs)}")

    # Stratified deterministic 86/14 train/val split by (ethnicity, source)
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
        f"[Train DSNT v2] Audited={len(recs)} -> train={len(train_recs)}, val={len(val_recs)} | ROI={roi_size}x{roi_size} (grid={grid_size}x{grid_size})"
    )
    train_ds = AuditedProfileDataset(train_recs, roi_size=roi_size, augment=True)
    val_ds = AuditedProfileDataset(val_recs, roi_size=roi_size, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Train DSNT v2] Using device: {device}")

    model = ProfileCephDSNTNet(
        num_keypoints=len(PROFILE_LANDMARK_IDS),
        fpn_ch=fpn_ch,
        grid_size=grid_size,
        pretrained=True,
    ).to(device)

    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "profile_ceph_best.pt"
    best_val_nme = 999.0
    history: list[dict[str, float]] = []

    # Upweight Gonion (idx 13, 1.8x), Nasion (idx 2, 1.35x), Subnasale (idx 6, 1.25x), Pogonion/Menton (11/12, 1.25x)
    kp_weights = torch.ones(len(PROFILE_LANDMARK_IDS), dtype=torch.float32, device=device)
    kp_weights[13] = 1.85  # gonion_side
    kp_weights[2] = 1.35   # nasion_side
    kp_weights[6] = 1.25   # subnasale_side
    kp_weights[11] = 1.25  # pogonion_side
    kp_weights[12] = 1.25  # menton_side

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
            vec_loss = cephalometric_vector_loss(pred_c, gt_c, gt_o)
            pos_weight = torch.tensor(3.2, device=device)
            occ_loss = F.binary_cross_entropy_with_logits(occ_logits, gt_o, pos_weight=pos_weight)

            loss = w_loss + 0.35 * js_loss + 0.08 * vec_loss + 0.20 * occ_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(x_b)

        scheduler.step()
        tr_loss = tr_loss_sum / max(1, len(train_ds))

        model.eval()
        val_nmes = []
        with torch.no_grad():
            for x_b, gt_c, gt_o in val_loader:
                x_b = x_b.to(device)
                gt_c = gt_c.to(device)
                gt_o = gt_o.to(device)
                pred_c, _, _ = model(x_b)
                val_nmes.append(compute_batch_nme_na_me(pred_c, gt_c, gt_o) * len(x_b))
        val_nme = sum(val_nmes) / max(1, len(val_ds))
        history.append(
            {"epoch": epoch, "train_loss": round(tr_loss, 5), "val_nme_pct": round(val_nme, 3)}
        )

        if val_nme < best_val_nme:
            best_val_nme = val_nme
            torch.save(
                {
                    "epoch": epoch,
                    "roi_size": roi_size,
                    "fpn_ch": fpn_ch,
                    "val_nme_pct": round(best_val_nme, 4),
                    "train_samples": len(train_ds),
                    "val_samples": len(val_ds),
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt,
            )

        if epoch in (1, epochs_warmup, total_epochs) or epoch % 15 == 0:
            print(
                f"  Epoch {epoch:02d}/{total_epochs} | train_loss={tr_loss:.4f} | val_NME={val_nme:.2f}% (best={best_val_nme:.2f}%)"
            )

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[Train DSNT v2 Done] Best Val NME = {best_val_nme:.2f}% -> {best_ckpt}")
    return best_ckpt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--roi-size", type=int, default=384)
    parser.add_argument("--fpn-ch", type=int, default=112)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--finetune", type=int, default=75)
    args = parser.parse_args()
    train_model(
        args.manifests,
        args.out_dir,
        roi_size=args.roi_size,
        fpn_ch=args.fpn_ch,
        epochs_warmup=args.warmup,
        epochs_finetune=args.finetune,
    )


if __name__ == "__main__":
    main()
