"""7-Channel Prior-Guided MobileNetV3-Small + Lite-FPN + DSNT 22-Point Frontal Boundary Architecture."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FrontalBoundaryDSNTNet(nn.Module):
    """
    22-keypoint + 22-occlusion Frontal Craniofacial Boundary & Hairline/Neck/Ear Landmarker.
    Input:  x [B, 7, 384, 384] = 3-ch ImageNet-normalized RGB + 4-ch MediaPipe geometric prior maps
    Output:
      - coords:   [B, 22, 2] sub-pixel normalized coordinates in [0, 1]^2 via 96x96 DSNT
      - conf:     [B, 22]    phase-invariant 7x7 local probability mass in [0, 1]
      - occ_prob: [B, 22]    Rule-4 occlusion probability in [0, 1]
    """

    def __init__(
        self,
        num_keypoints: int = 22,
        in_channels: int = 7,
        fpn_ch: int = 112,
        grid_size: int = 96,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.num_keypoints = num_keypoints
        self.in_channels = in_channels
        self.fpn_ch = fpn_ch
        self.grid_size = grid_size

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_small(weights=weights).features

        # Expand first conv from 3 -> 7 channels while keeping pretrained RGB filters intact
        old_conv: nn.Conv2d = backbone[0][0]
        new_conv = nn.Conv2d(
            in_channels,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )
        with torch.no_grad():
            nn.init.zeros_(new_conv.weight)
            new_conv.weight[:, :3, :, :] = old_conv.weight
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        backbone[0][0] = new_conv

        self.stage_s4 = backbone[:2]
        self.stage_s8 = backbone[2:4]
        self.stage_s16 = backbone[4:9]
        self.stage_s32 = backbone[9:]

        self.lat32 = nn.Conv2d(576, fpn_ch, kernel_size=1, bias=False)
        self.lat16 = nn.Conv2d(48, fpn_ch, kernel_size=1, bias=False)
        self.lat8 = nn.Conv2d(24, fpn_ch, kernel_size=1, bias=False)
        self.lat4 = nn.Conv2d(16, fpn_ch, kernel_size=1, bias=False)

        self.smooth16 = DepthwiseSeparableBlock(fpn_ch, fpn_ch)
        self.smooth8 = DepthwiseSeparableBlock(fpn_ch, fpn_ch)
        self.smooth4 = DepthwiseSeparableBlock(fpn_ch, fpn_ch)

        self.heatmap_head = nn.Sequential(
            DepthwiseSeparableBlock(fpn_ch, fpn_ch),
            DepthwiseSeparableBlock(fpn_ch, fpn_ch),
            nn.Conv2d(fpn_ch, num_keypoints, kernel_size=1, bias=True),
        )

        self.occ_fc = nn.Sequential(
            nn.Linear(fpn_ch * 2, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(64, 1),
        )

        ticks = (torch.arange(grid_size, dtype=torch.float32) + 0.5) / float(grid_size)
        gy, gx = torch.meshgrid(ticks, ticks, indexing="ij")
        self.register_buffer("grid_x", gx.view(1, 1, grid_size, grid_size), persistent=False)
        self.register_buffer("grid_y", gy.view(1, 1, grid_size, grid_size), persistent=False)

    def freeze_early_backbone(self, freeze: bool = True) -> None:
        # Always keep first 7-ch conv trainable so prior-anchor channels adapt during warmup!
        for p in self.stage_s8.parameters():
            p.requires_grad = not freeze
        for idx, sub in enumerate(self.stage_s4):
            if idx > 0:
                for p in sub.parameters():
                    p.requires_grad = not freeze

    def forward_with_maps(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f4 = self.stage_s4(x)
        f8 = self.stage_s8(f4)
        f16 = self.stage_s16(f8)
        f32 = self.stage_s32(f16)

        p32 = self.lat32(f32)
        p16 = self.smooth16(
            self.lat16(f16) + F.interpolate(p32, size=f16.shape[2:], mode="bilinear", align_corners=False)
        )
        p8 = self.smooth8(
            self.lat8(f8) + F.interpolate(p16, size=f8.shape[2:], mode="bilinear", align_corners=False)
        )
        p4 = self.smooth4(
            self.lat4(f4) + F.interpolate(p8, size=f4.shape[2:], mode="bilinear", align_corners=False)
        )

        raw_hm = self.heatmap_head(p4)
        bsz, k_pts, gh, gw = raw_hm.shape
        prob = F.softmax(raw_hm.view(bsz, k_pts, gh * gw), dim=-1).view(bsz, k_pts, gh, gw)

        exp_x = (prob * self.grid_x).sum(dim=(2, 3))
        exp_y = (prob * self.grid_y).sum(dim=(2, 3))
        coords = torch.stack([exp_x, exp_y], dim=-1)

        local_mass = F.avg_pool2d(prob, kernel_size=7, stride=1, padding=3) * 49.0
        conf = torch.clamp(local_mass.view(bsz, k_pts, gh * gw).max(dim=-1)[0], 0.0, 1.0)

        p4_flat = p4.view(bsz, p4.shape[1], gh * gw)
        prob_flat = prob.view(bsz, k_pts, gh * gw)
        local_feats = torch.bmm(prob_flat, p4_flat.transpose(1, 2))
        global_feat = p32.mean(dim=(2, 3)).unsqueeze(1).expand(-1, k_pts, -1)
        occ_logits = self.occ_fc(torch.cat([local_feats, global_feat], dim=-1)).squeeze(-1)

        return coords, conf, occ_logits, prob

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        coords, conf, occ_logits, _ = self.forward_with_maps(x)
        return coords, conf, torch.sigmoid(occ_logits)


def wing_loss(
    pred: torch.Tensor, target: torch.Tensor, w: float = 0.035, eps: float = 0.006
) -> torch.Tensor:
    diff = torch.abs(pred - target)
    c = w - w * math.log(1.0 + w / eps)
    small = w * torch.log(1.0 + diff / eps)
    large = diff - c
    return torch.where(diff < w, small, large)


def js_divergence_2d(
    prob: torch.Tensor,
    target_coords: torch.Tensor,
    grid_x: torch.Tensor,
    grid_y: torch.Tensor,
    sigma_cells: float = 1.75,
) -> torch.Tensor:
    bsz, k_pts, gh, _ = prob.shape
    sigma_norm = sigma_cells / float(gh)
    tx = target_coords[:, :, 0].view(bsz, k_pts, 1, 1)
    ty = target_coords[:, :, 1].view(bsz, k_pts, 1, 1)
    d2 = (grid_x - tx) ** 2 + (grid_y - ty) ** 2
    g_unnorm = torch.exp(-0.5 * d2 / (sigma_norm * sigma_norm))
    g_prob = g_unnorm / (g_unnorm.sum(dim=(2, 3), keepdim=True) + 1e-12)

    eps = 1e-8
    m = 0.5 * (prob + g_prob)
    kl_pm = (prob * (torch.log(prob + eps) - torch.log(m + eps))).sum(dim=(2, 3))
    kl_gm = (g_prob * (torch.log(g_prob + eps) - torch.log(m + eps))).sum(dim=(2, 3))
    return 0.5 * (kl_pm + kl_gm)


def frontal_anthropometric_span_loss(
    pred_c: torch.Tensor, gt_c: torch.Tensor, gt_occ: torch.Tensor
) -> torch.Tensor:
    """
    Directly supervise transverse widths & mandibular slope vectors (Bitemporal, Bizygomatic,
    Bigonial, Chin Width, Neck Width, Jaw Frontal Slope R/L, Total Face Height) so anthropometric
    ratios (FWHR, Jaw Width %, Neck Width %, Jaw Frontal Angle) stay geometrically coherent.
    """
    pairs = [
        (0, 1),    # trichion -> menton (facial height vector)
        (2, 3),    # temp_r -> temp_l
        (4, 5),    # zygo_r -> zygo_l (bizygomatic span)
        (6, 7),    # gonion_r -> gonion_l (bigonial span)
        (8, 9),    # chin_r -> chin_l
        (10, 11),  # neck_r -> neck_l
        (6, 8),    # gonion_r -> chin_r (right mandibular slope)
        (7, 9),    # gonion_l -> chin_l (left mandibular slope)
        (4, 6),    # zygo_r -> gonion_r (right cheek taper)
        (5, 7),    # zygo_l -> gonion_l (left cheek taper)
    ]
    losses = []
    for i_a, i_b in pairs:
        vis = (1.0 - gt_occ[:, i_a]) * (1.0 - gt_occ[:, i_b])
        dp = pred_c[:, i_b, :] - pred_c[:, i_a, :]
        dg = gt_c[:, i_b, :] - gt_c[:, i_a, :]
        # Combine L1 vector difference (width accuracy) + cosine direction (jaw angle accuracy)
        vec_l1 = torch.abs(dp - dg).mean(dim=-1)
        cos_sim = (F.normalize(dp, dim=-1, eps=1e-5) * F.normalize(dg, dim=-1, eps=1e-5)).sum(dim=-1)
        losses.append(((vec_l1 + 0.35 * (1.0 - cos_sim)) * vis).mean())
    return torch.stack(losses).mean()
