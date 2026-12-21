"""Image-only stationarity head. Native LK supplies the source location only."""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "motion"
sys.path.insert(0, str(BASE))
import model

INPUTS = [f"source_descriptor_{k}" for k in range(256)] + [
    "match_dx",
    "match_dy",
    "relative_dx",
    "relative_dy",
]
TARGET = "independent_motion_from_ground_truth_flow_pose_and_depth"


def feature_components(f0, f1, src, image_shape):
    h, w = image_shape
    gx, gy = np.meshgrid(np.linspace(0.1 * w, 0.9 * w, 10), np.linspace(0.1 * h, 0.9 * h, 8))
    anchors = np.stack([gx.ravel(), gy.ravel()], axis=1).astype("float32")
    points = torch.as_tensor(np.concatenate([anchors, src]), dtype=torch.float32, device=f0.device)
    axis = torch.arange(-4, 5, device=f0.device) * 8
    oy, ox = torch.meshgrid(axis, axis, indexing="ij")
    offsets = torch.stack([ox.ravel(), oy.ravel()], dim=1)
    source = model.sample(f0, points[:, None])[:, 0]
    dest = points[:, None] + offsets
    candidates = model.sample(f1, dest)
    score = F.cosine_similarity(source[:, None], candidates, dim=2)
    valid = (dest[:, :, 0] >= 0) & (dest[:, :, 0] < w) & (dest[:, :, 1] >= 0) & (dest[:, :, 1] < h)
    score = score.masked_fill(~valid, -2.0)
    peak = score.argmax(1)
    # Subcell peak of the local descriptor match in each image axis.
    row = torch.arange(len(peak), device=f0.device)
    adjustment = []
    for stride, index in [(1, peak % 9), (9, peak // 9)]:
        a = score[row, (peak - stride).clamp(0, 80)]
        b = score[row, peak]
        c = score[row, (peak + stride).clamp(0, 80)]
        denom = a - 2 * b + c
        ok = (index > 0) & (index < 8) & (a > -2) & (c > -2) & (denom < -1e-6)
        adjustment.append(
            torch.where(ok, ((a - c) * 0.5 / torch.where(ok, denom, 1.0)).clamp(-0.5, 0.5), 0.0)
        )
    shift = offsets[peak] + 8 * torch.stack(adjustment, dim=1)
    motion = shift.detach().cpu().numpy()
    aff, _ = cv2.estimateAffine2D(
        anchors, anchors + motion[: len(anchors)], method=cv2.RANSAC, ransacReprojThreshold=3.0
    )
    background = (
        np.c_[src, np.ones(len(src))] @ aff.T - src
        if aff is not None
        else np.median(motion[: len(anchors)], axis=0)
    )
    return source[len(anchors) :], shift[len(anchors) :], background


@torch.inference_mode()
def inputs(f0, f1, src, image_shape):
    if not len(src):
        return np.empty((0, len(INPUTS)), np.float32)
    source, shift, background = feature_components(f0, f1, src, image_shape)
    flow = shift.cpu().numpy()
    return np.column_stack([source.cpu().numpy(), flow / 8, (flow - background) / 8]).astype(
        "float32"
    )
