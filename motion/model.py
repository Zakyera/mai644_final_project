"""MAC-VO feature encoder, sampler and our stationarity classifier."""

import hashlib
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ["DATA_ROOT"]).resolve()
REPO = Path(os.environ["MACVO_ROOT"]).resolve()
sys.path.insert(1, str(REPO))
from Module.Network.FlowFormer.core.twins_svt import TwinsSVTLarge
from torch import nn

LK_SETTINGS = dict(
    winSize=(24, 24),
    maxLevel=4,
    criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.1),
)


def get_encoder():
    checkpoint = REPO / "Model/MACVO_FrontendCov.pth"
    with checkpoint.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "bec6edd7e195bab863132f1e9659cdd26e6eaeae7cfd24a626828de294cf5b3a"
        )
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    state = {k.removeprefix("module."): v for k, v in state.items()}
    extractor = TwinsSVTLarge(pretrained=False)
    projector = torch.nn.Conv2d(256, 256, 1, bias=False)
    for module, prefix in [
        (extractor, "memory_encoder.feat_encoder."),
        (projector, "memory_encoder.channel_convertor."),
    ]:
        weights = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        # The released checkpoint includes a classifier norm removed by the truncated encoder.
        extra = set(weights) - set(module.state_dict())
        assert extra <= {"svt.norm.weight", "svt.norm.bias"}, extra
        module.load_state_dict({k: v for k, v in weights.items() if k not in extra}, strict=True)
    return (
        torch.nn.Sequential(extractor, projector)
        .eval()
        .requires_grad_(False)
        .to("cuda", dtype=torch.float16)
    )


def encode(net, gray):
    h, w = gray.shape
    padded = cv2.copyMakeBorder(gray, 0, (-h) % 32, 0, (-w) % 32, cv2.BORDER_REPLICATE)
    x = torch.from_numpy(padded).cuda().float().div_(255).mul_(2).sub_(1).half()
    y = net(x[None, None].repeat(1, 3, 1, 1))
    assert tuple(y.shape) == (1, 256, padded.shape[0] // 8, padded.shape[1] // 8)
    return y.float()


def sample(fmap, pixels):
    h, w = fmap.shape[-2:]
    # The first feature cell covers the first 8 x 8 image pixels.
    norm = (pixels + 0.5) * pixels.new_tensor([2 / (8 * w), 2 / (8 * h)]) - 1
    out = F.grid_sample(fmap, norm[None], align_corners=False, padding_mode="border")
    return out[0].permute(1, 2, 0)


def normalise(x, mean, std):
    return np.clip((x - mean) / std, -8, 8).astype("float32")


def head(dim):
    return nn.Sequential(
        nn.Linear(dim, 96),
        nn.SiLU(),
        nn.Dropout(0.18),
        nn.Linear(96, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
