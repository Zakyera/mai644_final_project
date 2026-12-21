"""Fit a binary stationarity classifier on development families only."""

from pathlib import Path

import numpy as np
import torch
from model import ROOT, head, normalise
from torch import nn

SEED = 731211
EPOCHS = 12
SCALE_PX = 2.0
BATCH = 2048


def fit(x, y, use, held, save=False, *, checkpoint_path=None, input_names=None):
    torch.manual_seed(SEED)
    mean = x[use].mean(axis=0, dtype=np.float64).astype("float32")
    scale = np.maximum(1e-4, x[use].std(axis=0, dtype=np.float64)).astype("float32")
    xx = torch.from_numpy(normalise(x, mean, scale)).cuda()
    tr = torch.from_numpy(np.flatnonzero(use)).cuda()
    yy = torch.from_numpy(y).cuda()
    net = head(x.shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.002)
    criterion = nn.BCEWithLogitsLoss()
    for _ in range(EPOCHS):
        net.train()
        order = tr[torch.randperm(len(tr), device="cuda")]
        for ids in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(xx[ids])[:, 0], yy[ids])
            loss.backward()
            opt.step()
    net.eval()
    if save:
        ck = dict(
            state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()},
            mean=torch.from_numpy(mean),
            scale=torch.from_numpy(scale),
            inputs=input_names,
            target_scale_px=SCALE_PX,
            epochs=EPOCHS,
            seed=SEED,
            encoder_sha256="bec6edd7e195bab863132f1e9659cdd26e6eaeae7cfd24a626828de294cf5b3a",
        )
        output = (
            ROOT / "kimera_motion_weight.pt" if checkpoint_path is None else Path(checkpoint_path)
        )
        tmp = output.with_suffix(".partial")
        torch.save(ck, tmp)
        tmp.replace(output)
        return
    with torch.inference_mode():
        ids = torch.from_numpy(np.flatnonzero(held)).cuda()
        return torch.cat([net(xx[i])[:, 0].sigmoid() for i in ids.split(8192)]).cpu().numpy()
