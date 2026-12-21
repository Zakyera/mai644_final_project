"""Frozen temporal MAC-VO Fast frontend for image-only tracking benchmarks."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
KITTI = HERE.parent / "kitti_2015"
sys.path.insert(0, str(KITTI))
from run import REPO, IFrontend, gray, load_config


def make_model():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(0)
    cfg, _ = load_config(REPO / "Config/Experiment/MACVO/MACVO_Fast.yaml")
    spec = cfg.Odometry.frontend
    weight = REPO / spec.args.weight
    assert (
        hashlib.sha256(weight.read_bytes()).hexdigest()
        == json.loads((KITTI / "run.json").read_text())["checkpoint_sha256"]
    )
    spec.args.weight = str(weight)
    return IFrontend.instantiate(spec.type, spec.args)


def tensor(img):
    h, w = img.shape
    pad = cv2.copyMakeBorder(img, 0, (-h) % 32, 0, (-w) % 32, cv2.BORDER_REPLICATE)
    return torch.from_numpy(pad).float().div_(255)[None, None].repeat(1, 3, 1, 1).to("cuda")


@torch.inference_mode()
def predict(model, a, b, *, batch=2):
    a, b = tensor(a), tensor(b)
    if batch == 2:
        a, b = torch.cat([b, a], dim=0), torch.cat([b, b], dim=0)
    shape = a.shape
    if model.cuda_graph is not None and model.cuda_graph.shape != shape:
        model.cuda_graph = None
        torch.cuda.empty_cache()
    flow, var = model.cuda_graph_estimate(a, b)
    return flow[-1].float().cpu().numpy(), var[-1].float().cpu().numpy()


def check():
    model = make_model()
    saved = pd.read_parquet(KITTI / "tracks.parquet")
    checks = []
    for batch in (2,):
        for scene in (0, 42, 137):
            d = saved[saved.scene == scene]
            a, b = [gray("image_2", scene, t) for t in (10, 11)]
            # Reuse the KITTI protocol's common 384 x 1248 canvas even on narrower scenes.
            a, b = [
                cv2.copyMakeBorder(
                    i, 0, 384 - i.shape[0], 0, 1248 - i.shape[1], cv2.BORDER_REPLICATE
                )
                for i in (a, b)
            ]
            flow, var = predict(model, a, b, batch=batch)
            x, y = d.x.to_numpy(), d.y.to_numpy()
            delta = np.linalg.norm(flow[:, y, x].T - d[["mac_du", "mac_dv"]].to_numpy(), axis=1)
            ref = d[["mac_var_u", "mac_var_v"]].to_numpy()
            sig = np.abs(np.sqrt(var[:, y, x].T.sum(axis=1)) - np.sqrt(ref.sum(axis=1)))
            row = dict(
                scene=scene,
                batch=batch,
                n=len(x),
                median_flow_px=float(np.median(delta)),
                max_flow_px=float(delta.max()),
                median_sigma_px=float(np.median(sig)),
                max_sigma_px=float(sig.max()),
            )
            checks.append(row)
            print(row, flush=True)
    (HERE / "temporal_check.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    check()
