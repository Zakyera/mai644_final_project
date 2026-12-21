"""Cross the two source point selectors with both tracking methods."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as kitti
from Module.Frontend.Matching import IMatcher
from Module.KeypointSelector import IKeypointSelector

BUDGET = 300
BORDER = 32
SEED = 6442026


def select_points(a, frame, match, selector, scene):
    h, w = a.shape
    mask = np.zeros_like(a)
    mask[BORDER : h - BORDER, BORDER : w - BORDER] = 255
    corners = cv2.goodFeaturesToTrack(a, BUDGET, 0.001, 20, mask=mask, blockSize=3)
    corners = corners.reshape(-1, 2).astype(int) if corners is not None else np.empty((0, 2), int)
    # The learned selector uses only the match tensors. Remove inference padding
    # before its native border mask, local minima and quality threshold are applied.
    native = IMatcher.Output(
        flow=match.flow[..., :h, :w],
        cov=match.cov[..., :h, :w],
        mask=None if match.mask is None else match.mask[..., :h, :w],
    )
    torch.manual_seed(SEED + scene)
    pixels = selector.select_point(frame, BUDGET, None, None, native).cpu().numpy()
    count = min(len(corners), len(pixels))
    assert count > 0
    for p in (corners, pixels):
        assert len(np.unique(p, axis=0)) == len(p) and mask[p[:, 1], p[:, 0]].all()
    return {"Kimera": corners[:count], "MAC-VO": pixels[:count]}, [len(corners), len(pixels)]


@torch.inference_mode()
def infer(scene, frontend, selector):
    a, b = [kitti.gray("image_2", scene, t) for t in (10, 11)]
    assert a.shape == b.shape
    intrinsics, baseline = kitti.camera_model(scene)
    f0, f1 = [kitti.stereo(scene, t, img, intrinsics, baseline) for t, img in [(10, a), (11, b)]]
    _, match = frontend.estimate_pair(f0, f1)
    groups, raw_counts = select_points(a, f0, match, selector, scene)
    parts = []
    for label, xy in groups.items():
        p = xy.astype(np.float32).reshape(-1, 1, 2)
        ends, status, _ = cv2.calcOpticalFlowPyrLK(
            a,
            b,
            p,
            p.copy(),
            winSize=(24, 24),
            maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.1),
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        )
        lk = ends.reshape(-1, 2) - xy
        ok = status.ravel().astype(bool) & np.isfinite(lk).all(axis=1)
        lk[~ok] = np.nan
        x, y = xy.T
        mac = match.flow[0, :, y, x].T.cpu().numpy()
        assert np.isfinite(mac).all()
        # The selectors and both endpoint predictions are complete before scoring.
        visible, gt = kitti.reference("flow_noc", scene, x, y, a.shape)
        h, w = a.shape
        eligible = visible & ((gt + xy >= 0) & (gt + xy <= [w - 1, h - 1])).all(axis=1)
        parts.append(
            pd.DataFrame(
                dict(
                    scene=scene,
                    selector=label,
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    gt_noc=visible,
                    eligible=eligible,
                    gt_u=gt[:, 0],
                    gt_v=gt[:, 1],
                    lk_ok=ok,
                    lk_u=lk[:, 0],
                    lk_v=lk[:, 1],
                    mac_u=mac[:, 0],
                    mac_v=mac[:, 1],
                )
            )
        )
    return pd.concat(parts, ignore_index=True), raw_counts


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    cfg, _ = kitti.load_config(kitti.REPO / "Config/Experiment/MACVO/MACVO_Fast.yaml")
    spec = cfg.Odometry.frontend
    weight = kitti.REPO / spec.args.weight
    digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    assert digest == json.loads((HERE.parent / "run.json").read_text())["checkpoint_sha256"]
    spec.args.weight = str(weight)
    frontend = kitti.IFrontend.instantiate(spec.type, spec.args)
    kp = cfg.Odometry.keypoint
    assert kp.type == "CovAwareSelector_NoDepth" and kp.args.mask_width == BORDER
    selector = IKeypointSelector.instantiate(kp.type, kp.args)
    frames, counts = [], []
    start = time.monotonic()
    for scene in range(200):
        rows, raw_counts = infer(scene, frontend, selector)
        frames.append(rows)
        counts.append(raw_counts)
        if scene == 0 or (scene + 1) % 25 == 0:
            print(f"{scene + 1}/200 scenes, {time.monotonic() - start:.0f} seconds", flush=True)
    data = pd.concat(frames, ignore_index=True)
    assert (
        data.scene.nunique() == 200 and not data[["scene", "selector", "x", "y"]].duplicated().any()
    )
    assert (data.groupby(["scene", "selector"]).size().unstack().nunique(axis=1) == 1).all()
    temp = HERE / "tracks.parquet.part"
    data.to_parquet(temp, index=False)
    temp.replace(HERE / "tracks.parquet")
    receipt = dict(
        checkpoint_sha256=digest,
        repo_revision=subprocess.check_output(
            ["git", "-C", str(kitti.REPO), "rev-parse", "HEAD"], text=True
        ).strip(),
        frontend=spec.type,
        selector=kp.type,
        selector_config=vars(kp.args),
        raw_counts_kimera_then_mac=counts,
        seed_base=SEED,
        budget=BUDGET,
        opencv=cv2.__version__,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        seconds=time.monotonic() - start,
        source=str(kitti.ROOT),
    )
    (HERE / "run.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
