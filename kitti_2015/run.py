"""Run pretrained MAC-VO Fast and Kimera-configured image-only LK on KITTI 2015."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pypose as pp
import torch

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ["MACVO_ROOT"]).resolve()
ROOT = Path(os.environ["DATA_ROOT"]).resolve() / "KITTI/flow_2015/training"
sys.path.insert(0, str(REPO))
from DataLoader.Interface import StereoData
from Module.Frontend.Frontend import IFrontend
from Utility.Config import load_config

H, W = 384, 1248
SEED = 20261210


def gray(camera, scene, instant):
    path = ROOT / camera / f"{scene:06d}_{instant}.png"
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def tensor(image):
    h, w = image.shape
    padded = cv2.copyMakeBorder(image, 0, H - h, 0, W - w, cv2.BORDER_REPLICATE)
    return torch.from_numpy(padded).float().div_(255)[None, None].repeat(1, 3, 1, 1)


def stereo(scene, instant, left, intrinsics, baseline):
    right = gray("image_3", scene, instant)
    assert right.shape == left.shape
    # The scene-flow archive contains isolated pairs. Only the image tensors,
    # focal length and stereo baseline are consumed by estimate_pair().
    return StereoData(
        T_BS=pp.identity_SE3(1),
        K=intrinsics,
        baseline=baseline,
        time_ns=[instant],
        height=H,
        width=W,
        imageL=tensor(left),
        imageR=tensor(right),
    )


def camera_model(scene):
    values = {}
    for line in (ROOT / "calib_cam_to_cam" / f"{scene:06d}.txt").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("P_rect_02", "P_rect_03"):
            values[key] = np.fromstring(value, sep=" ").reshape(3, 4)
    left, right = values["P_rect_02"], values["P_rect_03"]
    baseline = left[0, 3] / left[0, 0] - right[0, 3] / right[0, 0]
    assert 0.4 < baseline < 0.7
    return torch.tensor(left[:, :3].copy(), dtype=torch.float32)[None], torch.tensor([baseline])


def reference(subdir, scene, x, y, shape):
    f = cv2.imread(str(ROOT / subdir / f"{scene:06d}_10.png"), cv2.IMREAD_UNCHANGED)
    assert f.dtype == np.uint16 and f.shape == (*shape, 3)
    raw = f[y, x]
    # OpenCV returns BGR. KITTI RGB stores horizontal flow, vertical flow, valid.
    valid = raw[:, 0] != 0
    flow = (raw[:, [2, 1]].astype(np.float64) - 32768) / 64
    flow[~valid] = np.nan
    return valid, flow


def infer(scene, frontend):
    a, b = [gray("image_2", scene, t) for t in (10, 11)]
    assert a.shape == b.shape and a.shape[0] <= H and a.shape[1] <= W
    k, base = camera_model(scene)
    f0, f1 = [stereo(scene, instant, image, k, base) for instant, image in [(10, a), (11, b)]]
    pts = cv2.goodFeaturesToTrack(a, 300, 0.001, 20, blockSize=3)
    endpoint, status, l1 = cv2.calcOpticalFlowPyrLK(
        a,
        b,
        pts,
        pts.copy(),
        winSize=(24, 24),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.1),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )
    pts = pts.reshape(-1, 2)
    assert np.array_equal(pts, pts.astype(int))
    x, y = pts.astype(int).T
    lk_flow = endpoint.reshape(-1, 2) - pts
    lk_ok = status.ravel().astype(bool) & np.isfinite(lk_flow).all(axis=1)
    lk_flow[~lk_ok] = np.nan
    l1 = l1.ravel()
    l1[~lk_ok] = np.nan
    assert np.isfinite(l1[lk_ok]).all()
    _, match = frontend.estimate_pair(f0, f1)
    assert match.flow.shape == (1, 2, H, W)
    learned = match.flow[0, :, y, x].T.contiguous().cpu().numpy()
    cov = match.cov[0, :, y, x].T.contiguous().cpu().numpy()
    assert np.isfinite(learned).all() and np.isfinite(cov).all()
    assert (cov[:, :2] > 0).all() and (cov[:, 0] * cov[:, 1] > cov[:, 2] ** 2).all()

    seen, noc = reference("flow_noc", scene, x, y, a.shape)
    valid, gt = reference("flow_occ", scene, x, y, a.shape)
    assert np.all(valid[seen]) and np.array_equal(gt[seen], noc[seen])
    height, width = a.shape
    in_frame = ((pts + gt >= 0) & (pts + gt <= [width - 1, height - 1])).all(axis=1)
    return pd.DataFrame(
        dict(
            scene=scene,
            query=np.arange(len(pts)),
            width=width,
            height=height,
            x=x,
            y=y,
            gt_valid=valid,
            gt_noc=seen,
            gt_in_frame=in_frame,
            gt_du=gt[:, 0],
            gt_dv=gt[:, 1],
            lk_ok=lk_ok,
            lk_du=lk_flow[:, 0],
            lk_dv=lk_flow[:, 1],
            lk_l1=l1,
            mac_du=learned[:, 0],
            mac_dv=learned[:, 1],
            mac_var_u=cov[:, 0],
            mac_var_v=cov[:, 1],
            mac_cov_uv=cov[:, 2],
        )
    )


def main():
    np.random.seed(0)
    torch.manual_seed(0)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    cfg, _ = load_config(REPO / "Config/Experiment/MACVO/MACVO_Fast.yaml")
    spec = cfg.Odometry.frontend
    weight = REPO / spec.args.weight
    weight_hash = hashlib.sha256(weight.read_bytes()).hexdigest()
    assert weight_hash == "bec6edd7e195bab863132f1e9659cdd26e6eaeae7cfd24a626828de294cf5b3a"
    spec.args.weight = str(weight)
    frontend = IFrontend.instantiate(spec.type, spec.args)
    dev = sorted(int(i) for i in np.random.default_rng(SEED).choice(200, 40, replace=False))
    frames = []
    start = time.monotonic()
    for scene in range(200):
        frames.append(infer(scene, frontend))
        if (scene + 1) % 25 == 0 or scene == 0:
            print(
                f"Completed {scene + 1}/200 scenes in {time.monotonic() - start:.1f} s", flush=True
            )
    data = pd.concat(frames, ignore_index=True)
    data["development"] = data.scene.isin(dev)
    assert data.scene.nunique() == 200 and not data[["scene", "x", "y"]].duplicated().any()
    tmp = HERE / "tracks.parquet.part"
    data.to_parquet(tmp, index=False)
    tmp.replace(HERE / "tracks.parquet")
    receipt = dict(
        source=str(ROOT),
        checkpoint_sha256=weight_hash,
        repo_revision=subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip(),
        frontend=spec.type,
        encoder_dtype=spec.args.enc_dtype,
        decoder_dtype=spec.args.dec_dtype,
        opencv=cv2.__version__,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        padding_hw=[H, W],
        scenes=200,
        queries=len(data),
        development_scene_ids=dev,
        split_seed=SEED,
        wall_seconds=time.monotonic() - start,
        peak_gpu_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    )
    (HERE / "run.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
