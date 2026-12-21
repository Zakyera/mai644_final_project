"""Consume only released stereo pairs. Publish optimized IMU poses without final map refinement."""

import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

C = Path(__file__).resolve().parent
REPO = Path(os.environ["MACVO_ROOT"]).resolve()
sys.path.insert(0, str(REPO))
import numpy as np

RECORD = struct.Struct("<5q12d")
RELEASE = struct.Struct("<qq")
import cv2


def make_maps(z):
    maps = [
        cv2.fisheye.initUndistortRectifyMap(
            z["K_" + side], z["D_" + side], z["R" + i], z["P" + i], (640, 480), cv2.CV_32FC1
        )
        for i, side in [("1", "left"), ("2", "right")]
    ]
    return maps


def run(output):
    cfg = json.loads((output / "run.json").read_text())
    d = Path(os.environ["GRANDTOUR_ROOT"]).resolve() / cfg["mission"]
    os.chdir(REPO)
    import cv2
    import pypose as pp
    import torch
    from DataLoader import StereoData, StereoFrame
    from Odometry.MACVO import MACVO
    from scipy.spatial.transform import Rotation
    from Utility.Config import asNamespace, load_config

    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ck = REPO / "Model/MACVO_FrontendCov.pth"
    with ck.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "bec6edd7e195bab863132f1e9659cdd26e6eaeae7cfd24a626828de294cf5b3a"
        )
    z = dict(np.load(d / "rectification.npz"))
    idx = dict(np.load(d / "images.npz"))
    if cfg["mode"] == "bench":
        idx = {k: v[cfg["start_index"] :] for k, v in idx.items()}
    pre = cfg.get("pre_imu", 2)
    ts = idx["stamps"][: cfg["limit"] + pre]
    tuning = cfg.get("tuning", dict(width=640, height=480, iterations=12))
    w, h, steps = (int(tuning[k]) for k in ("width", "height", "iterations"))
    assert 4 * h == 3 * w and w % 8 == h % 8 == 0 and 192 <= h <= 480 and 1 <= steps <= 12
    if w == 640:
        maps = make_maps(z)
    else:
        # Resize the virtual stereo cameras, preserving pixel centers, FoV and baseline.
        scale = w / 640
        S = np.array([[scale, 0, (scale - 1) / 2], [0, scale, (scale - 1) / 2], [0, 0, 1.0]])
        for key in ["P1", "P2"]:
            z[key] = S @ z[key]
        maps = [
            cv2.fisheye.initUndistortRectifyMap(
                z["K_" + side], z["D_" + side], z["R" + i], z["P" + i], (w, h), cv2.CV_32FC1
            )
            for i, side in [("1", "left"), ("2", "right")]
        ]
    camk = torch.tensor(z["P1"][:3, :3], dtype=torch.float32).unsqueeze(0)
    baseline = torch.tensor([-z["P2"][0, 3] / z["P2"][0, 0]], dtype=torch.float32)
    camera_from_imu = np.linalg.inv(z["imu_from_mac"])
    _, config = load_config(REPO / "Config/Experiment/MACVO/MACVO_Fast.yaml")
    if "tuning" in cfg:
        config["Odometry"]["frontend"]["args"]["decoder_depth"] = steps
    system = MACVO.from_config(
        asNamespace(
            {
                "Project": "live_" + d.name,
                "Odometry": config["Odometry"],
                "Data": {"args": {"mission": d.name}, "start_idx": 0, "end_idx": None},
            }
        )
    )
    assert system.Optimizer.is_parallel_mode
    assert system.Frontend.model.memory_decoder.depth == steps
    (output / "camera.json").write_text(
        json.dumps(
            dict(width=w, height=h, iterations=steps, K=camk.tolist(), baseline=baseline.item()),
            indent=2,
        )
    )
    feed = [os.open(output / ch / "released.bin", os.O_RDONLY) for ch in cfg["channels"]]

    def available(i):
        start = time.monotonic()
        for fd in feed:
            while True:
                rec = os.pread(fd, 16, (i - pre) * 16)
                if len(rec) == 16:
                    stamp, release = RELEASE.unpack(rec)
                    assert stamp == ts[i] and release <= time.monotonic_ns(), (stamp, ts[i])
                    break
                if (output / "STOP").exists() or time.monotonic() - start > 120:
                    raise RuntimeError("sensor delivery stalled")
                time.sleep(0.001)

    def frame(i, fd):
        imgs = []
        for j, key in enumerate(["left", "right"]):
            start, rawlen, imglen, _ = idx[key][i]
            jpeg = os.pread(fd, int(imglen), int(start + rawlen - imglen))
            im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
            assert im.shape == (1080, 1440)
            im = cv2.remap(im, *maps[j], cv2.INTER_LINEAR)
            imgs.append(
                torch.from_numpy(im).float().div_(255.0).view(1, 1, h, w).repeat(1, 3, 1, 1)
            )
        return StereoFrame(
            idx=[i],
            time_ns=[int(ts[i])],
            stereo=StereoData(
                T_BS=pp.identity_SE3(1, dtype=torch.float64),
                K=camk,
                baseline=baseline,
                width=w,
                height=h,
                time_ns=[int(ts[i])],
                imageL=imgs[0],
                imageR=imgs[1],
            ),
        )

    lost = 0
    started = time.monotonic()
    try:
        with (
            (d / "image_messages.bin").open("rb") as raw,
            (output / "mac.bin").open("ab", buffering=0) as writer,
            (output / "inference.txt").open("w", buffering=1) as log,
        ):
            assert writer.tell() == 0
            i = 0
            last = -1
            sequence = 0
            next_refresh = pre
            if pre == 0:
                (output / "ready").write_text("No pre-IMU pairs. Waiting for first release.\n")
            while i < len(ts):
                if i >= pre:
                    available(i)
                    if cfg["mode"] == "fresh" and i >= next_refresh:
                        # Keep a short contiguous run and then jump to the latest available stereo pair.
                        latest = min(len(ts) - 1, pre - 1 + os.fstat(feed[0]).st_size // 16)
                        # Prefer an already published Kimera keyframe as the start
                        # of each 3-image burst. No future keyframe schedule is read.
                        start_idx = latest
                        fn = output / "real/decisions.txt"
                        if fn.exists():
                            with fn.open("rb") as current:
                                current.seek(max(0, fn.stat().st_size - 4096))
                                for line in reversed(current.read().splitlines()):
                                    parts = line.split()
                                    if len(parts) == 14 and parts[0] == b"0":
                                        k = int(np.searchsorted(ts, int(parts[2])))
                                        if i <= k <= latest and latest - k <= 3:
                                            start_idx = k
                                        break
                        i = max(i, start_idx)
                        available(i)
                        next_refresh = i + 3
                begin = time.monotonic_ns()
                pair = frame(i, raw.fileno())
                system.run(pair)
                # The default pipeline receives this result during the next call.
                # Flush it now. Nothing from a subsequent frame is needed.
                system.Optimizer.write_map(system.graph)
                node = system.graph.frames.data
                assert int(node["time_ns"][sequence].item()) == ts[i]
                bad = int(node["need_interp"][sequence].item())
                pose = node["pose"][sequence].detach().cpu().numpy().reshape(7)
                mat = np.eye(4)
                mat[:3, 3] = pose[:3]
                mat[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
                body = mat @ camera_from_imu
                assert np.isfinite(body).all()
                # A missing frame invalidates any switch spanning that gap.
                lost += bad + int(i != last + 1)
                ready = time.monotonic_ns()
                assert (
                    writer.write(RECORD.pack(int(ts[i]), ready, i, lost, bad, *body[:3].ravel()))
                    == RECORD.size
                )
                print(i, int(ts[i]), begin, ready, bad, lost, file=log)
                if i == pre - 1:
                    (output / "ready").write_text(f"{pre} pre-IMU pairs processed.\n")
                    started = time.monotonic()
                if i % 250 == 0:
                    print("MAC", i, len(ts), round(time.monotonic() - started, 2), flush=True)
                sequence += 1
                last = i
                i += 1
        print("Finished", len(ts), sequence, lost, flush=True)
    finally:
        system.Optimizer.terminate()
        for fd in feed:
            os.close(fd)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
