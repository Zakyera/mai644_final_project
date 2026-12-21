"""Pair Sintel motion references with independent two-image encoder measurements."""

import zipfile

import cv2
import numpy as np
import pandas as pd
import torch
from stationarity import BASE, INPUTS, ROOT, inputs, model

# stationarity adds the motion module directory to the search path.
from labels import DATA, DEPTH, camera, depth
from readers import decode


def ground_truth(d, scene, i, table):
    k0, e0 = camera(d, scene, i)
    k1, e1 = camera(d, scene, i + 1)
    d0 = depth(d, scene, i)
    d1 = depth(d, scene, i + 1)
    src = table[["sx", "sy"]].to_numpy()
    dest = table[["ref_x", "ref_y"]].to_numpy()
    a, b = src.astype(int).T
    r = e1 @ np.linalg.inv(e0)
    z_static = (
        (np.c_[src, np.ones(len(src))] @ np.linalg.inv(k0).T * d0[b, a, None]) @ r[:3, :3].T
        + r[:3, 3]
    )[:, 2]
    base = np.floor(dest).astype(int)
    x, y = base.T
    dx, dy = (dest - base).T
    xx = np.minimum(x + 1, d1.shape[1] - 1)
    yy = np.minimum(y + 1, d1.shape[0] - 1)
    corners = np.column_stack([d1[y, x], d1[y, xx], d1[yy, x], d1[yy, xx]]).astype(float)
    smooth = (
        (xx > x)
        & (yy > y)
        & (corners.min(1) > 0)
        & (corners.max(1) < 1e8)
        & (np.ptp(corners, axis=1) < 0.05 * corners.mean(1))
    )
    coef = np.column_stack([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy])
    with np.errstate(divide="ignore", invalid="ignore"):
        z_observed = 1 / np.sum(coef / corners, axis=1)
        relative = np.abs(z_observed / z_static - 1)
    good = smooth & (z_static > 0) & np.isfinite(relative)
    shift = table.motion_px.to_numpy()
    static = good & (shift <= 0.5) & (relative <= 0.005)
    moving = good & ((shift >= 3.0) | (relative >= 0.02))
    return static, moving


@torch.inference_mode()
def main():
    out = ROOT / "features"
    out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    encoder = model.get_encoder()
    with (
        zipfile.ZipFile(DATA / DEPTH) as d,
        zipfile.ZipFile(DATA / "MPI-Sintel-training_images.zip") as archive,
    ):
        for path in sorted((BASE / "labels").glob("*.parquet")):
            scene = path.stem
            dst = out / (scene + ".npz")
            if dst.exists():
                continue
            table = pd.read_parquet(path)
            xs = []
            ys = []
            ids = []
            pairs = []

            def image(n):
                return decode(archive.read(f"training/final/{scene}/frame_{n:04d}.png"))

            last = None
            for i, chunk in table.groupby("pair", sort=True):
                i = int(i)
                if last != i:
                    f0 = model.encode(encoder, image(i))
                cur = image(i + 1)
                f1 = model.encode(encoder, cur)
                stationary, moving = ground_truth(d, scene, i, chunk)
                use = stationary | moving
                if use.any():
                    src = chunk.loc[use, ["sx", "sy"]].to_numpy(dtype="float32")
                    # The background grid is fixed and independent of the selected training points.
                    xs.append(inputs(f0, f1, src, cur.shape[:2]).astype("float16"))
                    ys.append(stationary[use])
                    ids.append(chunk.row.to_numpy()[use])
                    pairs.append(np.full(len(src), i))
                f0 = f1
                last = i + 1
            X = np.concatenate(xs)
            assert np.isfinite(X).all() and X.shape[1] == len(INPUTS)
            temp = dst.with_suffix(".partial.npz")
            np.savez(
                temp, x=X, y=np.concatenate(ys), row=np.concatenate(ids), pair=np.concatenate(pairs)
            )
            temp.replace(dst)
            print(scene, len(X), flush=True)


if __name__ == "__main__":
    main()
