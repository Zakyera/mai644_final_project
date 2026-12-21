"""Generate offline references. Ground-truth data are never read by model.py or extract.py."""

import argparse
import json
import os
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ["DATA_ROOT"]).resolve()
DATA = DATA_ROOT / "CV_Tracking/Sintel"
DEPTH = "MPI-Sintel-depth-training-20150305.zip"
sys.path.insert(0, str(ROOT.parent / "external"))
from readers import decode, flo


def camera(archive, scene, i):
    b = archive.read(f"training/camdata_left/{scene}/frame_{i:04d}.cam")
    assert len(b) == 172 and struct.unpack_from("<f", b)[0] == 202021.25
    vals = np.frombuffer(b, dtype="<f8", offset=4)
    k = vals[:9].reshape(3, 3)
    e = np.eye(4)
    e[:3] = vals[9:].reshape(3, 4)
    assert np.allclose(e[:3, :3].T @ e[:3, :3], np.eye(3), atol=2e-5)
    assert np.isclose(np.linalg.det(e[:3, :3]), 1, atol=2e-5)
    return k, e


def depth(archive, scene, i):
    b = archive.read(f"training/depth/{scene}/frame_{i:04d}.dpt")
    tag, w, h = struct.unpack_from("<fii", b)
    assert tag == 202021.25 and (w, h) == (1024, 436)
    return np.frombuffer(b, "<f4", offset=12).reshape(h, w)


def project(src, z, cam0, cam1, mode):
    k0, e0 = cam0
    k1, e1 = cam1
    rays = np.column_stack([src, np.ones(len(src))]) @ np.linalg.inv(k0).T
    if mode == "range":
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    # P = K E, so E maps world to camera.
    rel = e1 @ np.linalg.inv(e0)
    points = (rays * z[:, None]) @ rel[:3, :3].T + rel[:3, 3]
    projected = points @ k1.T
    result = np.full_like(projected[:, :2], np.nan)
    ok = points[:, 2] > 1e-8
    result[ok] = projected[ok, :2] / projected[ok, 2, None]
    return result


def pair_data(d, g, scene, i, src):
    x, y = src.astype(int).T
    assert np.array_equal(src, np.column_stack([x, y]))
    stem = f"{scene}/frame_{i:04d}"
    gt = src + flo(g.read(f"training/flow/{stem}.flo"))[y, x]
    valid = np.isfinite(gt).all(1) & ((gt >= 0) & (gt <= [1023, 435])).all(1)
    for name in ("invalid", "occlusions"):
        valid &= decode(g.read(f"training/{name}/{stem}.png"), True)[y, x] == 0
    dep = depth(d, scene, i)
    z = dep[y, x].astype(float)
    valid &= (z > 0) & (z < 1e8) & (x > 0) & (x < 1023) & (y > 0) & (y < 435)
    # Avoid mixed depths at object edges when constructing the ground truth.
    local = [
        dep[np.clip(y + dy, 0, 435), np.clip(x + dx, 0, 1023)]
        for dx, dy in [(0, 0), (-1, 0), (1, 0), (0, 1), (0, -1)]
    ]
    valid &= np.ptp(local, axis=0) <= 0.10 * z
    return gt, valid, z, camera(d, scene, i), camera(d, scene, i + 1)


def check(d, g):
    # Diagnostic compares depth conventions on one sequence selected before fitting.
    scene = "alley_1"
    recs = []
    src = np.array([(x, y) for y in range(8, 436 - 8, 8) for x in range(8, 1024 - 8, 8)])
    for i in [3, 11, 19, 29, 39]:
        gt, ok, z, c0, c1 = pair_data(d, g, scene, i, src)
        for mode in ("z", "range"):
            p = project(src, z, c0, c1, mode)
            identity = project(src, z, c0, c0, mode)
            assert np.max(np.abs(identity[ok] - src[ok])) < 1e-6
            mask = ok & np.isfinite(p).all(1)
            e = np.linalg.norm(gt[mask] - p[mask], axis=1)
            recs.append(
                dict(
                    scene=scene,
                    pair=i,
                    depth_mode=mode,
                    n=len(e),
                    median=float(np.median(e)),
                    p25=float(np.quantile(e, 0.25)),
                    fraction_within_half_px=float(np.mean(e <= 0.5)),
                )
            )
    return recs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mode", choices=["range", "z"])
    a = parser.parse_args()
    with (
        zipfile.ZipFile(DATA / DEPTH) as d,
        zipfile.ZipFile(DATA / "MPI-Sintel-training_extras.zip") as g,
    ):
        if a.check:
            records = check(d, g)
            print(pd.DataFrame(records).to_string(index=False))
            (ROOT / "geometry_check.json").write_text(json.dumps(records, indent=2))
            return
        assert a.mode
        folder = ROOT / "labels"
        folder.mkdir(exist_ok=True)
        for fp in sorted((ROOT / "features").glob("*.npz")):
            scene = fp.stem
            with np.load(fp) as f:
                pairs = f["pair"]
                src = f["src"]
                dst = f["dst"]
            table = []
            for i in np.unique(pairs):
                idx = np.where(pairs == i)[0]
                pts = src[idx]
                ends = dst[idx]
                gt, ok, z, c0, c1 = pair_data(d, g, scene, int(i), pts)
                static = project(pts, z, c0, c1, a.mode)
                ok &= np.isfinite(static).all(1)
                rigid_err = np.linalg.norm(ends - static, axis=1)
                motion = np.linalg.norm(gt - static, axis=1)
                lk_epe = np.linalg.norm(ends - gt, axis=1)
                # Record raw residuals for threshold sensitivities. The model input array is separate.
                frame = pd.DataFrame(
                    dict(
                        row=idx,
                        pair=i,
                        sx=pts[:, 0],
                        sy=pts[:, 1],
                        end_x=ends[:, 0],
                        end_y=ends[:, 1],
                        rigid_x=static[:, 0],
                        rigid_y=static[:, 1],
                        ref_x=gt[:, 0],
                        ref_y=gt[:, 1],
                        lk_epe=lk_epe,
                        motion_px=motion,
                        lk_rigid_error=rigid_err,
                        speed=np.linalg.norm(gt - pts, axis=1),
                    )
                )
                table.append(frame.loc[ok])
            t = pd.concat(table, ignore_index=True)
            assert np.isfinite(t.to_numpy()).all()
            t.to_parquet(folder / (scene + ".parquet"), index=False)
            print(scene, len(t), flush=True)


if __name__ == "__main__":
    main()
