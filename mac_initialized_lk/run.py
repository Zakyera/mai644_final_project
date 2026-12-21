"""Refine the original MAC-VO endpoints with the benchmark's image-only LK tracker."""

import json
import os
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parent
DATA_ROOT = Path(os.environ["DATA_ROOT"]).resolve()
sys.path.insert(0, str(PROJECT / "external"))
from readers import decode

LK = dict(
    winSize=(24, 24),
    maxLevel=4,
    criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.1),
    flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
)
COLUMNS = [
    "scene",
    "query",
    "width",
    "height",
    "x",
    "y",
    "gt_du",
    "gt_dv",
    "gt_valid",
    "gt_in_frame",
    "lk_ok",
    "lk_du",
    "lk_dv",
    "mac_du",
    "mac_dv",
]


def optical_flow(a, b, source, initial):
    target, status, _ = cv2.calcOpticalFlowPyrLK(
        a, b, source[:, None], initial[:, None].copy(), **LK
    )
    target = target.reshape(-1, 2)
    ok = status.ravel().astype(bool) & np.isfinite(target).all(axis=1)
    target[~ok] = np.nan
    return ok, target - source


def compare(rows, a, b, dataset, condition, scene, pair):
    assert a.shape == b.shape == (rows.height.iloc[0], rows.width.iloc[0])
    rows = rows.sort_values("query")
    np.testing.assert_array_equal(rows["query"], np.arange(len(rows)))
    src = np.ascontiguousarray(rows[["x", "y"]].to_numpy(dtype="float32"))
    mac = rows[["mac_du", "mac_dv"]].to_numpy(dtype="float64")
    assert np.isfinite(mac).all()
    # Repeat the original run on all source queries before consulting its labels.
    lk_ok, zero = optical_flow(a, b, src, src)
    np.testing.assert_array_equal(lk_ok, rows.lk_ok)
    np.testing.assert_allclose(
        zero, rows[["lk_du", "lk_dv"]].to_numpy(), rtol=0, atol=1e-5, equal_nan=True
    )
    seed = np.ascontiguousarray((src + mac).astype("float32"))
    hybrid_ok, hybrid = optical_flow(a, b, src, seed)
    eligible = (rows.gt_valid & rows.reference_mask & rows.gt_in_frame).to_numpy()
    truth = rows[["gt_du", "gt_dv"]].to_numpy(dtype="float64")
    index = np.flatnonzero(eligible)
    out = pd.DataFrame(
        dict(
            dataset=dataset,
            condition=condition,
            scene=scene,
            pair=pair,
            query=rows["query"].to_numpy()[index],
            x=src[index, 0],
            y=src[index, 1],
            gt_du=truth[index, 0],
            gt_dv=truth[index, 1],
            lk_ok=lk_ok[index],
            lk_du=zero[index, 0],
            lk_dv=zero[index, 1],
            mac_du=mac[index, 0],
            mac_dv=mac[index, 1],
            hybrid_ok=hybrid_ok[index],
            hybrid_du=hybrid[index, 0],
            hybrid_dv=hybrid[index, 1],
        )
    )
    for method, flow in [("lk", zero), ("mac", mac), ("hybrid", hybrid)]:
        out[method + "_epe"] = np.linalg.norm(flow[index] - truth[index], axis=1)
    return out


def run_kitti():
    data = pd.read_parquet(
        PROJECT / "kitti_2015/tracks.parquet", columns=COLUMNS + ["gt_noc"]
    ).rename(columns={"gt_noc": "reference_mask"})
    root = DATA_ROOT / "KITTI/flow_2015/training/image_2"
    outputs = []
    for scene, rows in data.groupby("scene", sort=True):
        name = f"{scene:06d}"
        a, b = [decode((root / f"{name}_{t}.png").read_bytes()) for t in (10, 11)]
        outputs.append(compare(rows, a, b, "KITTI", "2015", name, 10))
    return outputs, len(data)


def run_sintel():
    paths = sorted((PROJECT / "external/tracks/Sintel").glob("*.parquet"))
    assert len(paths) == 23
    total = 0
    outputs = []
    with zipfile.ZipFile(
        DATA_ROOT / "CV_Tracking/Sintel/MPI-Sintel-training_images.zip"
    ) as archive:
        for path in paths:
            data = pd.read_parquet(path, columns=COLUMNS + ["condition", "pair", "reference_mask"])
            total += len(data)
            assert set(data.condition) == {"clean", "final"} and set(data.scene) == {path.stem}
            for condition, render in data.groupby("condition", sort=True):
                last = None
                b = None

                def image(n):
                    return decode(
                        archive.read(f"training/{condition}/{path.stem}/frame_{n:04d}.png")
                    )

                for frame, rows in render.groupby("pair", sort=True):
                    i = int(frame.split("_")[1])
                    a = b if last == i else image(i)
                    b = image(i + 1)
                    last = i + 1
                    outputs.append(compare(rows, a, b, "Sintel", condition, path.stem, i))
            print(path.stem, flush=True)
    return outputs, total


def main():
    cv2.setNumThreads(1)
    kitti, nk = run_kitti()
    assert len(kitti) == 200 and sum(map(len, kitti)) == 9643
    print("KITTI verified", flush=True)
    sintel, ns = run_sintel()
    assert len(sintel) == 2 * 1041
    d = pd.concat(kitti + sintel, ignore_index=True)
    keys = ["scene", "pair", "query", "x", "y", "gt_du", "gt_dv"]
    clean = d[d.condition == "clean"][keys].reset_index(drop=True)
    final = d[d.condition == "final"][keys].reset_index(drop=True)
    assert len(clean) == 258149
    pd.testing.assert_frame_equal(clean, final)
    assert not d.duplicated(["dataset", "condition", *keys[:3]]).any()
    assert np.isfinite(d.mac_epe).all()
    for arm in ["lk", "hybrid"]:
        np.testing.assert_array_equal(d[arm + "_epe"].notna(), d[arm + "_ok"])
    d.to_parquet(OUT / "tracks.parquet", index=False)
    (OUT / "verification.json").write_text(
        json.dumps(
            dict(
                opencv=cv2.__version__,
                reproduced_zero_start_lk_for_all_queries=True,
                maximum_allowed_component_difference_px=1e-5,
                all_kitti_queries=nk,
                all_sintel_queries_both_renders=ns,
                eligible_kitti=len(d[d.dataset == "KITTI"]),
                eligible_each_sintel_render=len(clean),
                identical_sintel_render_queries_and_truth=True,
                sintel_pairs_per_render=len(sintel) // 2,
                hybrid_uses_raw_mac_endpoint_without_clipping_or_fallback=True,
                lk_settings=LK,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
