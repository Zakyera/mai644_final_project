"""Per-sequence scoring of the frozen temporal frontends."""

import json

import cv2
import numpy as np
import pandas as pd
from readers import sintel_jobs
from temporal import HERE, make_model, predict

LK_SETTINGS = dict(
    winSize=(24, 24),
    maxLevel=4,
    criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.1),
)


def at_points(field, pts):
    # Bilinear lookup is exact at the integer corners used on KITTI and Sintel.
    x, y = pts.T
    i, j = x.astype(int), y.astype(int)
    ni, nj = np.minimum(i + 1, field.shape[2] - 1), np.minimum(j + 1, field.shape[1] - 1)
    dx, dy = x - i, y - j
    return (
        (1 - dy) * ((1 - dx) * field[:, j, i] + dx * field[:, j, ni])
        + dy * ((1 - dx) * field[:, nj, i] + dx * field[:, nj, ni])
    ).T


def track(p, model):
    a, b, pts = p.a, p.b, p.points
    n = len(pts)
    assert a.shape == b.shape and p.truth.shape == (n, 2)
    if n == 0:
        return None
    h, w = a.shape
    target, status, l1 = cv2.calcOpticalFlowPyrLK(
        a, b, pts[:, None], pts[:, None].copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK_SETTINGS
    )
    target = target.reshape(-1, 2)
    ok = status.ravel().astype(bool) & np.isfinite(target).all(axis=1)
    target[~ok] = np.nan
    l1 = l1.ravel()
    l1[~ok] = np.nan
    rt = np.full(n, np.nan)
    failed = np.zeros(n, bool)
    if ok.any():
        rev, back, _ = cv2.calcOpticalFlowPyrLK(b, a, target[ok, None], None, **LK_SETTINGS)
        e = np.linalg.norm(rev.reshape(-1, 2) - pts[ok], axis=1).astype(float)
        failed[ok] = ~back.ravel().astype(bool) | ~np.isfinite(e)
        rt[ok] = e
        rt[failed] = np.finfo(float).max
    dense, cov = predict(model, a, b)
    flow = at_points(dense[:, :h, :w], pts)
    var = at_points(cov[:, :h, :w], pts)
    assert np.isfinite(flow).all() and np.isfinite(var).all() and (var > 0).all()
    gt = p.truth
    dest = gt + pts
    inframe = ((dest >= 0) & (dest <= [w - 1, h - 1])).all(axis=1)
    lk_flow = target - pts
    return pd.DataFrame(
        dict(
            dataset=p.dataset,
            condition=p.condition,
            scene=p.scene,
            pair=p.pair,
            query=np.arange(n),
            width=w,
            height=h,
            native_px_per_eval_px=p.scale,
            x=pts[:, 0],
            y=pts[:, 1],
            gt_du=gt[:, 0],
            gt_dv=gt[:, 1],
            gt_valid=p.valid,
            reference_mask=p.mask,
            gt_in_frame=inframe,
            material=p.material,
            lk_ok=ok,
            lk_du=lk_flow[:, 0],
            lk_dv=lk_flow[:, 1],
            lk_l1=l1,
            lk_round_trip_px=rt,
            backward_failed=failed,
            mac_du=flow[:, 0],
            mac_dv=flow[:, 1],
            mac_var_u=var[:, 0],
            mac_var_v=var[:, 1],
            mac_sigma=np.sqrt(var.sum(axis=1)),
            tracker_gap_px=np.linalg.norm(lk_flow - flow, axis=1),
        )
    )


def main():
    checks = json.loads((HERE / "temporal_check.json").read_text())
    assert len(checks) == 3 and all(
        c["max_flow_px"] == 0 and c["max_sigma_px"] == 0 for c in checks
    )
    destination = HERE / "tracks" / "Sintel"
    destination.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    model = make_model()
    for scene, reader in sintel_jobs():
        path = destination / (scene + ".parquet")
        rows = pd.concat([track(p, model) for p in reader()], ignore_index=True)
        tmp = path.with_suffix(".parquet.part")
        rows.to_parquet(tmp, index=False)
        tmp.replace(path)
        print(scene, len(rows), flush=True)


if __name__ == "__main__":
    main()
