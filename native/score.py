"""Score all arms on common Leica timestamps under one rigid transform."""

import argparse
import json
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Rotation, Slerp


def stamp(msg):
    s = msg.header.stamp
    return s.sec * 10**9 + s.nanosec


def inverse(t):
    o = np.zeros_like(t)
    o[..., :3, :3] = np.swapaxes(t[..., :3, :3], -1, -2)
    o[..., :3, 3] = -np.einsum("...ij,...j->...i", o[..., :3, :3], t[..., :3, 3])
    o[..., 3, 3] = 1
    return o


def matrix(v):
    v = np.asarray(v, float)
    assert np.isfinite(v).all() and np.max(abs(np.linalg.norm(v[..., 3:], axis=-1) - 1)) < 1e-5
    t = np.zeros(v.shape[:-1] + (4, 4))
    t[..., 3, 3] = 1
    t[..., :3, 3] = v[..., :3]
    t[..., :3, :3] = (
        Rotation.from_quat(v[..., 3:].reshape(-1, 4)).as_matrix().reshape(v.shape[:-1] + (3, 3))
    )
    return t


def read_odom(p):
    ts = []
    poses = []
    cov = []
    with AnyReader([p]) as r:
        for c, _, b in r.messages(
            connections=[c for c in r.connections if c.topic == "/kimera_vio_ros/odometry"]
        ):
            m = r.deserialize(b, c.msgtype)
            t = m.pose.pose.position
            q = m.pose.pose.orientation
            assert m.child_frame_id.lstrip("/") == "alphasense_imu"
            ts.append(stamp(m))
            poses.append([t.x, t.y, t.z, q.x, q.y, q.z, q.w])
            cov.append(m.pose.covariance.reshape(6, 6))
    ts = np.array(ts, dtype=np.int64)
    assert len(ts) > 1 and np.all(np.diff(ts) > 0)
    return ts, matrix(poses), np.array(cov)


def at(stamps, target):
    ix = np.searchsorted(stamps, target)
    assert np.all(ix < len(stamps)) and np.array_equal(stamps[ix], target)
    return ix


def fit(source, target):
    x = source - source.mean(0)
    y = target - target.mean(0)
    u, s, vt = np.linalg.svd(x.T @ y)
    assert s[1] > 0.005 * s[0] and len(x) > 40
    r = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    result = np.eye(4)
    result[:3, :3] = r
    result[:3, 3] = target.mean(0) - r @ source.mean(0)
    assert np.isclose(np.linalg.det(r), 1)
    return result


def apply(t, p):
    return p @ t[:3, :3].T + t[:3, 3]


def sample(t, poses, query, lever):
    in_span = (query >= t[0]) & (query <= t[-1])
    i = np.searchsorted(t, query).clip(1, len(t) - 1)
    dt = t[i] - t[i - 1]
    clipped = np.clip(query, t[0], t[-1])
    w = ((clipped - t[i - 1]) / dt)[:, None]
    xyz = poses[i - 1, :3, 3] * (1 - w) + poses[i, :3, 3] * w
    offset = (t - t[0]) / 1e9
    rot = Slerp(offset, Rotation.from_matrix(poses[:, :3, :3]))((clipped - t[0]) / 1e9)
    exact = (query == t[i]) | (query == t[i - 1])
    return xyz + rot.apply(lever), in_span & ((dt <= 500_000_000) | exact), in_span


def align_normal(raw, support, seconds, truth):
    # Use the first whole-minute prefix with enough fixes and non-collinear motion.
    for end in range(60, max(60, int(seconds.max()) + 60) + 1, 60):
        use = support & (seconds >= 0) & (seconds <= end)
        if use.sum() <= 40:
            continue
        try:
            return fit(raw[use], truth[use]), end
        except AssertionError:
            continue
    raise ValueError("Insufficient normal trajectory support for rigid alignment")


def score(arms, query, truth, lever, first_ns, alignment=None):
    seconds = (query - first_ns) / 1e9
    sampled = {k: sample(t, p, query, lever) for k, (t, p) in arms.items()}
    if alignment is None:
        raw, support, _ = sampled["normal"]
        transform, end = align_normal(raw, support, seconds, truth)
    else:
        transform = np.asarray(alignment["fixed_transform"])
        end = alignment["calibration_end_s"]
        assert transform.shape == (4, 4)
        np.testing.assert_allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-7)
        assert np.isclose(np.linalg.det(transform[:3, :3]), 1)
    common = np.logical_and.reduce([m for _, m, _ in sampled.values()])
    if not common.any():
        raise ValueError("No common Leica fixes")
    later = common & (seconds > end)
    out = dict(
        fixes=int(common.sum()),
        post_fixes=int(later.sum()),
        calibration_end_s=end,
        fixed_transform=transform.tolist(),
        paths={},
    )
    for key, (raw, _, _) in sampled.items():
        err = np.linalg.norm(apply(transform, raw) - truth, axis=1)

        def rms(mask):
            return float(np.sqrt(np.mean(err[mask] ** 2))) if mask.any() else None

        out["paths"][key] = dict(rmse_m=rms(common), after_alignment_m=rms(later))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mission", type=Path, help="Directory containing leica.npz and images.npz")
    parser.add_argument("normal", type=Path, help="Normal Kimera odometry.bag")
    parser.add_argument("frozen", type=Path, help="Frozen-encoder odometry.bag")
    parser.add_argument("--tuned", type=Path)
    parser.add_argument(
        "--alignment", type=Path, help="Previously saved normal-only alignment JSON"
    )
    args = parser.parse_args()
    bags = {"normal": args.normal, "frozen": args.frozen}
    if args.tuned:
        bags["tuned"] = args.tuned
    arms = {k: read_odom(f)[:2] for k, f in bags.items()}
    with np.load(args.mission / "leica.npz") as z:
        origin = int(np.load(args.mission / "images.npz")["stamps"][0])
        alignment = json.loads(args.alignment.read_text()) if args.alignment else None
        report = score(arms, z["stamps"], z["xyz"], z["lever"], origin, alignment)
        print(json.dumps(report, indent=2, allow_nan=False))
