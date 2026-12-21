"""Audit decision causality and score recorded native topics on the same Leica samples."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rosbags.highlevel import AnyReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score import apply, at, fit, inverse, matrix, read_odom, sample, stamp


def readj(p):
    return json.loads(p.read_text())


RECORD = np.dtype(
    [
        ("t", "<i8"),
        ("ready", "<i8"),
        ("idx", "<i8"),
        ("lost", "<i8"),
        ("bad", "<i8"),
        ("matrix", "<f8", (3, 4)),
    ]
)
assert RECORD.itemsize == 136


def stats(x):
    a = np.asarray(x)
    return (
        dict(median=float(np.median(a)), p95=float(np.quantile(a, 0.95)), maximum=float(np.max(a)))
        if len(a)
        else None
    )


def ros_topics(folder):
    t, k, cov = read_odom(folder / "odometry.bag")
    other = {}
    with AnyReader([folder / "odometry.bag"]) as reader:
        keys = ["immediate", "bounded"]
        if (folder / "current.txt").is_file():
            keys.append("current")
        for key in keys:
            ts = []
            poses = []
            cs = [c for c in reader.connections if c.topic == "/cv_switch/" + key]
            assert cs and all(c.msgtype == "geometry_msgs/msg/PoseStamped" for c in cs)
            for c, _, raw in reader.messages(connections=cs):
                msg = reader.deserialize(raw, c.msgtype)
                p = msg.pose.position
                q = msg.pose.orientation
                ts.append(stamp(msg))
                poses.append([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
            assert np.array_equal(ts, t), (len(t), len(ts))
            other[key] = matrix(poses)
            np.testing.assert_allclose(other[key][:, :3, :3], k[:, :3, :3], atol=1e-10)
    return t, k, other


def assess(root, ch, mission, alignment=None):
    partial = False
    cfg = readj(root / "run.json")
    name = cfg["mission"]
    d = mission
    ref = np.load(d / "leica.npz")
    meta = {"prism_lever_m": ref["lever"].tolist()}
    if alignment:
        params = readj(alignment)
        meta.update(
            fixed_transform=params["fixed_transform"],
            calibration_end_s=params["calibration_end_s"],
            alignment_source="normal-only archive",
        )
    folder = root / ch
    a = np.fromfile(root / "mac.bin", dtype=RECORD)
    inf = np.loadtxt(root / "inference.txt", dtype=np.int64, ndmin=2)[: len(a)]
    if not partial:
        assert len(inf) == len(a)
    a = a[: len(inf)]
    assert np.array_equal(a["t"], inf[:, 1]) and np.array_equal(a["ready"], inf[:, 3])
    assert (
        np.all(np.diff(a["idx"]) > 0)
        and np.all(np.diff(a["ready"]) > 0)
        and np.all(a["ready"] >= inf[:, 2])
    )
    pre = cfg.get("pre_imu", 2)
    images = np.load(d / "images.npz")["stamps"][: cfg["limit"] + pre]
    assert np.array_equal(images[a["idx"]], a["t"])
    if cfg["mode"] == "full" and not partial:
        assert len(images) == len(a)
    if not partial:
        assert a["idx"][-1] == len(images) - 1
    assert np.array_equal(np.cumsum(a["bad"] + np.r_[0, np.diff(a["idx"]) != 1]), a["lost"])
    release = np.fromfile(folder / "released.bin", dtype=np.int64).reshape(-1, 2)
    assert np.array_equal(images[pre:], release[:, 0])
    assert np.all(np.diff(release[:, 1]) > 0)
    for channel in cfg["channels"]:
        source = np.fromfile(root / channel / "released.bin", dtype=np.int64).reshape(-1, 2)
        assert np.all(inf[pre:, 2] >= source[a["idx"][pre:] - pre, 1])
    t, k, others = ros_topics(folder)
    assert np.isin(t, release[:, 0]).all()
    assert (images[-1] - t[-1]) / 1e9 < 6.0 or cfg["short"]
    lever = np.array(meta["prism_lever_m"])
    np.testing.assert_allclose(lever, np.loadtxt(folder / "lever.txt"), atol=1e-8)
    # Reconstruct the switch from the raw MAC and Kimera data independently
    # of the C++ decision log and compare to every published pose.
    ix = np.searchsorted(a["t"], t).clip(0, len(a) - 1)
    available = t == a["t"][ix]
    continuous = (np.diff(a["lost"][ix]) == 0) & (a["bad"][ix[:-1]] == 0) & (a["bad"][ix[1:]] == 0)
    eligible = available[:-1] & available[1:] & continuous
    m = np.tile(np.eye(4), (len(t), 1, 1))
    m[:, :3] = a["matrix"][ix]

    def lengths(p):
        return np.linalg.norm(np.diff(p[:, :3, 3] + p[:, :3, :3] @ lever, axis=0), axis=1)

    kd, md = lengths(k), lengths(m)
    gap = np.abs(kd - md)
    mk = (inverse(m[:-1]) @ m[1:])[:, :3, 3]
    change = np.einsum("ijk,ik->ij", k[:-1, :3, :3], mk) - np.diff(k[:, :3, 3], axis=0)

    def integrate(mask):
        z = k.copy()
        z[1:, :3, 3] += np.cumsum(np.where(mask[:, None], change, 0.0), axis=0)
        return z

    wall = (release[-1, 1] - release[0, 1]) / 1e9
    span = (release[-1, 0] - release[0, 0]) / 1e9
    result = dict(
        name=name,
        channel=ch,
        mode=cfg["mode"],
        trial=root.name,
        stereo_pairs=len(release),
        mac_frames=len(a),
        bad_mac_frames=int(a["bad"].sum()),
        skipped_images=len(images) - len(a),
        full_image_span_s=float(span),
        play_wall_s=float(wall),
        effective_speed=float(span / wall),
        input_hz=float((len(release) - 1) / wall),
        gpu_hz=float((len(a) - pre) * 1e9 / (inf[-1, 3] - inf[pre, 2])),
        native_poses=len(t),
        end_gap_s=float((images[-1] - t[-1]) / 1e9),
        eligible_steps=int(eligible.sum()),
        eligible_switches=int((eligible & (gap > 0.02)).sum()),
        decision={},
        paths={},
    )
    published = release[np.searchsorted(release[:, 0], t), 1]
    result["mac_delay_ms"] = stats((a["ready"][pre:] - release[a["idx"][pre:] - pre, 1]) / 1e6)
    result["processing_ms"] = stats((inf[pre:, 3] - inf[pre:, 2]) / 1e6)
    log = pd.read_csv(
        folder / "decisions.txt",
        sep=" ",
        header=None,
        names="branch start stamp arrival left right emit status dk dm gap x y z".split(),
    )
    paths = {"normal": k, **others}
    if not partial:
        paths["unrestricted"] = integrate(eligible & (gap > 0.02))
    for arm, key in enumerate(("immediate", "bounded")):
        rows = log[log.branch == arm]
        assert (
            np.array_equal(rows.stamp, t)
            and np.array_equal(rows.start, np.r_[0, t[:-1]])
            and len(rows) == len(t)
        )
        assert int(rows.status.iloc[0]) == 0
        arrival = rows.arrival.to_numpy()
        if arm == 0:
            raw_arrival = arrival
        else:
            assert np.array_equal(arrival, raw_arrival)
        assert np.all(arrival >= published)
        actual = rows.status.to_numpy()[1:]
        valid = actual >= 3
        switch = actual == 4
        deadline = arrival[1:] + arm * 1_000_000_000
        on_time = eligible & (a["ready"][ix[1:]] <= deadline)
        assert not np.any(valid & ~on_time)
        assert np.array_equal(switch, valid & (gap > 0.02))
        np.testing.assert_array_equal(rows.right.to_numpy()[1:][valid], a["ready"][ix[1:]][valid])
        np.testing.assert_array_equal(rows.left.to_numpy()[1:][valid], a["ready"][ix[:-1]][valid])
        np.testing.assert_allclose(rows.gap.to_numpy()[1:][valid], gap[valid], atol=1e-8)
        np.testing.assert_allclose(integrate(switch), others[key], atol=1e-8, rtol=0)
        np.testing.assert_allclose(
            others[key][:, :3, 3], rows[["x", "y", "z"]].to_numpy(), atol=1e-9, rtol=0
        )
        assert np.all(rows.emit.to_numpy()[1:][valid] >= a["ready"][ix[1:]][valid])
        result["decision"][key] = dict(
            steps=len(actual),
            matched=int(valid.sum()),
            switched=int(switch.sum()),
            invalid=int((actual == 2).sum()),
            missing_or_late=int((actual == 1).sum()),
            on_time_not_consumed=int((on_time & ~valid).sum()),
            max_rebuild_error_m=float(np.max(np.abs(integrate(switch) - others[key]))),
            added_wait_ms=stats((rows.emit.to_numpy() - arrival) / 1e6),
            source_to_output_ms=stats((rows.emit.to_numpy() - published) / 1e6),
        )
    if cfg["mode"] == "fresh":
        commits = pd.read_csv(
            folder / "current.txt",
            sep=" ",
            header=None,
            names="stamp origin received emitted x y z".split(),
        )
        assert np.array_equal(commits.stamp, t) and np.array_equal(commits.received, raw_arrival)
        oi = at(t, commits.origin.to_numpy())
        assert np.all(oi <= np.arange(len(t))) and np.all(np.diff(oi) >= 0)
        bounded = log[log.branch == 1].reset_index(drop=True)
        assert np.all(bounded.emit.to_numpy()[oi] <= commits.emitted.to_numpy())
        rebuilt = k[:, :3, 3] + (others["bounded"][oi, :3, 3] - k[oi, :3, 3])
        np.testing.assert_allclose(rebuilt, others["current"][:, :3, 3], atol=1e-8, rtol=0)
        np.testing.assert_allclose(rebuilt, commits[["x", "y", "z"]].to_numpy(), atol=1e-8, rtol=0)
        applied = bounded.status.to_numpy()[: oi[-1] + 1] == 4
        used = np.flatnonzero(applied)
        arrival_idx = np.searchsorted(oi, used)
        result["decision"]["current"] = dict(
            steps=len(t) - 1,
            switched=int(applied.sum()),
            added_wait_ms=stats((commits.emitted.to_numpy() - raw_arrival) / 1e6),
            source_to_output_ms=stats((commits.emitted.to_numpy() - published) / 1e6),
            age_when_applied_ms=stats(
                (commits.emitted.to_numpy()[arrival_idx] - published[used]) / 1e6
            ),
            max_rebuild_error_m=float(np.max(np.abs(rebuilt - others["current"][:, :3, 3]))),
        )
    result["native_delay_ms"] = stats((raw_arrival - published) / 1e6)
    if not cfg["short"]:
        q, truth = ref["stamps"], ref["xyz"]
        seconds = (q - images[0]) / 1e9
        if "fixed_transform" not in meta:
            # Use exactly the same normal-only whole-minute prefix rule as the earlier study.
            raw, mask, _ = sample(t, k, q, lever)
            for end in range(60, int((images[-1] - images[0]) / 1e9) + 61, 60):
                cal = mask & (seconds >= 0) & (seconds <= end)
                if cal.sum() <= 40:
                    continue
                try:
                    T = fit(raw[cal], truth[cal])
                except AssertionError:
                    continue
                meta.update(
                    fixed_transform=T.tolist(),
                    calibration_end_s=end,
                    alignment_source="Paired native Kimera only",
                )
                break
            else:
                raise ValueError("Insufficient Leica geometry for rigid alignment")
        transform = np.array(meta["fixed_transform"])
        result["alignment"] = {
            k: meta.get(k, 60)
            for k in ("fixed_transform", "prism_lever_m", "calibration_end_s", "alignment_source")
        }
        tab = pd.DataFrame(dict(time_s=seconds, time_ns=q))
        after = seconds > meta.get("calibration_end_s", 60)
        for key, path in paths.items():
            raw, mask, _ = sample(t, path, q, lever)
            if "supported" in tab:
                assert np.array_equal(tab.supported, mask)
            else:
                tab["supported"] = mask
            pos = apply(transform, raw)
            err = np.linalg.norm(pos - truth, axis=1)
            assert np.isfinite(err[mask]).all()
            tab[key + "_error_m"] = np.where(mask, err, np.nan)
            rmse = lambda x: float(np.sqrt(np.mean(np.square(x)))) if len(x) else None
            result["paths"][key] = dict(
                rmse_m=rmse(err[mask]),
                after_alignment_m=rmse(err[mask & after]),
                median_m=float(np.median(err[mask])),
            )
            if key == "normal":
                try:
                    new_fit = fit(
                        raw[mask & ~after & (seconds >= 0)], truth[mask & ~after & (seconds >= 0)]
                    )
                except AssertionError:
                    new_fit = None
            if new_fit is not None:
                result["paths"][key]["same_run_fit_after_alignment_m"] = rmse(
                    np.linalg.norm(apply(new_fit, raw) - truth, axis=1)[mask & after]
                )
        result["fixes"] = int(mask.sum())
        result["total_fixes"] = len(q)
        result["first_fix_s"] = float(seconds[mask].min())
        result["last_fix_s"] = float(seconds[mask].max())
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stream", type=Path, help="Replay directory with run.json and real/odometry.bag"
    )
    parser.add_argument("mission", type=Path, help="Directory with images.npz and leica.npz")
    parser.add_argument("--alignment", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            assess(args.stream, "real", args.mission, args.alignment), indent=2, allow_nan=False
        )
    )
