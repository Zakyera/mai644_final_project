"""Preserve original stereo and IMU messages and apply each bag's calibration."""

import json
import os
import shutil
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from rosbags.highlevel import AnyReader
from rosbags.rosbag1 import Writer
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ["GRANDTOUR_ROOT"]).resolve()
DATA_ROOT = Path(os.environ["DATA_ROOT"]).resolve() / "GrandTour"
CAMS = [f"/boxi/alphasense/front_{side}" for side in ("left", "right")]
IMAGE = [s + "/image_raw/compressed" for s in CAMS]
INFO = [s + "/camera_info" for s in CAMS]
IMU = "/boxi/alphasense/imu"


def stamp(msg):
    s = msg.header.stamp
    return s.sec * 10**9 + s.nanosec


def tf_matrix(tr):
    r, t = tr.rotation, tr.translation
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([r.x, r.y, r.z, r.w]).as_matrix()
    m[:3, 3] = [t.x, t.y, t.z]
    return m


def get_calibration(d, infos, out):
    wanted = [
        ("box_base", "alphasense_base"),
        ("box_base", "alphasense_imu"),
        ("alphasense_base", "alphasense_front_left"),
        ("alphasense_base", "alphasense_front_right"),
    ]
    transforms = {}
    with AnyReader([next(d.glob("*_tf_minimal.bag"))]) as r:
        for c, _, b in r.messages():
            for tr in r.deserialize(b, c.msgtype).transforms:
                key = (tr.header.frame_id.lstrip("/"), tr.child_frame_id.lstrip("/"))
                if key in wanted:
                    transforms[key] = tf_matrix(tr.transform)
            if len(transforms) == len(wanted):
                break
    body_base = np.linalg.inv(transforms[wanted[1]]) @ transforms[wanted[0]]
    tl, tr = [body_base @ transforms[key] for key in wanted[2:]]
    write_calibration(d, infos, out, tl, tr)


def write_calibration(d, infos, out, tl, tr):
    right_left = np.linalg.inv(tr) @ tl
    matrices = [np.array(infos[t]["intrinsic"]).reshape(3, 3) for t in INFO]
    distortion = [np.array(infos[t]["distortion"]) for t in INFO]
    assert all(
        infos[t]["model"] == "equidistant" and infos[t]["size"] == [1440, 1080] for t in INFO
    )
    r1, r2, p1, p2, _ = cv2.fisheye.stereoRectify(
        matrices[0],
        distortion[0],
        matrices[1],
        distortion[1],
        (1440, 1080),
        right_left[:3, :3],
        right_left[:3, 3],
        cv2.CALIB_ZERO_DISPARITY,
        newImageSize=(640, 480),
        balance=0,
        fov_scale=1.0,
    )
    assert -p2[0, 3] / p2[0, 0] > 0
    optical_from_ned = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    raw_from_mac = np.eye(4)
    raw_from_mac[:3, :3] = r1.T @ optical_from_ned
    np.savez(
        out / "rectification.npz",
        K_left=matrices[0],
        K_right=matrices[1],
        D_left=distortion[0],
        D_right=distortion[1],
        R1=r1,
        R2=r2,
        P1=p1,
        P2=p2,
        imu_from_mac=tl @ raw_from_mac,
    )
    profile = out / "profile"
    shutil.copytree(Path(__file__).resolve().parent / "profile", profile, dirs_exist_ok=True)
    for i, side in enumerate(["Left", "Right"]):
        f = profile / (side + "CameraParams.yaml")
        obj = yaml.safe_load("\n".join(f.read_text().splitlines()[1:]))
        k = matrices[i]
        obj["intrinsics"] = [float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])]
        obj["distortion_coefficients"] = distortion[i].tolist()
        obj["T_BS"]["data"] = [tl, tr][i].ravel().tolist()
        # OpenCV FileStorage reads flow-style numeric arrays.
        f.write_text(
            "%YAML:1.0\n"
            + yaml.safe_dump(obj, default_flow_style=None, sort_keys=False, width=1000)
        )


def main(name):
    if Path(name).name != name or not (DATA_ROOT / name).is_dir():
        raise ValueError(f"Unknown GrandTour mission: {name}")
    d = DATA_ROOT / name
    out = ROOT / name
    out.mkdir(exist_ok=True, parents=True)
    if (out / "input.json").exists():
        return
    # The bag retains the original serialized messages, record times and header stamps.
    # The cache indexes their original JPEG bytes for timestamp-exact MAC-VO decoding.
    cam = next(d.glob("*_alphasense.bag"))
    imu = next(d.glob("*_alphasense_imu.bag"), out / "derived_alphasense_imu.bag")
    if not imu.exists() and (d / "alphasense_imu.tar").is_file():
        from imu_archive import write_imu

        write_imu(d / "alphasense_imu.tar", imu)
    data = [{}, {}]
    infos = {}
    imu_rows = []
    conns = {}
    with AnyReader([imu]) as r:
        for c, t, b in r.messages(connections=[c for c in r.connections if c.topic == IMU]):
            conns[c.topic] = c
            imu_rows.append((t, IMU, stamp(r.deserialize(b, c.msgtype)), bytes(b)))
    print(name, "scanning camera", flush=True)
    with AnyReader([cam]) as r, (out / "image_messages.bin").open("wb") as f:
        for c, t, b in r.messages(
            connections=[c for c in r.connections if c.topic in IMAGE + INFO]
        ):
            m = r.deserialize(b, c.msgtype)
            if c.topic in INFO:
                conf = dict(
                    intrinsic=m.K.tolist(),
                    distortion=m.D.tolist(),
                    model=m.distortion_model,
                    size=[m.width, m.height],
                )
                assert infos.setdefault(c.topic, conf) == conf
                continue
            conns[c.topic] = c
            i = IMAGE.index(c.topic)
            ns = stamp(m)
            pos = f.tell()
            assert ns not in data[i] and bytes(b[-32:]) == bytes(m.data[-32:])
            f.write(b)
            data[i][ns] = (pos, len(b), len(m.data), t)
    common = sorted(set(data[0]) & set(data[1]))
    assert common and imu_rows
    stamps = np.array(common, dtype="int64")
    np.savez(
        out / "images.npz",
        stamps=stamps,
        **{
            side: np.array([data[i][s] for s in common], dtype="int64")
            for i, side in enumerate(("left", "right"))
        },
    )
    get_calibration(d, infos, out)
    it = np.array([v[2] for v in imu_rows])
    assert np.all(np.diff(it) > 0)
    use = stamps[(stamps > it[0]) & (stamps < it[-1])]
    assert len(use) > 0
    events = [(t, top, s, b) for t, top, s, b in imu_rows]
    for i, top in enumerate(IMAGE):
        events.extend((data[i][s][3], top, s, None) for s in use)
    events.sort(key=lambda x: x[0])
    path = out / "front_imu.bag"
    tmp = out / "front_imu.partial.bag"
    if tmp.exists():
        tmp.unlink()
    with Writer(tmp) as w, (out / "image_messages.bin").open("rb") as f:
        wc = {
            k: w.add_connection(k, c.msgtype, msgdef=c.msgdef.data, md5sum=c.digest)
            for k, c in conns.items()
        }
        for t, top, s, b in events:
            if b is None:
                pos, n, _, _ = data[IMAGE.index(top)][s]
                f.seek(pos)
                b = f.read(n)
            w.write(wc[top], t, b)
    tmp.replace(path)
    meta = dict(
        mission=name,
        source_camera=str(cam),
        source_imu=str(imu),
        left=len(data[0]),
        right=len(data[1]),
        stereo=len(common),
        kimera_stereo=len(use),
        imu=len(it),
        first_ns=common[0],
        last_ns=common[-1],
        native_first_ns=int(use[0]),
        native_last_ns=int(use[-1]),
        duration_s=(common[-1] - common[0]) / 1e9,
        max_stereo_interval_s=np.diff(stamps).max() / 1e9,
    )
    (out / "input.json").write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)


def prism_samples(mission):
    with AnyReader([next(mission.glob("*_ap20_prism_position.bag"))]) as reader:
        connections = [c for c in reader.connections if c.topic == "/boxi/ap20/prism_position"]
        times, points = [], []
        for connection, _, raw in reader.messages(connections=connections):
            msg = reader.deserialize(raw, connection.msgtype)
            assert msg.header.frame_id == "leica_total_station"
            times.append(stamp(msg))
            points.append([msg.point.x, msg.point.y, msg.point.z])
    times, points = np.array(times, dtype=np.int64), np.asarray(points)
    assert len(times) > 1 and np.all(np.diff(times) > 0) and np.isfinite(points).all()
    return times, points


def prism_extrinsics(mission):
    names = {"alphasense_imu", "cpt7_imu", "prism"}
    transforms = {}
    with AnyReader([next(mission.glob("*_tf_model.bag"))]) as reader:
        connections = [c for c in reader.connections if c.topic == "/tf_static"]
        for connection, _, raw in reader.messages(connections=connections):
            for tr in reader.deserialize(raw, connection.msgtype).transforms:
                if tr.header.frame_id == "box_base" and tr.child_frame_id in names:
                    value = tf_matrix(tr.transform)
                    assert np.allclose(transforms.setdefault(tr.child_frame_id, value), value)
    assert transforms.keys() == names
    return transforms


def ns(raw):
    sec, nano = struct.unpack_from("<II", raw, 4)
    return sec * 10**9 + nano


def order(root, source):
    src = root.parent / "front_imu.bag" if source is None else source
    dst = root / "ordered.bag"
    with AnyReader([src]) as reader, Writer(dst) as writer:
        connections = {
            c.id: writer.add_connection(c.topic, c.msgtype, msgdef=c.msgdef.data, md5sum=c.digest)
            for c in reader.connections
        }
        topics = {c.id: c.topic for c in reader.connections}
        imu = [c for c in reader.connections if c.topic.endswith("/imu")]
        frames = [c for c in reader.connections if c not in imu]
        assert len(imu) == 1 and len(frames) == 2
        # The existing bag has strictly ordered stamps within each stream.
        estart = {}
        elast = {}
        counts = {}
        generators = []
        for c in reader.connections:

            def stream(c):
                last = 0
                for _, _, raw in reader.messages(connections=[c]):
                    ts = ns(raw)
                    assert ts > last
                    last = ts
                    delivery = ts - (350_000_000 if c in imu else 0)
                    yield delivery, c.id, ts, raw

            generators.append(stream(c))
        import heapq

        first = None
        for delivery, c, stamp, raw in heapq.merge(*generators):
            if first is None:
                first = delivery
            # Give early ROS subscriptions and processing threads ample wall time.
            elapsed = delivery - first
            record = delivery + min(elapsed, 1_000_000_000) * 3
            writer.write(connections[c], record, raw)
            counts[c] = counts.get(c, 0) + 1
            estart.setdefault(c, stamp)
            elast[c] = stamp
        assert all(counts[c.id] == c.msgcount for c in reader.connections)
    (root / "ordered_input.json").write_text(
        json.dumps({topics[c]: [counts[c], estart[c], elast[c]] for c in counts}, indent=2)
    )


def finish(name):
    mission = ROOT / name
    if not (mission / "ordered.bag").exists():
        order(mission, mission / "front_imu.bag")
    extr = prism_extrinsics(DATA_ROOT / name)
    lever = (np.linalg.inv(extr["alphasense_imu"]) @ extr["prism"])[:3, 3]
    assert np.isfinite(lever).all()
    np.savetxt(mission / "lever.txt", lever[None])
    ts, xyz = prism_samples(DATA_ROOT / name)
    np.savez(mission / "leica.npz", stamps=ts, xyz=xyz, lever=lever)
    configuration(mission, name)


def configuration(mission, name):
    meta = json.loads((mission / "input.json").read_text())
    stamps = np.load(mission / "images.npz")["stamps"]
    cfg = json.loads((Path(__file__).parent / "live/run.json").read_text())
    cfg.update(
        mission=name,
        limit=meta["kimera_stereo"],
        pre_imu=int(np.searchsorted(stamps, meta["native_first_ns"])),
    )
    (mission / "run.json").write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Pass a mission name such as ETH-1")
    for name in sys.argv[1:]:
        main(name)
        finish(name)
