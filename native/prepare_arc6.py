"""Prepare ARC-6 from its archive and validate the same-rig prism offset."""

import hashlib
import heapq
import json
import tarfile

import cv2
import numpy as np
import yaml
from imu_archive import array, write_imu
from prepare import (
    DATA_ROOT,
    IMAGE,
    IMU,
    INFO,
    ROOT,
    configuration,
    order,
    prism_extrinsics,
    write_calibration,
)
from rosbags.highlevel import AnyReader
from rosbags.rosbag1 import Reader, Writer
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation


def payloads(path):
    hashes = {}
    with AnyReader([path]) as bag:
        for c, _, raw in bag.messages():
            h = hashes.setdefault(c.topic, hashlib.sha256())
            h.update(len(raw).to_bytes(4, "little"))
            h.update(raw)
    return {k: v.hexdigest() for k, v in hashes.items()}


def matrix(row):
    assert row["base_frame_id"] == "box_base"
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat([row["rotation"][k] for k in "xyzw"]).as_matrix()
    transform[:3, 3] = [row["translation"][k] for k in "xyz"]
    return transform


def main():
    name = "ARC-6"
    root = ROOT / name
    src = DATA_ROOT / name
    out = root
    out.mkdir(exist_ok=True, parents=True)
    source_bag = root / "front_imu.bag"
    tf = yaml.safe_load((src / "metadata/tf.yaml").read_text())
    body = matrix(
        tf["alphasense_imu"]
    )  # Public calibration maps box coordinates to sensor coordinates.
    params = {}
    manifest = json.loads((src / "manifest.json").read_text())
    store = get_typestore(Stores.ROS1_NOETIC)
    typ = store.types["sensor_msgs/msg/CompressedImage"]
    header = store.types["std_msgs/msg/Header"]
    time = store.types["builtin_interfaces/msg/Time"]
    imumsg = root / "derived_alphasense_imu.bag"
    if not imumsg.exists():
        tmp = imumsg.with_suffix(".partial.bag")
        write_imu(src / "data/alphasense_imu.tar", tmp)
        tmp.replace(imumsg)
    with Reader(imumsg) as r:
        imu = np.array([v.time for v in r.indexes[r.connections[0].id]], dtype="int64")
    assert len(imu) and np.all(np.diff(imu) > 0)
    if not (root / "input.json").is_file():
        ledgers = []
        stamps = []
        seq = []
        for i, side in enumerate(("left", "right")):
            group = "alphasense_front_" + side
            with tarfile.open(src / "data" / (group + ".tar")) as t:
                attrs = json.load(t.extractfile(group + "/.zattrs"))
                secs = array(t, "timestamp", group)
                seq.append(array(t, "sequence_id", group))
                stamps.append(np.rint(secs * 1e9).astype("int64"))
            info = yaml.safe_load((src / "metadata" / (group + "_caminfo.yaml")).read_text())[
                "camera_info"
            ]
            assert info == attrs["camera_info"] and np.allclose(
                matrix(attrs["transform"]), matrix(tf[group])
            )
            assert attrs["frame_id"] == info["frame_id"] == group and np.all(np.diff(stamps[i]) > 0)
            params[INFO[i]] = dict(
                intrinsic=info["K"],
                distortion=info["D"],
                model=info["distortion_model"],
                size=[info["width"], info["height"]],
            )
        common = np.intersect1d(*stamps)
        supported = common[(common > imu[0]) & (common < imu[-1])]
        assert len(supported) > 1
        keep = set(supported.tolist())

        def frames(i, cache):
            side = ("left", "right")[i]
            group = "alphasense_front_" + side
            entries = {}
            ledgers.append(entries)
            with tarfile.open(src / "images" / (group + ".tar")) as tar:
                names = {m.name for m in tar.getmembers() if m.isfile()}
                assert names == {f"{group}/{k:06d}.jpeg" for k in range(len(stamps[i]))}
                for k, ns in enumerate(stamps[i]):
                    jpeg = tar.extractfile(f"{group}/{k:06d}.jpeg").read()
                    if k == 0 or k == len(stamps[i]) - 1:
                        assert cv2.imdecode(np.frombuffer(jpeg, "u1"), 0).shape == (1080, 1440)
                    ns = int(ns)
                    sec, nsec = divmod(ns, 10**9)
                    msg = typ(
                        header(int(seq[i][k]), time(sec, nsec), group),
                        "jpeg",
                        np.frombuffer(jpeg, dtype="uint8"),
                    )
                    raw = store.serialize_ros1(msg, "sensor_msgs/msg/CompressedImage")
                    entries[ns] = (cache.tell(), len(raw), len(jpeg), ns)
                    cache.write(raw)
                    if ns in keep:
                        yield ns, i, raw

        tmp = source_bag.with_suffix(".partial.bag")
        with (
            Reader(imumsg) as r,
            Writer(tmp) as w,
            (root / "image_messages.bin").open("wb") as cache,
        ):
            connections = [
                w.add_connection(topic, "sensor_msgs/msg/CompressedImage", typestore=store)
                for topic in IMAGE
            ]
            connections.append(w.add_connection(IMU, "sensor_msgs/msg/Imu", typestore=store))
            imsg = ((t, 2, b) for _, t, b in r.messages())
            for ns, i, raw in heapq.merge(
                frames(0, cache), frames(1, cache), imsg, key=lambda x: (x[0], x[1])
            ):
                w.write(connections[i], int(ns), raw)
        tmp.replace(source_bag)
        np.savez(
            root / "images.npz",
            stamps=common,
            **{
                side: np.array([ledgers[i][int(t)] for t in common])
                for i, side in enumerate(("left", "right"))
            },
        )
        write_calibration(
            root,
            params,
            root,
            *[
                body @ np.linalg.inv(matrix(tf["alphasense_front_" + side]))
                for side in ("left", "right")
            ],
        )
        meta = dict(
            mission=name,
            source=str(src),
            source_revision=manifest["revision"],
            left=len(stamps[0]),
            right=len(stamps[1]),
            stereo=len(common),
            kimera_stereo=len(supported),
            imu=len(imu),
            first_ns=int(common[0]),
            last_ns=int(common[-1]),
            native_first_ns=int(supported[0]),
            native_last_ns=int(supported[-1]),
            duration_s=float((common[-1] - common[0]) / 1e9),
            max_stereo_interval_s=float(np.diff(common).max() / 1e9),
        )
        (root / "input.json").write_text(json.dumps(meta, indent=2))
    if not (out / "ordered_input.json").is_file():
        order(out, source_bag)
    digests = payloads(source_bag)
    assert payloads(out / "ordered.bag") == digests
    # The static prism transform is missing from the release. Cross-check the
    # identical rig on all four same-day ARC recordings with ROS transforms.
    sources = ["ARC-1", "ARC-3", "ARC-4", "ARC-5"]
    transforms = [prism_extrinsics(DATA_ROOT / m) for m in sources]
    levers = []
    for ex in transforms:
        np.testing.assert_allclose(np.linalg.inv(ex["alphasense_imu"]), body, rtol=0, atol=1e-8)
        levers.append((body @ ex["prism"])[:3, 3])
    lever = levers[0]
    for v in levers:
        np.testing.assert_allclose(lever, v, rtol=0, atol=1e-10)
    ours = np.load(root / "rectification.npz")
    archive = np.load(ROOT / "ARC-5/rectification.npz")
    for key in ["imu_from_mac", "P1", "P2", "K_left", "K_right", "D_left", "D_right"]:
        np.testing.assert_allclose(ours[key], archive[key], rtol=1e-6, atol=1e-7)
    with tarfile.open(src / "data/prism_position.tar") as tar:
        assert (
            json.load(tar.extractfile("prism_position/.zattrs"))["frame_id"]
            == "leica_total_station"
        )
        q = np.rint(array(tar, "timestamp", "prism_position") * 1e9).astype("int64")
        xyz = array(tar, "point", "prism_position")
    assert np.isfinite(xyz).all() and xyz.shape == (len(q), 3) and np.all(np.diff(q) > 0)
    np.savez(out / "leica.npz", stamps=q, xyz=xyz, lever=lever)
    note = dict(
        source=str(src),
        source_revision=manifest["revision"],
        timestamp="Published epoch seconds rounded to nanoseconds",
        sensor_sha256_by_topic=digests,
        lever_sources=sources,
        lever=lever.tolist(),
        leica_samples=len(q),
        leica="Released prism_position.tar",
    )
    (out / "provenance.json").write_text(json.dumps(note, indent=2))
    print((root / "input.json").read_text(), flush=True)
    np.savetxt(root / "lever.txt", lever[None])
    configuration(root, name)
    print(note, flush=True)


if __name__ == "__main__":
    main()
