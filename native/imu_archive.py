"""Repack the authors' SNOW-3 AlphaSense IMU Zarr samples as ROS1 messages."""

import ctypes
import ctypes.util
import json
import tarfile

import numpy as np
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore

IMU = "/boxi/alphasense/imu"


def array(tar, name, group="alphasense_imu"):
    base = group + "/" + name + "/"
    meta = json.load(tar.extractfile(base + ".zarray"))
    assert meta["compressor"]["id"] == "blosc" and meta["order"] == "C" and not meta["filters"]
    assert all(a <= b for a, b in zip(meta["shape"], meta["chunks"]))
    blob = tar.extractfile(base + ".".join(["0"] * len(meta["shape"]))).read()
    raw = np.empty(tuple(meta["chunks"]), dtype=meta["dtype"])
    lib = ctypes.CDLL(ctypes.util.find_library("blosc"))
    lib.blosc_decompress.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    assert lib.blosc_decompress(blob, raw.ctypes.data, raw.nbytes) == raw.nbytes
    return raw[tuple(slice(n) for n in meta["shape"])].copy()


def write_imu(source, dest, expected=None):
    with tarfile.open(source) as tar:
        z = {
            k: array(tar, k)
            for k in [
                "timestamp",
                "sequence_id",
                "ang_vel",
                "lin_acc",
                "orien",
                "ang_vel_cov",
                "lin_acc_cov",
                "orien_cov",
            ]
        }
        attrs = json.load(tar.extractfile("alphasense_imu/.zattrs"))
    ts = np.rint(z["timestamp"] * 1e9).astype("int64")
    assert ts[0] > int(1.7e18) and np.all(np.diff(ts) > 0)
    if expected is not None:
        assert len(ts) == expected
    assert (
        attrs["frame_id"] == "alphasense_imu"
        and np.isfinite(z["ang_vel"]).all()
        and np.isfinite(z["lin_acc"]).all()
    )
    print("IMU", ts[[0, -1]], np.median(np.diff(ts)), z["orien"][0], z["lin_acc"][0], flush=True)
    s = get_typestore(Stores.ROS1_NOETIC)
    types = s.types
    vec = types["geometry_msgs/msg/Vector3"]
    quat = types["geometry_msgs/msg/Quaternion"]
    hdr = types["std_msgs/msg/Header"]
    clock = types["builtin_interfaces/msg/Time"]
    imu = types["sensor_msgs/msg/Imu"]
    with Writer(dest) as w:
        c = w.add_connection(IMU, "sensor_msgs/msg/Imu", typestore=s)
        for i, n in enumerate(ts):
            sec, ns = divmod(int(n), 10**9)
            h = hdr(int(z["sequence_id"][i]), clock(sec, ns), attrs["frame_id"])
            msg = imu(
                h,
                quat(*z["orien"][i]),
                z["orien_cov"][i].ravel(),
                vec(*z["ang_vel"][i]),
                z["ang_vel_cov"][i].ravel(),
                vec(*z["lin_acc"][i]),
                z["lin_acc_cov"][i].ravel(),
            )
            w.write(c, int(n), s.serialize_ros1(msg, "sensor_msgs/msg/Imu"))
    return ts, attrs
