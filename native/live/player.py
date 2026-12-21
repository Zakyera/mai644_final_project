"""ROS 1 sensor player. Both clocks log real pair release. Only the paced run waits for the GPU."""

import json
import os
import struct
import time
from pathlib import Path

import rosbag
import roslib.message
import rospy
from rosgraph_msgs.msg import Clock

D = Path("/output")
S = Path("/stream")


def published_type(original):
    class Encoded(original):
        _has_header = False

        def serialize(self, buf):
            buf.write(self.payload)

    return Encoded


def main():
    cfg = json.loads((S / "run.json").read_text())
    channel = os.environ["CHANNEL"]
    rospy.init_node("cv_switch_player", anonymous=True)
    clock = rospy.Publisher("/clock", Clock, queue_size=1)
    with (
        rosbag.Bag("/sensors.bag") as bag,
        (D / "released.bin").open("ab", buffering=0) as released,
    ):
        types = {
            name: published_type(roslib.message.get_message_class(info.msg_type))
            for name, info in bag.get_type_and_topic_info().topics.items()
        }
        pubs = {name: rospy.Publisher(name, cls, queue_size=None) for name, cls in types.items()}
        start_clock = next(bag.read_messages(raw=True))[2]
        deadline = time.monotonic() + 120
        while (
            not all(pub.get_num_connections() for pub in pubs.values())
            or not (S / "ready").exists()
        ):
            clock.publish(Clock(start_clock))
            if time.monotonic() > deadline or (S / "STOP").exists():
                raise RuntimeError("Not ready")
            time.sleep(0.025)
        (D / "connected").touch()
        while not all((S / ch / "connected").exists() for ch in cfg["channels"]):
            if time.monotonic() > deadline or (S / "STOP").exists():
                raise RuntimeError("Peer not ready")
            time.sleep(0.005)
        time.sleep(0.5)
        epoch = time.monotonic_ns()
        start_ns = start_clock.to_nsec()
        last_clock = frames = 0
        frame = -1
        sides = set()
        print("Start", epoch, channel, flush=True)
        for topic, raw, stamp in bag.read_messages(raw=True):
            _, payload, _, _, _ = raw
            if cfg["short"] and frames >= cfg["limit"] and topic.endswith("/compressed"):
                break
            now = stamp.to_nsec()
            if channel == "paced" and topic.endswith("/compressed") and not sides and frames:
                limit = time.monotonic() + 30
                while (S / "mac.bin").stat().st_size < (frames + 2) * 136:
                    if time.monotonic() > limit or (S / "STOP").exists():
                        raise RuntimeError("GPU stalled")
                    time.sleep(0.001)
            target = epoch + now - start_ns
            delay = target - time.monotonic_ns()
            if delay > 0:
                time.sleep(delay / 1e9)
            if channel == "paced" and delay < -1000000:
                epoch -= delay
            if now - last_clock >= 10000000:
                clock.publish(Clock(stamp))
                last_clock = now
            msg = types[topic]()
            msg.payload = payload
            pubs[topic].publish(msg)
            if topic.endswith("/compressed"):
                sec, ns = struct.unpack_from("<II", payload, 4)
                ts = sec * 10**9 + ns
                if not sides:
                    assert ts > frame
                    frame = ts
                assert frame == ts and topic not in sides
                sides.add(topic)
                if len(sides) == 2:
                    assert released.write(struct.pack("<qq", frame, time.monotonic_ns())) == 16
                    frames += 1
                    sides.clear()
                    if frames % 250 == 0:
                        print("frames", frames, flush=True)
            if frames >= cfg["limit"] and not sides and now - frame > 60000000 and cfg["short"]:
                break
        assert frames == cfg["limit"], (frames, cfg["limit"])
        (D / "sensors_done").write_text(str(frame))
        print("Finished", frames, time.monotonic_ns(), flush=True)


if __name__ == "__main__":
    main()
