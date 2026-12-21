"""Small CPU tests for the scorer and gate protocol. Heavy dependencies are optional."""

import importlib.util
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[1] / "native"
sys.path.insert(0, str(NATIVE))
HAS_SCORE = all(importlib.util.find_spec(m) for m in ("numpy", "scipy", "rosbags"))
HAS_GATE = all(importlib.util.find_spec(m) for m in ("numpy", "torch", "cv2"))


@unittest.skipUnless(HAS_SCORE, "Install the scientific Python dependencies for native scoring")
class Scoring(unittest.TestCase):
    def test_alignment_is_shared_and_has_unit_scale(self):
        import numpy as np
        import score

        stamps = np.arange(100, dtype=np.int64) * 200_000_000
        a = np.linspace(0, 2 * np.pi, len(stamps))
        normal = np.tile(np.eye(4), (len(a), 1, 1))
        normal[:, :3, 3] = np.column_stack((np.cos(a), np.sin(a), np.zeros_like(a)))
        lever = np.array([0.1, 0.2, 0.0])
        truth = normal[:, :3, 3] + lever + [10.0, -5.0, 3.0]
        other = normal.copy()
        other[:, 2, 3] += 1.0
        result = score.score(
            {"normal": (stamps, normal), "other": (stamps, other)}, stamps, truth, lever, 0
        )
        self.assertAlmostEqual(result["paths"]["normal"]["rmse_m"], 0)
        self.assertAlmostEqual(result["paths"]["other"]["rmse_m"], 1)
        self.assertEqual(result["fixes"], 100)

    def test_long_interpolation_gap(self):
        import numpy as np
        import score

        t = np.array([0, 200_000_000, 900_000_000])
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[:, 0, 3] = [0, 2, 9]
        query = np.array([-5, 100_000_000, 200_000_000, 300_000_000, 900_000_000])
        p, use, _ = score.sample(t, poses, query, np.array([1.0, 0.0, 0.0]))
        self.assertListEqual(use.tolist(), [False, True, True, False, True])
        self.assertAlmostEqual(p[1, 0], 2)


@unittest.skipUnless(
    HAS_GATE and hasattr(socket, "AF_UNIX"), "Requires PyTorch, OpenCV and Unix sockets"
)
class GateProtocol(unittest.TestCase):
    def test_pass_control(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            np.savez(root / "images.npz", stamps=np.array([100, 200, 300]), left=np.zeros((3, 4)))
            (root / "image_messages.bin").touch()
            cmd = [
                sys.executable,
                "-B",
                str(NATIVE / "gate/serve.py"),
                "stationarity_pass",
                temp,
                str(root / "out"),
                temp,
            ]
            child = subprocess.Popen(cmd, env={**os.environ, "OMP_NUM_THREADS": "1"})
            try:
                path = root / "weights.sock"
                deadline = time.monotonic() + 30
                while not path.exists():
                    self.assertIsNone(child.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.05)
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
                    peer.settimeout(10)
                    peer.connect(str(path))
                    peer.sendall(struct.pack("<qqI6d", 100, 200, 1, 10, 20, 11, 21, 0.1, 42))
                    self.assertEqual(
                        peer.recv(12, socket.MSG_WAITALL), struct.pack("<qf", 200, 1.0)
                    )
                    peer.sendall(struct.pack("<qqI", 200, 300, 0))
                    self.assertEqual(peer.recv(8, socket.MSG_WAITALL), struct.pack("<q", 300))
                self.assertEqual(child.wait(timeout=15), 0)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()


if __name__ == "__main__":
    unittest.main()
