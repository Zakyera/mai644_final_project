"""Public benchmark images, source queries and independent references."""

import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DATA = Path(os.environ["DATA_ROOT"]).resolve() / "CV_Tracking"


@dataclass
class Pair:
    dataset: str
    condition: str
    scene: str
    pair: str
    a: np.ndarray
    b: np.ndarray
    points: np.ndarray
    truth: np.ndarray
    valid: np.ndarray
    mask: np.ndarray
    scale: int
    material: object = ""


def corners(a):
    p = cv2.goodFeaturesToTrack(a, 300, 0.001, 20, blockSize=3)
    return p.reshape(-1, 2) if p is not None else np.empty((0, 2), np.float32)


def decode(raw, gray=False):
    a = cv2.imdecode(np.frombuffer(raw, "u1"), cv2.IMREAD_UNCHANGED if gray else cv2.IMREAD_COLOR)
    assert a is not None
    return a if gray else cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)


def flo(raw):
    magic = np.frombuffer(raw, "<f4", count=1)[0]
    w, h = np.frombuffer(raw, "<i4", count=2, offset=4)
    assert magic == 202021.25 and 0 < w < 10000 and 0 < h < 10000
    return np.frombuffer(raw, "<f4", offset=12).reshape(h, w, 2)


def sintel_jobs():
    base = DATA / "Sintel"
    with (
        zipfile.ZipFile(base / "MPI-Sintel-training_images.zip") as images,
        zipfile.ZipFile(base / "MPI-Sintel-training_extras.zip") as labels,
    ):
        groups = {}
        for name in sorted(labels.namelist()):
            if name.startswith("training/flow/") and name.endswith(".flo"):
                groups.setdefault(Path(name).parent.name, []).append(Path(name).stem)
        assert len(groups) == 23 and sum(map(len, groups.values())) == 1041
        for scene, keys in groups.items():

            def read(scene=scene, keys=keys):
                for key in keys:
                    next_key = f"frame_{int(key[-4:]) + 1:04d}"

                    def image(kind, k):
                        return decode(images.read(f"training/{kind}/{scene}/{k}.png"))

                    a = image("clean", key)
                    pts = corners(a)
                    x, y = pts.astype(int).T

                    def mask(kind):
                        return (
                            decode(labels.read(f"training/{kind}/{scene}/{key}.png"), True)[y, x]
                            == 0
                        )

                    gt = flo(labels.read(f"training/flow/{scene}/{key}.flo"))[y, x]
                    valid = mask("invalid") & np.isfinite(gt).all(axis=1)
                    visible = mask("occlusions")
                    for kind in ("clean", "final"):
                        yield Pair(
                            "Sintel",
                            kind,
                            scene,
                            key,
                            a if kind == "clean" else image(kind, key),
                            image(kind, next_key),
                            pts,
                            gt,
                            valid,
                            visible,
                            1,
                        )

            yield scene, read
