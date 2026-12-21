"""Extract model inputs without opening any ground-truth archive."""

import sys
import zipfile

import cv2
import numpy as np
import torch
from model import DATA_ROOT, LK_SETTINGS, ROOT

sys.path.insert(0, str(ROOT.parent / "external"))
from readers import corners, decode


@torch.inference_mode()
def main():
    folder = ROOT / "features"
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(
        DATA_ROOT / "CV_Tracking/Sintel/MPI-Sintel-training_images.zip"
    ) as archive:
        groups = {}
        for name in sorted(archive.namelist()):
            if name.startswith("training/final/") and name.endswith(".png"):
                scene = name.split("/")[-2]
                groups.setdefault(scene, []).append(name)
        assert len(groups) == 23 and sum(len(g) - 1 for g in groups.values()) == 1041
        for scene, files in groups.items():
            dest = folder / (scene + ".npz")
            if dest.exists():
                continue
            columns = {c: [] for c in ("pair", "src", "dst")}
            prev = decode(archive.read(files[0]))
            for i, name in enumerate(files[1:], 1):
                assert name.endswith(f"frame_{i + 1:04d}.png")
                cur = decode(archive.read(name))
                pts = corners(prev)
                if len(pts):
                    end, status, error = cv2.calcOpticalFlowPyrLK(
                        prev,
                        cur,
                        pts[:, None],
                        pts[:, None].copy(),
                        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                        **LK_SETTINGS,
                    )
                    end = end.reshape(-1, 2)
                    l1 = error.ravel()
                    ok = (
                        status.ravel().astype(bool)
                        & np.isfinite(l1)
                        & ((end >= 0) & (end <= np.array(cur.shape[::-1]) - 1)).all(1)
                    )
                    a, b, l1 = pts[ok], end[ok], l1[ok]
                    for k, v in dict(pair=np.full(len(a), i, "int16"), src=a, dst=b).items():
                        columns[k].append(v)
                prev = cur
            arrays = {k: np.concatenate(v) for k, v in columns.items()}
            assert np.isfinite(arrays["dst"]).all()
            tmp = dest.with_suffix(".partial.npz")
            np.savez(tmp, **arrays)
            tmp.replace(dest)
            print(scene, len(arrays["pair"]), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    main()
