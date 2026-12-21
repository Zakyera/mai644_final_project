"""Fetch pinned dependencies into new directories, or verify existing clean checkouts."""

import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native"
SOURCES = {
    "MAC-VO": ("MAC-VO", "8683b532d6f6e8981f6b1a646fb5f52f02c1ea61", {}),
    "Kimera-VIO": (
        "Zakyera",
        "ce8c59b7b273ab5ac29db7e5572e1623760e19c7",
        {
            "gate/FrameWeights.cpp": "src/frontend/FrameWeights.cpp",
            "gate/FrameWeights.h": "src/frontend/FrameWeights.h",
        },
    ),
    "Kimera-VIO-ROS": (
        "Zakyera",
        "d13b7b94cf4bc99bf9ed35b09163850463f4ed8d",
        {
            "live/LiveSwitch.cpp": "src/LiveSwitch.cpp",
        },
    ),
}


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True)


def setup(name, root, check_only):
    owner, commit, copies = SOURCES[name]
    folder = root / name
    if not check_only:
        folder.mkdir(parents=True, exist_ok=False)
        git(folder, "init", "-q")
        git(folder, "remote", "add", "origin", f"https://github.com/{owner}/{name}.git")
        git(folder, "fetch", "--depth=1", "origin", commit)
        git(folder, "checkout", "--detach", "FETCH_HEAD")
    head = subprocess.check_output(
        ["git", "-C", str(folder), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != commit:
        raise ValueError(f"{folder} needs revision {commit}, found {head}")
    patch = NATIVE / (name + ".patch")
    git(folder, "apply", "--check", str(patch))
    if not check_only:
        git(folder, "apply", str(patch))
        for source, target in copies.items():
            dest = folder / target
            if dest.exists():
                raise FileExistsError(dest)
            shutil.copyfile(NATIVE / source, dest)
    print(name, commit, "checked" if check_only else "patched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "third_party")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check pins and patches without modifying existing sources",
    )
    parser.add_argument(
        "--mac-only", action="store_true", help="Skip the two native Kimera packages"
    )
    args = parser.parse_args()
    for name in ["MAC-VO"] if args.mac_only else SOURCES:
        setup(name, args.root.resolve(), args.check_only)
