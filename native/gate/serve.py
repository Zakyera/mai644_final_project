"""Score actual incoming native LK tracks from the growing replay; ground truth is never loaded."""

import argparse
import hashlib
import json
import socket
import struct
import sys
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch

P = Path(__file__).resolve().parent
TRAIN = P.parents[1] / "motion"
sys.path.insert(0, str(TRAIN))

header = struct.Struct("<qqI")
record = np.dtype([("landmark", "<i8"), ("weight", "<f4")])


def read(sock, n, allow_eof=False):
    data = bytearray()
    while len(data) < n:
        try:
            b = sock.recv(n - len(data))
        except ConnectionResetError:
            if allow_eof and not data:
                return None
            raise
        if not b and not data and allow_eof:
            return None
        if not b:
            raise EOFError("Short native request")
        data.extend(b)
    return data


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["stationarity", "stationarity_tuned", "stationarity_pass"])
    parser.add_argument("ipc", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mission", type=Path, help="Directory produced by native/prepare.py")
    a = parser.parse_args()
    mission = a.mission
    a.ipc.mkdir(exist_ok=True, parents=True)
    a.folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = enc = None
    digest = None
    cutoff = None
    is_gate = a.mode in ("stationarity", "stationarity_tuned")
    if is_gate:
        import model

        sys.path.insert(0, str(TRAIN.parent / "sintel_stationarity"))
        import stationarity

        path = stationarity.ROOT / (
            "last_block/stationarity_last_block.pt"
            if a.mode == "stationarity_tuned"
            else "stationarity.pt"
        )
        ck = torch.load(path, map_location="cpu", weights_only=True)
        names = stationarity.INPUTS
        assert ck["target"] == stationarity.TARGET and ck["inputs"] == names
        cutoff = ck["keep_if_static_score_at_least"]
        net = model.head(len(names)).eval()
        net.load_state_dict(ck["state_dict"])
        mean = ck["mean"].numpy()
        scale = ck["scale"].numpy()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if is_gate:
        enc = model.get_encoder()
    if is_gate:
        (a.folder / "loaded_checkpoint.json").write_text(
            json.dumps(dict(mode=a.mode, checkpoint_sha256=digest, static_cutoff=cutoff))
        )
    if a.mode == "stationarity_tuned":
        assert ck["block_name"] == "0.svt.blocks.1.1"
        enc.get_submodule(ck["block_name"]).load_state_dict(ck["block_state_dict"], strict=True)
    with np.load(mission / "images.npz") as z:
        stamps = z["stamps"]
        indices = z["left"]
    slot = {int(t): i for i, t in enumerate(stamps)}
    old_stamp = None
    prev_map = None
    pairs = tracks = 0
    first = None
    raw_weights = nullcontext()
    if is_gate:
        raw_weights = (a.folder / "static_scores.f32").open("wb")
    with (
        raw_weights as before,
        (mission / "image_messages.bin").open("rb") as raw,
        (a.folder / "scores.bin").open("wb") as ledger,
        (a.folder / "pairs.csv").open("w", 1) as summary,
    ):

        def features(t):
            pos, size, jpg, _ = map(int, indices[slot[t]])
            raw.seek(pos + size - jpg)
            im = cv2.imdecode(np.frombuffer(raw.read(jpg), "u1"), cv2.IMREAD_GRAYSCALE)
            assert im.shape == (1080, 1440)
            return model.encode(enc, im)

        summary.write("previous_ns,current_ns,tracks,min,mean,max\n")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(a.ipc / "weights.sock"))
            server.listen(1)
            conn, _ = server.accept()
            with conn:
                while True:
                    h = read(conn, header.size, True)
                    if h is None:
                        break
                    prev, cur, n = header.unpack(h)
                    assert slot[prev] + 1 == slot[cur] and (old_stamp is None or prev == old_stamp)
                    arr = np.frombuffer(read(conn, n * 48), dtype="<f8").reshape(n, 6)
                    ids = arr[:, 5].astype("<i8")
                    assert len(set(ids)) == n
                    src = arr[:, :2].astype("float32")
                    if not is_gate:
                        weights = np.ones(n, "<f4")
                    else:
                        if prev_map is None:
                            prev_map = features(prev)
                        cur_map = features(cur)
                        x = stationarity.inputs(prev_map, cur_map, src, (1080, 1440))
                        prev_map = cur_map
                        weights = (
                            net(torch.from_numpy(model.normalise(x, mean, scale)))[:, 0]
                            .sigmoid()
                            .numpy()
                            .astype("<f4")
                        )
                    assert np.isfinite(weights).all() and ((weights >= 0) & (weights <= 1)).all()
                    if before is not None:
                        before.write(weights.tobytes())
                        if is_gate:
                            weights = (weights >= cutoff).astype("<f4")
                    scores = np.empty(n, dtype=record)
                    scores["landmark"] = ids
                    scores["weight"] = weights
                    ledger.write(h)
                    ledger.write(scores.tobytes())
                    ledger.flush()
                    if before is not None:
                        before.flush()
                    summary.write(
                        f"{prev},{cur},{n},"
                        + (
                            ",".join(str(float(f(weights))) for f in (np.min, np.mean, np.max))
                            if n
                            else ",,"
                        )
                        + "\n"
                    )
                    conn.sendall(struct.pack("<q", cur) + weights.tobytes())
                    old_stamp = cur
                    pairs += 1
                    tracks += n
                    if first is None:
                        first = cur
    (a.folder / "scorer.json").write_text(
        json.dumps(
            dict(
                mode=a.mode,
                checkpoint_sha256=digest,
                pairs=pairs,
                tracks=tracks,
                first_ns=first,
                last_ns=old_stamp,
                static_cutoff=cutoff,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
