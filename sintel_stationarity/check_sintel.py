"""Audit the motion-only truth, classification cutoff and correctly tracked moving points."""

import json
import zipfile

import numpy as np
import pandas as pd
import torch
from stationarity import BASE, INPUTS, ROOT, model

# stationarity adds the motion module directory to the search path.
from labels import DATA, DEPTH, camera, depth, project


def main():
    report = json.loads((ROOT / "training.json").read_text())
    ck = torch.load(ROOT / "stationarity.pt", map_location="cpu", weights_only=True)
    threshold = ck["keep_if_static_score_at_least"]
    torch.set_num_threads(2)
    net = model.head(len(INPUTS)).eval()
    net.load_state_dict(ck["state_dict"])
    pieces = []
    max_error = 0.0
    with zipfile.ZipFile(DATA / DEPTH) as archive, torch.inference_mode():
        for path in sorted((ROOT / "features").glob("*.npz")):
            scene = path.stem
            truth = pd.read_parquet(BASE / "labels" / (scene + ".parquet"))
            pair = int(truth.pair.iloc[len(truth) // 2])
            d = truth[truth.pair == pair]
            src = d[["sx", "sy"]].to_numpy()
            x, y = src.astype(int).T
            actual = project(
                src,
                depth(archive, scene, pair)[y, x].astype(float),
                camera(archive, scene, pair),
                camera(archive, scene, pair + 1),
                "z",
            )
            max_error = max(
                max_error, float(np.max(np.abs(actual - d[["rigid_x", "rigid_y"]].to_numpy())))
            )
            if scene.split("_")[0] not in report["test"]["families"]:
                continue
            with np.load(path) as z:
                labels = z["y"]
                ref = truth.set_index("row").loc[z["row"]]
                assert np.array_equal(ref.pair, z["pair"])
                p = (
                    net(
                        torch.from_numpy(
                            model.normalise(
                                z["x"].astype("float32"), ck["mean"].numpy(), ck["scale"].numpy()
                            )
                        )
                    )[:, 0]
                    .sigmoid()
                    .numpy()
                )
                pieces.append(
                    pd.DataFrame(dict(static=labels, score=p, lk_epe=ref.lk_epe.to_numpy()))
                )
    assert max_error < 1e-8, max_error
    table = pd.concat(pieces)
    row = {}
    for name, mask in [
        ("all", np.ones(len(table), dtype=bool)),
        ("correct_lk_within_1px", table.lk_epe <= 1),
        ("bad_lk_over_3px", table.lk_epe > 3),
    ]:
        grp = table[mask]
        st = grp[grp.static]
        mv = grp[~grp.static]
        row[name] = dict(
            static=len(st),
            moving=len(mv),
            retain_static=float((st.score >= threshold).mean()),
            reject_moving=float((mv.score < threshold).mean()),
        )
    assert np.isclose(row["all"]["retain_static"], report["test"]["static_kept"])
    assert np.isclose(row["all"]["reject_moving"], report["test"]["moving_rejected"])
    result = dict(
        selected_projection_checks=len(list((ROOT / "features").glob("*.npz"))),
        max_projection_error_px=max_error,
        test_results=row,
    )
    (ROOT / "heldout_motion_check.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
