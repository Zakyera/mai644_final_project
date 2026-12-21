"""Fit on six Sintel families, pick the decision on two, and test on two unseen families."""

import hashlib
import json

import numpy as np
import torch
from scipy.stats import mannwhitneyu
from stationarity import INPUTS, ROOT, TARGET, model
from train import SEED, fit


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    arrays = []
    labels = []
    families = []
    files = sorted((ROOT / "features").glob("*.npz"))
    assert len(files) == 23
    for p in files:
        with np.load(p) as z:
            arrays.append(z["x"].astype("float32"))
            labels.append(z["y"])
            families.extend([p.stem.split("_")[0]] * len(z["y"]))
    x = np.concatenate(arrays)
    y = np.concatenate(labels)
    fam = np.array(families)
    cal = np.isin(fam, ["alley", "shaman"])
    test = np.isin(fam, ["market", "temple"])
    train = ~(cal | test)
    checkpoint = ROOT / "stationarity.pt"
    fit(
        x,
        y.astype("float32"),
        train,
        None,
        save=True,
        checkpoint_path=checkpoint,
        input_names=INPUTS,
    )
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    ck.pop("target_scale_px")
    net = model.head(len(INPUTS)).eval()
    net.load_state_dict(ck["state_dict"])
    with torch.inference_mode():
        xx = torch.from_numpy(model.normalise(x, ck["mean"].numpy(), ck["scale"].numpy()))
        p = torch.cat([net(batch)[:, 0].sigmoid() for batch in xx.split(2048)]).numpy()
    threshold = min(0.5, float(np.quantile(p[cal & y], 0.05, method="lower")))
    ck.update(
        target=TARGET,
        keep_if_static_score_at_least=threshold,
        decision_rule="5th percentile on calibration static positives, capped at 0.5",
        static_image_px_max=0.5,
        static_relative_depth_max=0.005,
        moving_image_px_min=3.0,
        moving_relative_depth_min=0.02,
    )
    temp = checkpoint.with_suffix(".partial")
    torch.save(ck, temp)
    temp.replace(checkpoint)
    report = {
        "encoder_sha256": ck["encoder_sha256"],
        "seed": SEED,
        "cutoff": threshold,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    for name, mask in [("train", train), ("calibration", cal), ("test", test)]:
        reject = p < threshold
        report[name] = dict(
            families=sorted(set(fam[mask].tolist())),
            static_n=int((mask & y).sum()),
            moving_n=int((mask & ~y).sum()),
            static_kept=float((~reject)[mask & y].mean()),
            moving_rejected=float(reject[mask & ~y].mean()),
            auc=float(
                mannwhitneyu(p[mask & y], p[mask & ~y], method="asymptotic").statistic
                / ((mask & y).sum() * (mask & ~y).sum())
            ),
        )
    (ROOT / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
