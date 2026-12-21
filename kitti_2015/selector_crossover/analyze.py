"""Score the four combinations, and pair bootstrap samples by scene."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NAMES = ["Kimera", "MAC-VO"]
EXAMPLE = 194


def point_scores(d):
    for method in ("lk", "mac"):
        d[method + "_epe"] = np.hypot(d[method + "_u"] - d.gt_u, d[method + "_v"] - d.gt_v)
        d[method + "_hit"] = d.eligible & (d[method + "_epe"] <= 1)
    return d


def corner_strength(d):
    """Describe the labeled patches using their within-image Shi–Tomasi percentiles."""
    root = Path(json.loads((HERE / "run.json").read_text())["source"])
    groups = {name: [] for name in NAMES}
    for scene, rows in d[d.eligible].groupby("scene"):
        image = cv2.imread(str(root / "image_2" / f"{scene:06d}_10.png"))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        strength = cv2.cornerMinEigenVal(gray, blockSize=3, ksize=3)
        population = np.sort(strength[32:-32, 32:-32], axis=None)
        for name, q in rows.groupby("selector"):
            strength_q = strength[q.y, q.x]
            rank = (
                np.searchsorted(population, strength_q, "left")
                + np.searchsorted(population, strength_q, "right")
            ) / 2
            groups[name].extend(100 * rank / len(population))
    return {name: float(np.median(values)) for name, values in groups.items()}


def evaluate(d):
    rows = []
    for (scene, selector), q in d.groupby(["scene", "selector"]):
        valid = q[q.eligible]
        rows.append(
            dict(
                scene=int(scene),
                selector=selector,
                selected=len(q),
                scored=len(valid),
                lk_hits=int(valid.lk_hit.sum()),
                mac_hits=int(valid.mac_hit.sum()),
                lk_missing=int((~valid.lk_ok).sum()),
            )
        )
    counts = pd.DataFrame(rows)
    counts.to_csv(HERE / "by_scene.csv", index=False)
    totals = counts.drop(columns="scene").groupby("selector").sum()
    assert counts.groupby("selector").size().eq(200).all()
    assert totals.selected.nunique() == 1
    assert (counts.scored > 0).all()
    summary = {}
    for name in NAMES:
        row = totals.loc[name]
        same = d[d.eligible & (d.selector == name)]
        summary[name] = {k: int(v) for k, v in row.items()}
        for tracker in ["lk", "mac"]:
            summary[name][tracker + "_pct"] = 100 * row[tracker + "_hits"] / row.scored
            summary[name][tracker + "_scene_mean_pct"] = float(
                100
                * (
                    counts[counts.selector == name][tracker + "_hits"]
                    / counts[counts.selector == name].scored
                ).mean()
            )
            summary[name][tracker + "_median_returned_px"] = float(same[tracker + "_epe"].median())
    rng = np.random.default_rng(20261214)
    draws = rng.integers(0, 200, (5000, 200))
    samples = {}
    for name in NAMES:
        grouped = counts[counts.selector == name].sort_values("scene")
        assert grouped.scene.tolist() == list(range(200))
        for tr in ["lk", "mac"]:
            hits = grouped[tr + "_hits"].to_numpy()
            n = grouped.scored.to_numpy()
            samples[(name, tr)] = 100 * hits[draws].sum(1) / n[draws].sum(1)
    diffs = {}
    for key, first, second in [
        ("selector_lk", ("MAC-VO", "lk"), ("Kimera", "lk")),
        ("selector_mac", ("MAC-VO", "mac"), ("Kimera", "mac")),
        ("tracker_on_kimera", ("Kimera", "mac"), ("Kimera", "lk")),
        ("tracker_on_mac", ("MAC-VO", "mac"), ("MAC-VO", "lk")),
    ]:
        diff = samples[first] - samples[second]
        diffs[key] = dict(
            points=float(
                summary[first[0]][first[1] + "_pct"] - summary[second[0]][second[1] + "_pct"]
            ),
            ci95=np.quantile(diff, [0.025, 0.975]).tolist(),
        )
    example = (
        counts[counts.scene == EXAMPLE].drop(columns="scene").set_index("selector").to_dict("index")
    )
    results = dict(
        corner_strength_median_percentile=corner_strength(d),
        totals=summary,
        differences=diffs,
        example_scene=EXAMPLE,
        example=example,
        min_per_scene=int(counts.selected.min()),
        max_per_scene=int(counts.selected.max()),
    )
    (HERE / "scores.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def report(r):
    lines = [
        "Which points should LK track?",
        "KITTI 2015  |  Same two selectors crossed with the same two trackers",
        "",
        "Selector  | Tracker | Selected | Scoreable | Hits within 1 px | Success | Scene mean",
    ]
    for name in NAMES:
        t = r["totals"][name]
        for tracker, label in [("lk", "LK"), ("mac", "MAC-VO")]:
            lines.append(
                f"{name} | {label} | {t['selected']:,} | {t['scored']:,} | {t[tracker + '_hits']:,} | {t[tracker + '_pct']:.2f}% | {t[tracker + '_scene_mean_pct']:.2f}%"
            )
    lines += [
        "",
        "Percentage-point differences, paired whole-scene bootstrap (5,000 draws), 95% percentile intervals.",
    ]
    for k, v in r["differences"].items():
        lo, hi = v["ci95"]
        lines.append(f"{k}: {v['points']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    lines += [
        "",
        "The score pools selected pixels with non-occluded ground truth and an in-frame true endpoint. Failed tracks count as misses. Each selector receives the same number of starting points per scene. The native MAC-VO selector uses both frames to assess match uncertainty and samples candidates with one fixed seed per scene. Kimera uses first-frame Shi–Tomasi corners. The comparison measures the original pipelines’ design choices; the selector contrast scores different point populations. Identity of a scene is preserved when bootstrapping. Intervals describe scene variation conditional on these weights and seeds.",
        "",
        "The normal Kimera VIO backend and IMU are outside this image-pair test. KITTI supplies labels at only part of each image. The reported accuracy applies to scoreable points. Numbers of known correct endpoints are observed yields and do not estimate the accuracy of unlabeled pixels.",
        "",
        f"Selected per scene: {r['min_per_scene']} to {r['max_per_scene']}. Example scene {EXAMPLE} was specified before scoring.",
    ]
    for name in NAMES:
        t = r["example"][name]
        lines.append(
            f"{name} picks: {t['selected']} selected, {t['scored']} scoreable, {t['lk_hits']} LK hits, {t['mac_hits']} MAC-VO hits."
        )
    lines += [
        "",
        "Descriptive check after scoring. Median Shi–Tomasi corner-strength percentile among scored picks, relative to pixels inside the same source-image border (midranks for ties). This describes the patches each selector favored and does not establish a cause of the accuracy difference.",
    ]
    for name, value in r["corner_strength_median_percentile"].items():
        lines.append(f"{name}: {value:.2f} percentile.")
    lines += [
        "",
        "Reproduce with the MAC-VO project virtual environment. Run experiment.py on the GPU, then analyze.py. run.json records the checkpoint and source revision. tracks.parquet contains the individual predictions. by_scene.csv contains every paired scene.",
    ]
    (HERE / "RESULTS.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    data = point_scores(pd.read_parquet(HERE / "tracks.parquet"))
    results = evaluate(data)
    report(results)
