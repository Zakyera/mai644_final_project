"""Measure changes in the same track's endpoint before and after LK refinement."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parent
LABELS = {"2015": "KITTI 2015", "clean": "Sintel Clean", "final": "Sintel Final"}
METHODS = {"lk": "LK alone", "mac": "MAC-VO alone", "hybrid": "MAC-VO followed by LK"}


def counts(d):
    before = d.mac_epe.le(1)
    after = d.hybrid_epe.le(1)
    closer = d.hybrid_epe.lt(d.mac_epe)
    farther = d.hybrid_epe.gt(d.mac_epe)
    equal = d.hybrid_epe.eq(d.mac_epe)
    gained = ~before & after
    spoiled = before & ~after
    got = int(d.hybrid_ok.sum())
    assert int((closer | farther | equal).sum()) == got
    assert gained.sum() - spoiled.sum() == after.sum() - before.sum()
    return dict(
        n=len(d),
        mac_within=int(before.sum()),
        mac_outside=int((~before).sum()),
        fixed=int(gained.sum()),
        spoiled=int(spoiled.sum()),
        spoiled_by_miss=int((before & ~d.hybrid_ok).sum()),
        kept_correct=int((before & after).sum()),
        still_outside_or_lost=int((~before & ~after).sum()),
        hybrid_returned=got,
        closer=int(closer.sum()),
        farther=int(farther.sum()),
        unchanged=int(equal.sum()),
        net=int(gained.sum() - spoiled.sum()),
    )


def summarize(d, label):
    shared = d.lk_ok & d.hybrid_ok
    c = counts(d)
    m = {}
    displacement = np.hypot(d.gt_du, d.gt_dv)
    outlier_threshold = np.maximum(3.0, 0.05 * displacement)
    for name in METHODS:
        err = d[name + "_epe"]
        x = err[shared]
        m[name] = dict(
            returned=int(err.notna().sum()),
            within=int(err.le(1).sum()),
            within_rate=float(err.le(1).mean()),
            shared_mean=float(x.mean()),
            shared_median=float(x.median()),
            shared_p90=float(x.quantile(0.9)),
            bad_or_missing=float((err.isna() | err.gt(outlier_threshold)).mean()),
        )
    by_scene = pd.DataFrame([dict(scene=k, **counts(g)) for k, g in d.groupby("scene", sort=True)])
    clusters = by_scene.scene if label == "KITTI 2015" else by_scene.scene.str.split("_").str[0]
    grouped = by_scene.groupby(clusters)[["n", "net"]].sum()
    rng = np.random.default_rng(20261214)
    draw = rng.multinomial(len(grouped), np.full(len(grouped), 1 / len(grouped)), size=5000)
    denom = draw @ grouped.n.to_numpy()
    ci = np.quantile((draw @ grouped.net.to_numpy())[denom > 0] / denom[denom > 0], [0.025, 0.975])
    return dict(
        label=label,
        shared_three=int(shared.sum()),
        methods=m,
        changes=c,
        net_1px_bootstrap_95pct_pp=(ci * 100).tolist(),
        clusters=len(grouped),
        by_scene=by_scene.to_dict(orient="records"),
    )


def figure(results):
    colors = ["#48586c", "#215ea6", "#008074"]
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1]}
    )
    y = np.arange(3)
    for idx, (key, name) in enumerate(METHODS.items()):
        vals = [100 * r["methods"][key]["within_rate"] for r in results]
        bars = axes[0].barh(y + (idx - 1) * 0.23, vals, 0.20, label=name, color=colors[idx])
        axes[0].bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    axes[0].set(
        xlim=(0, 106), xlabel="Eligible tracks within 1 pixel (%)", title="Endpoint accuracy"
    )
    axes[0].legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8
    )
    per = lambda r, k: 100 * r["changes"][k] / r["changes"]["n"]
    a = np.array([per(r, "fixed") for r in results])
    b = -np.array([per(r, "spoiled") for r in results])
    ax = axes[1]
    ax.barh(y, b, height=0.35, color="#bd5a30", label="Left the 1 px tolerance")
    ax.barh(y, a, height=0.35, color="#008074", label="Entered the 1 px tolerance")
    for j in range(len(y)):
        ax.text(
            b[j] + 0.4,
            j,
            f"{b[j]:.1f}%",
            ha="left",
            va="center",
            fontsize=9,
            color="white",
            weight="bold",
        )
        ax.text(a[j] + 0.15, j, f"+{a[j]:.1f}%", ha="left", va="center", fontsize=9)
    ax.axvline(0, color="#334155", lw=0.8)
    ax.set(
        xlim=(min(b) - 1, max(a) + 4),
        xlabel="Share of all eligible tracks (%)",
        title="Changes after refining MAC-VO",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=8)
    for ax in axes:
        ax.set_yticks(y, labels=[r["label"] for r in results])
        ax.invert_yaxis()
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "endpoint_comparison.png", dpi=150)
    plt.close(fig)


def main():
    d = pd.read_parquet(OUT / "tracks.parquet")
    results = []
    for condition, label in LABELS.items():
        group = d[d.condition.eq(condition)]
        results.append(summarize(group, label))
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    lines = [
        "MAC-VO initialization for Kimera-configured pyramidal LK",
        "",
        "The three methods used the same saved source corners and image pairs. LK alone starts at the source pixel. The refinement starts at the saved MAC-VO Fast endpoint in the next image. Both LK runs use 24 × 24 windows, pyramid maxLevel 4, 30 iterations, epsilon 0.1 and the OpenCV initial-flow flag. A failed refinement counts as a miss. The endpoints are measured in original image pixels.",
        "KITTI covers all 200 labeled training scenes. Sintel covers 1,041 pairs from 23 sequences in each render, with each Clean corner reused in Final. The one-pixel success denominator includes every valid, non-occluded query with a reference endpoint inside the image. Shared error statistics use the same successful tracks for all three methods. A bad track exceeds both 3 px and 5% of the ground-truth displacement.",
        "Every zero-start LK status and flow component was checked against the archive on all original queries. Both baseline one-pixel rates reproduced exactly. No learned parameters or ground-truth-informed gates are applied. The comparison measures two-frame image tracking before IMU prediction or backend optimization.",
        "",
    ]
    for r in results:
        c = r["changes"]
        ci = r["net_1px_bootstrap_95pct_pp"]
        lines.extend(
            [
                f"{r['label']}    {c['n']:,} eligible    {r['shared_three']:,} shared returns",
                "Method                       Returned    Within 1 px (all)       Shared median / mean / p90 (px)       Bad or missing (all)",
            ]
        )
        for key, label in METHODS.items():
            m = r["methods"][key]
            lines.append(
                f"{label:25} {m['returned']:8,}     {m['within']:7,} ({m['within_rate']:.2%})      {m['shared_median']:.3f} / {m['shared_mean']:.3f} / {m['shared_p90']:.3f}                 {m['bad_or_missing']:.2%}"
            )
        lines.extend(
            [
                f"MAC-VO initially outside 1 px, then within after LK: {c['fixed']:,}/{c['mac_outside']:,} ({c['fixed'] / c['mac_outside']:.2%}).",
                f"MAC-VO initially within 1 px, then outside or missing: {c['spoiled']:,}/{c['mac_within']:,} ({c['spoiled'] / c['mac_within']:.2%}). Of these, {c['spoiled_by_miss']:,} were missing.",
                f"Net change in endpoints within 1 px: {c['net']:+,}, {100 * c['net'] / c['n']:+.2f} percentage points. Paired 95% bootstrap interval [{ci[0]:+.2f}, {ci[1]:+.2f}] points from 5,000 cluster resamples (KITTI by scene, Sintel by scene-name family).",
                f"Where refinement returned an endpoint, {c['closer']:,} ({c['closer'] / c['hybrid_returned']:.2%}) moved closer, {c['farther']:,} moved farther, and {c['unchanged']:,} had identical error. This counts any change in pixel error, including changes within the 1 px tolerance.",
                "",
            ]
        )
    lines.extend(
        [
            "tracks.parquet stores each eligible point and all three predicted displacements, return flags, reference flow and endpoint errors. metrics.json includes per-scene counts. run.py followed by report.py reproduces the comparison."
        ]
    )
    (OUT / "RESULTS.txt").write_text("\n".join(lines) + "\n")
    figure(results)
    print("\n".join(lines[6:-1]))


if __name__ == "__main__":
    main()
