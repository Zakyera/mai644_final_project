"""Fine-tune the final Twins block and the existing stationarity head on Sintel."""

import copy
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from stationarity import BASE, INPUTS, ROOT, feature_components, inputs, model

# stationarity adds the motion module directory to the search path.
from labels import DATA
from readers import decode

BLOCK = "0.svt.blocks.1.1"
EPOCHS = 4
SEED = 731211
SHAPE = (436, 1024)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def members(report, split):
    families = report[split]["families"]
    return [
        p.stem
        for p in sorted((ROOT / "features").glob("*.npz"))
        if p.stem.split("_")[0] in families
    ]


def dataset(scenes):
    pairs = []
    for scene in scenes:
        labels = pd.read_parquet(BASE / "labels" / (scene + ".parquet")).set_index("row")
        with np.load(ROOT / "features" / (scene + ".npz")) as z:
            d = labels.loc[z["row"]]
            assert np.array_equal(d.pair, z["pair"])
            src = d[["sx", "sy"]].to_numpy(dtype="float32")
            lbl = z["y"].astype("float32")
            for n in np.unique(z["pair"]):
                mask = z["pair"] == n
                pairs.append((scene, int(n), src[mask], lbl[mask], d.lk_epe.to_numpy()[mask]))
    return pairs


@torch.no_grad()
def cache_prefix(encoder, pairs):
    # These are activations *before* the trainable block; they are fixed throughout training.
    block = encoder.get_submodule(BLOCK)
    cache = {}
    captured = []

    def capture(mod, args):
        captured.append((args[0].detach().cpu(), tuple(args[1])))

    hook = block.register_forward_pre_hook(capture)
    keys = sorted({(s, n + j) for s, n, *_ in pairs for j in (0, 1)})
    try:
        with zipfile.ZipFile(DATA / "MPI-Sintel-training_images.zip") as archive:
            for k, (s, n) in enumerate(keys):
                gray = decode(archive.read(f"training/final/{s}/frame_{n:04d}.png"))
                ref = model.encode(encoder, gray)
                x, size = captured.pop()
                assert not captured
                cache[s, n] = x
                if k == 0:
                    tmp = suffix(block, encoder[1], x.cuda(), size)
                    assert torch.equal(tmp, ref)
                    captured.pop()  # The verification forward also invokes the hook.
    finally:
        hook.remove()
    return cache, size


def suffix(block, projector, tokens, size):
    y = block(tokens, size)
    y = y.reshape(len(y), *size, -1).permute(0, 3, 1, 2).contiguous()
    return projector(y).float()


def cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def rate(pred, y, threshold):
    return dict(
        static_n=int(y.sum()),
        moving_n=int((~y).sum()),
        static_kept=int((pred[y] >= threshold).sum()),
        moving_caught=int((pred[~y] < threshold).sum()),
        retention=float((pred[y] >= threshold).mean()),
        recall=float((pred[~y] < threshold).mean()),
    )


def calibration(pred, y):
    # Match the previously deployed calibration protocol (retain at least 95% of static examples).
    return min(0.5, float(np.quantile(pred[y], 0.05, method="lower")))


@torch.inference_mode()
def score(pairs, cache, size, encoder, head, ck):
    # Exact replay precision and one-image forward shape for deployment.
    block = encoder.get_submodule(BLOCK)
    head = copy.deepcopy(head).cpu().eval()
    pred = []
    prev = None
    f1 = None
    table = []
    for scene, n, src, y, epe in pairs:
        f0 = f1 if prev == (scene, n) else suffix(block, encoder[1], cache[scene, n].cuda(), size)
        f1 = suffix(block, encoder[1], cache[scene, n + 1].cuda(), size)
        prev = (scene, n + 1)
        features = inputs(f0, f1, src, SHAPE)
        x = model.normalise(features, ck["mean"].numpy(), ck["scale"].numpy())
        pred.append(head(torch.from_numpy(x))[:, 0].sigmoid().numpy())
        table.append(pd.DataFrame(dict(scene=scene, pair=n, static=y.astype(bool), lk_epe=epe)))
    df = pd.concat(table, ignore_index=True)
    df["score"] = np.concatenate(pred)
    return df


def main(head_only=False):
    dest = OUT / "head_only_control" if head_only else OUT
    dest.mkdir(exist_ok=True)
    report = json.loads((ROOT / "training.json").read_text())
    ck = torch.load(ROOT / "stationarity.pt", map_location="cpu", weights_only=True)
    assert sha(ROOT / "stationarity.pt") == report["checkpoint_sha256"]
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    gen = np.random.default_rng(SEED)
    encoder = model.get_encoder()
    assert encoder[0].svt.blocks[-1][-1] is encoder.get_submodule(BLOCK)
    train = dataset(members(report, "train"))
    cal = dataset(members(report, "calibration"))
    cache, size = cache_prefix(encoder, train + cal)
    block = copy.deepcopy(encoder.get_submodule(BLOCK)).float().requires_grad_(not head_only)
    initial = cpu_state(block)
    head = model.head(len(INPUTS)).cuda()
    head.load_state_dict(ck["state_dict"])
    opt = torch.optim.AdamW(
        [dict(params=block.parameters(), lr=1e-5), dict(params=head.parameters(), lr=1e-4)],
        weight_decay=0.002,
    )
    mean = ck["mean"].cuda()
    scale = ck["scale"].cuda()
    scaler = torch.amp.GradScaler("cuda", init_scale=64.0)
    hist = []
    best = -1.0
    best_state = None
    for epoch in range(1, EPOCHS + 1):
        order = gen.permutation(len(train))
        total = 0.0
        head.train()
        for start in range(0, len(order), 4):
            group = order[start : start + 4]
            count = sum(len(train[j][3]) for j in group)
            opt.zero_grad(set_to_none=True)
            for idx in group:
                scene, n, src, y, _ = train[idx]
                a = torch.cat([cache[scene, n], cache[scene, n + 1]]).cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    maps = suffix(block, encoder[1], a, size)
                desc, delta, bg = feature_components(maps[:1], maps[1:], src, SHAPE)
                relative = (
                    delta.double() - torch.as_tensor(bg, device="cuda", dtype=torch.float64)
                ).float()
                x = torch.cat([desc, delta / 8, relative / 8], dim=1)
                logits = head(((x - mean) / scale).clamp(-8, 8))[:, 0]
                loss = F.binary_cross_entropy_with_logits(
                    logits, torch.from_numpy(y).cuda(), reduction="sum"
                )
                assert torch.isfinite(loss)
                scaler.scale(loss / count).backward()
                total += float(loss.detach())
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(
                list(block.parameters()) + list(head.parameters()), 1.0
            )
            scaler.step(opt)
            scaler.update()
            if not torch.isfinite(norm) and scaler.get_scale() < 1:
                raise RuntimeError("Nonfinite gradient")
        encoder.get_submodule(BLOCK).load_state_dict(block.state_dict())
        val = score(cal, cache, size, encoder, head, ck)
        q = calibration(val.score.to_numpy(), val.static.to_numpy())
        stats = rate(val.score.to_numpy(), val.static.to_numpy(), q)
        stats.update(epoch=epoch, threshold=q, train_bce=total / sum(len(p[3]) for p in train))
        hist.append(stats)
        print("Calibration", stats, flush=True)
        if stats["recall"] > best:
            best = stats["recall"]
            best_state = dict(
                block=cpu_state(encoder.get_submodule(BLOCK)),
                head=cpu_state(head),
                epoch=epoch,
                threshold=q,
            )
    encoder.get_submodule(BLOCK).load_state_dict(best_state["block"])
    head.load_state_dict(best_state["head"])
    delta_sq = sum(
        (best_state["block"][k].float() - v).square().sum().item() for k, v in initial.items()
    )
    changed = sum(int((best_state["block"][k].float() != v).sum()) for k, v in initial.items())
    assert (delta_sq > 0 and changed > 0) if not head_only else (delta_sq == 0 and changed == 0)
    assert all(not p.requires_grad for p in encoder.parameters())
    sealed = dict(
        ck,
        state_dict=best_state["head"],
        block_state_dict=best_state["block"],
        block_name=BLOCK,
        keep_if_static_score_at_least=best_state["threshold"],
        selected_epoch=best_state["epoch"],
    )
    path = dest / "stationarity_last_block.pt"
    tmp = path.with_suffix(".partial")
    torch.save(sealed, tmp)
    tmp.replace(path)
    protocol = dict(
        seed=SEED,
        epochs=EPOCHS,
        block=BLOCK,
        head_only=head_only,
        parameters=sum(p.numel() for p in block.parameters()),
        changed_parameters_after_fp16=changed,
        block_update_l2=delta_sq**0.5,
        encoder_lr=1e-5,
        head_lr=1e-4,
        calibration_history=hist,
        cutoff=best_state["threshold"],
        selected_epoch=best_state["epoch"],
        checkpoint_sha256=sha(path),
        original_head_sha256=report["checkpoint_sha256"],
        train_scenes=members(report, "train"),
        calibration_scenes=members(report, "calibration"),
    )
    (dest / "training.json").write_text(json.dumps(protocol, indent=2, allow_nan=False))
    print("Checkpoint sealed", protocol["checkpoint_sha256"], flush=True)
    # Test data are opened only after checkpoint and deployment threshold are saved.
    test = dataset(members(report, "test"))
    frozen = model.get_encoder()
    head0 = model.head(len(INPUTS))
    head0.load_state_dict(ck["state_dict"])
    del cache
    cache, size = cache_prefix(frozen, test)
    frozen_scores = score(test, cache, size, frozen, head0, ck)
    tuned_scores = score(test, cache, size, encoder, head, ck)
    pd.testing.assert_frame_equal(
        frozen_scores.drop(columns="score"), tuned_scores.drop(columns="score")
    )
    df = frozen_scores.rename(columns={"score": "frozen"})
    df["tuned"] = tuned_scores.score
    df.to_parquet(dest / "heldout_scores.parquet", index=False)
    y = df.static.to_numpy()
    result = {}
    for label, mask in [("all", np.ones(len(df), bool)), ("correct_lk", df.lk_epe <= 1)]:
        sub = df[mask]
        yy = sub.static.to_numpy()
        methods = {}
        for name, cutoff in [
            ("frozen", ck["keep_if_static_score_at_least"]),
            ("tuned", best_state["threshold"]),
        ]:
            s = sub[name].to_numpy()
            # Threshold for a descriptive held-out ROC point; never used by native Kimera.
            target_kept = round(0.95 * int(yy.sum()))
            q = np.sort(s[yy])[int(yy.sum()) - target_kept]
            methods[name] = dict(
                deployment=rate(s, yy, cutoff),
                matched_95=rate(s, yy, q),
                matched_test_cutoff=float(q),
            )
        assert (
            methods["frozen"]["matched_95"]["static_kept"]
            == methods["tuned"]["matched_95"]["static_kept"]
        )
        result[label] = methods
    (dest / "sintel.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--head-only",
        action="store_true",
        help="Repeat the same four epochs with the encoder frozen.",
    )
    main(parser.parse_args().head_only)
