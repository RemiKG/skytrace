"""Matched frozen-encoder and last-layer LoRA experiment on NBM misses."""

import argparse
import copy
import csv
import gzip
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

from embed_discussions import bert_model, prepared
from text_encoder import ROOT, tokens

SEED = 70231
BATCH = 24
EPOCHS = 4
OUT = ROOT / "results"


class LowRank(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, 4, bias=False)
        self.up = nn.Linear(4, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + 2 * self.up(self.down(x))


class Probe(nn.Module):
    def __init__(self, layer, adapter):
        super().__init__()
        self.layer = copy.deepcopy(layer)
        self.layer.requires_grad_(False)
        self.head = nn.Linear(384, 2)
        if adapter:
            attn = self.layer.attention.self
            attn.query = LowRank(attn.query)
            attn.value = LowRank(attn.value)

    def forward(self, hidden, mask):
        extended = (1 - mask.float())[:, None, None, :] * -10000.0
        out = self.layer(hidden, attention_mask=extended)[0]
        mean = (out * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.head(F.normalize(mean, dim=-1))


def select(split, docs, witness, join):
    with np.load(ROOT / "data" / (split + ".npz")) as z:
        stations, issues = z["station"], z["issue"]
        y, nbm = z["y"][:, 2], z["nbm"][:, 2]
    rows = []
    counts = {
        "scheduled": len(issues),
        "in_date_window": 0,
        "with_nbm_and_truth": 0,
        "eligible": 0,
    }
    for i, (s, t) in enumerate(zip(stations, issues)):
        t = int(t)
        s = str(s)
        if split != "test" and datetime.fromtimestamp(t, timezone.utc).day != 8:
            continue
        counts["in_date_window"] += 1
        if not np.isfinite([y[i], nbm[i]]).all():
            continue
        counts["with_nbm_and_truth"] += 1
        doc = docs.get(join.get((s, t)))
        if not doc or not doc["parts"] or doc["epoch"] > t:
            continue
        proof = witness.get(doc["pid"])
        if split == "test" and (not proof or proof["posted"] > t):
            continue
        rows.append(
            dict(
                s=s,
                t=t,
                doc=doc["sha256"],
                p=doc["parts"][0],
                nbm=float(nbm[i]),
                y=float(y[i]),
                witness=(proof or {}).get("uri", ""),
                posted=(proof or {}).get("posted"),
            )
        )
    counts["eligible"] = len(rows)
    if split != "test" and len(rows) > 2048:
        subset = np.random.default_rng(SEED).choice(len(rows), size=2048, replace=False)
        rows = [rows[i] for i in sorted(subset)]
    counts["used"] = len(rows)
    return rows, counts


@torch.no_grad()
def prefix(model, texts, device):
    n = len(texts)
    hidden = torch.zeros(n, 64, 384, dtype=torch.float16)
    mask = torch.zeros(n, 64, dtype=torch.bool)
    for i in range(0, n, BATCH):
        part = texts[i : i + BATCH]
        tok = {k: torch.as_tensor(a, device=device) for k, a in tokens(part).items()}
        m = tok["attention_mask"]
        h = model.embeddings(
            input_ids=tok["input_ids"], token_type_ids=tok["token_type_ids"]
        )
        bias = (1 - m.float())[:, None, None, :] * -10000.0
        for layer in model.encoder.layer[:-1]:
            h = layer(h, attention_mask=bias)[0]
        hidden[i : i + len(part), : m.shape[1]] = h.cpu().half()
        mask[i : i + len(part), : m.shape[1]] = m.cpu().bool()
    return hidden, mask


def batch(ids, rows, cache, device):
    refs = [rows[i]["ref"] for i in ids]
    hidden, masks = cache
    return hidden[refs].float().to(device), masks[refs].to(device)


def fit(net, rows, cache, device):
    net.eval()  # no stochastic dropout in either arm
    adapter = [
        p
        for name, p in net.named_parameters()
        if p.requires_grad and not name.startswith("head.")
    ]
    params = [{"params": net.head.parameters(), "lr": 0.002}]
    if adapter:
        params.append({"params": adapter, "lr": 0.0005})
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    target = torch.tensor([r["y"] - r["nbm"] for r in rows], device=device)
    rng = np.random.default_rng(SEED)
    for epoch in range(EPOCHS):
        idx = rng.permutation(len(rows))
        for start in range(0, len(rows), BATCH):
            ids = idx[start : start + BATCH]
            pred = net(*batch(ids, rows, cache, device))
            y = target[ids]
            loss = F.smooth_l1_loss(pred[:, 0], y) + F.binary_cross_entropy_with_logits(
                pred[:, 1], y.abs().ge(2).float()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()


@torch.inference_mode()
def infer(net, rows, cache, device):
    return np.concatenate(
        [
            net(*batch(np.arange(i, min(i + BATCH, len(rows))), rows, cache, device))
            .cpu()
            .numpy()
            for i in range(0, len(rows), BATCH)
        ]
    )


def calibrate(logits, target):
    def fun(ab):
        z = ab[0] * logits + ab[1]
        return (np.logaddexp(0, z) - target * z).mean() + 1e-4 * (
            (ab[0] - 1) ** 2 + ab[1] ** 2
        )

    out = minimize(
        fun, np.array([1.0, 0.0]), method="L-BFGS-B", bounds=[(0, 15), (-10, 10)]
    )
    return out.x


def paired_ci(rows, diff):
    # Tie observations in the same Monday-start UTC calendar week, across all sites.
    week = np.array([(r["t"] // 86400 + 3) // 7 for r in rows])
    keys = np.unique(week)
    sums = np.array([diff[week == w].sum() for w in keys])
    size = np.array([(week == w).sum() for w in keys])
    picks = np.random.default_rng(SEED).integers(0, len(keys), size=(2000, len(keys)))
    return np.quantile(sums[picks].sum(1) / size[picks].sum(1), [0.025, 0.975]).tolist()


def main(device):
    start = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    OUT.mkdir(exist_ok=True)
    docs, witness, joins = prepared()
    join = {(r["station"], int(r["issue"])): r["sha256"] for r in joins}
    splits = {}
    coverage = {}
    for split in ["train", "dev", "test"]:
        splits[split], coverage[split] = select(split, docs, witness, join)
    if not all(len(v) > 2 for v in splits.values()):
        raise ValueError(f"Too few eligible cases {coverage}")
    texts = list(dict.fromkeys(r["p"] for rows in splits.values() for r in rows))
    ids = {s: i for i, s in enumerate(texts)}
    for rows in splits.values():
        for r in rows:
            r["ref"] = ids[r["p"]]
    model = bert_model(device)
    cache = prefix(model, texts, device)
    print("Prepared", coverage, len(texts), "unique text inputs", flush=True)
    last = model.encoder.layer[-1].cpu()
    del model
    by_arm = {}
    miss = {}
    loss = {}
    calibration = {}
    reliability = {}
    test = splits["test"]
    dev = splits["dev"]
    y = np.array([r["y"] - r["nbm"] for r in test])
    truth = np.abs(y) >= 2
    train_freq = np.mean([abs(r["y"] - r["nbm"]) >= 2 for r in splits["train"]])
    miss["nbm"] = np.abs(y)
    loss["nbm_climatology"] = (train_freq - truth) ** 2
    for arm in ["frozen", "lora"]:
        torch.manual_seed(SEED)
        net = Probe(last, arm == "lora").to(device)
        arm_start = time.perf_counter()
        fit(net, splits["train"], cache, device)
        dev_logits = infer(net, dev, cache, device)[:, 1].astype(np.float64)
        ab = calibrate(dev_logits, np.array([abs(r["y"] - r["nbm"]) >= 2 for r in dev]))
        pred = infer(net, test, cache, device)
        prob = expit(pred[:, 1] * ab[0] + ab[1])
        by_arm[arm] = (pred[:, 0], prob)
        miss[arm] = np.abs(pred[:, 0] - y)
        loss[arm] = (prob - truth) ** 2
        calibration[arm] = {
            "slope": ab[0],
            "intercept": ab[1],
            "train_eval_seconds": time.perf_counter() - arm_start,
            "trainable_parameters": sum(
                p.numel() for p in net.parameters() if p.requires_grad
            ),
        }
        reliability[arm] = []
        for lo in np.arange(0.0, 1.0, 0.1):
            take = (prob >= lo) & (prob < (lo + 0.1) if lo < 0.9 else prob <= 1)
            if take.any():
                reliability[arm].append(
                    dict(
                        lower=float(lo),
                        upper=min(1.0, float(lo + 0.1)),
                        n=int(take.sum()),
                        mean_probability=float(prob[take].mean()),
                        event_rate=float(truth[take].mean()),
                    )
                )
        state = {
            n: p.detach().cpu().numpy()
            for n, p in net.named_parameters()
            if p.requires_grad
        }
        np.savez_compressed(OUT / ("lora_" + arm + "_weights.npz"), **state)
        del net
    with gzip.open(OUT / "lora_cases.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "station",
                "issue",
                "verified_c",
                "nbm_c",
                "afd_sha256",
                "syndication_uri",
                "syndicated_epoch",
                "frozen_residual_c",
                "frozen_probability",
                "lora_residual_c",
                "lora_probability",
            ]
        )
        for i, r in enumerate(test):
            w.writerow(
                [
                    r["s"],
                    r["t"],
                    r["y"],
                    r["nbm"],
                    r["doc"],
                    r["witness"],
                    r["posted"],
                    *[a[i] for arm in ("frozen", "lora") for a in by_arm[arm]],
                ]
            )
    summary = {
        "coverage": coverage,
        "training_event_rate": float(train_freq),
        "test_event_rate": float(truth.mean()),
        "mae_c": {k: float(v.mean()) for k, v in miss.items()},
        "brier": {k: float(v.mean()) for k, v in loss.items()},
        "lora_minus_nbm_mae_ci95": paired_ci(test, miss["lora"] - miss["nbm"]),
        "frozen_minus_nbm_mae_ci95": paired_ci(test, miss["frozen"] - miss["nbm"]),
        "lora_minus_frozen_mae_ci95": paired_ci(test, miss["lora"] - miss["frozen"]),
        "lora_minus_frozen_brier_ci95": paired_ci(test, loss["lora"] - loss["frozen"]),
        "settings": dict(seed=SEED, batch=BATCH, epochs=EPOCHS, rank=4, alpha=8),
        "calibration": calibration,
        "reliability": reliability,
        "runtime": platform.platform(),
        "device": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "elapsed_seconds": time.perf_counter() - start,
    }
    (OUT / "lora_scores.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )
    print(
        json.dumps(
            {k: summary[k] for k in ("coverage", "mae_c", "brier", "elapsed_seconds")}
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(p.parse_args().device)
