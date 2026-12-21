"""Train on train.npz, select on alternating development weeks, calibrate on the others."""

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from features import compact_features, prepare
from sky_model import Network, load_net, save_net, unpack

SEED = 19103
QUANTILES = (0.1, 0.5, 0.9)


def aligned_text(data, path):
    if path is None or not path.exists():
        return None
    with np.load(path) as z:
        issues = z["issue"]
        if issues.dtype.kind not in "ui":
            issues = np.asarray(
                [
                    np.datetime64(str(x).removesuffix("Z"), "s").astype("int64")
                    for x in issues
                ]
            )
        lookup = {
            (str(s), int(t)): i for i, (s, t) in enumerate(zip(z["station"], issues))
        }
        if len(lookup) != len(issues):
            raise ValueError("Duplicate text keys")
        idx = np.array(
            [
                lookup.get((str(s), int(t)), -1)
                for s, t in zip(data["station"], data["issue"])
            ]
        )
        emb = z["emb"].astype("float32")
        if "index" in z:
            refs = z["index"][np.maximum(0, idx)]
            out = (
                emb[np.maximum(0, refs)]
                if len(emb)
                else np.full((*refs.shape, 384), np.nan, "float32")
            )
            out[refs < 0] = np.nan
        else:
            out = emb[np.maximum(0, idx)]
        out[idx < 0] = np.nan
        return out


class Batches:
    def __init__(self, data, device, text_path=None):
        with np.load(data) as raw:
            self.meta = {
                k: raw[k]
                for k in ("issue", "station", "lat", "lon", "persistence", "y", "nbm")
            }
            tok, pos, glob = prepare(
                raw["x"],
                raw["xy"],
                *[raw[k] for k in ("issue", "lat", "lon", "persistence")],
            )
        self.features = compact_features(tok, pos, glob)
        self.n = len(tok)
        p = self.meta["persistence"].reshape(-1, 1)
        arrays = (tok, pos, glob, self.meta["nbm"] - p, self.meta["y"] - p)
        self.arr = [torch.tensor(a, dtype=torch.float32, device=device) for a in arrays]
        # Index text only for examples in a batch. A full-year embedding table
        # may exceed GPU memory even when weather tensors fit comfortably.
        self.text = aligned_text(self.meta, text_path)
        self.device = device

    def get(self, ids, text=False, textids=None):
        tx = None
        if text and self.text is not None:
            tx = torch.as_tensor(
                self.text[ids if textids is None else textids], device=self.device
            )
        return (*[a[ids] for a in self.arr], tx)


def finite_loss(loss, mask):
    return torch.where(mask, loss, torch.zeros_like(loss)).sum() / mask.sum().clamp_min(
        1
    )


def quantile_loss(raw, target):
    valid = torch.isfinite(target)
    err = torch.nan_to_num(target)[:, :, None] - unpack(raw)
    q = target.new_tensor(QUANTILES)
    loss = torch.maximum(q * err, (q - 1) * err)
    return finite_loss(loss.mean(-1), valid)


def supervised_loss(net, batch, mode):
    t, pos, glob, g, y, text = batch
    if mode == "local":
        t = t.clone()
        t[:, 4:] = 0
    obs, corr = net(t, pos, glob, g, text)
    if mode in ("weather", "local", "no_mask"):
        return quantile_loss(obs, y)
    residual = y - g
    valid = torch.isfinite(residual)
    event = torch.nan_to_num(residual).abs().ge(2).float()
    bce = F.binary_cross_entropy_with_logits(corr[:, :, 3], event, reduction="none")
    return quantile_loss(corr, residual) + 0.25 * finite_loss(bce, valid)


def iterate(ids, batch=256):
    for start in range(0, len(ids), batch):
        yield ids[start : start + batch]


def fit_phase(net, tr, dev, select, epochs, mode, log):
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.001 if mode != "weather" else 0.0015, weight_decay=0.015
    )
    best = float("inf")
    best_state = copy.deepcopy(net.state_dict())
    for epoch in range(epochs):
        net.train()
        losses = []
        for ids in iterate(np.random.permutation(tr.n)):
            b = tr.get(ids, text=mode == "fusion")
            if mode == "mask":
                tok, pos, glob = b[:3]
                mask = (torch.rand_like(tok[:, :, :1]) < 0.22) & tok[:, :, 8:9].bool()
                # Hide every sensor on selected station-time tokens.
                z = net.encode(tok.masked_fill(mask, 0), pos, glob)
                rec = net.reconstruct(z[:, 1:])
                per = F.smooth_l1_loss(rec, tok[:, :, :8], reduction="none")
                loss = finite_loss(per, mask & tok[:, :, 8:].bool())
            else:
                loss = supervised_loss(net, b, mode)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            losses.append(loss.detach())
        net.eval()
        if mode == "mask":
            val = float(torch.stack(losses).mean())
        else:
            with torch.no_grad():
                vals = [
                    (
                        len(ids),
                        supervised_loss(
                            net, dev.get(ids, text=mode == "fusion"), mode
                        ).item(),
                    )
                    for ids in iterate(select)
                ]
                val = sum(n * v for n, v in vals) / max(1, sum(n for n, v in vals))
        if val < best:
            best = val
            best_state = copy.deepcopy(net.state_dict())
        row = {
            "phase": mode,
            "epoch": epoch + 1,
            "train_loss": round(float(torch.stack(losses).mean()), 6),
            "dev_loss": round(val, 6),
        }
        print(row, flush=True)
        log.append(row)
    net.load_state_dict(best_state)
    return net.eval()


@torch.inference_mode()
def outputs(net, data, mode, shuffle=False, local=False):
    result = []
    logits = []
    rng = np.random.default_rng(SEED)
    textids = np.arange(data.n)
    if shuffle and data.text is not None:
        # A text control preserves airport, month and passage availability.
        month = (
            data.meta["issue"]
            .astype("datetime64[s]")
            .astype("datetime64[M]")
            .astype(int)
        )
        mask = np.isfinite(data.text).all(axis=-1)
        groups = {}
        for i, (site, m) in enumerate(zip(data.meta["station"], month)):
            groups.setdefault((str(site), int(m), tuple(mask[i])), []).append(i)
        for members in groups.values():
            textids[members] = rng.permutation(members)
    for ids in iterate(np.arange(data.n)):
        t, pos, glob, g, _, text = data.get(
            ids, text=mode == "fusion", textids=textids[ids]
        )
        if local:
            t = t.clone()
            t[:, 4:] = 0
        a, b = net(t, pos, glob, g, text)
        delta = unpack(a if mode == "weather" else b).cpu().numpy()
        base = (
            data.meta["persistence"][ids, None]
            if mode == "weather"
            else data.meta["nbm"][ids]
        )
        result.append(delta + base[:, :, None])
        logits.append(b[:, :, 3].cpu().numpy())
    return np.concatenate(result), np.concatenate(logits)


def fit_ridge(features, target, penalty=10.0):
    f = np.column_stack([features, np.ones(len(features))]).astype("float64")
    weights = []
    for j in range(target.shape[1]):
        good = np.isfinite(target[:, j])
        if not good.any():
            weights.append(np.zeros(f.shape[1]))
            continue
        xx = f[good]
        yy = target[good, j]
        reg = np.eye(f.shape[1]) * penalty
        reg[-1, -1] = 1e-6
        weights.append(np.linalg.solve(xx.T @ xx + reg, xx.T @ yy))
    return np.stack(weights, axis=1).astype("float32")


def ridge_input(data, residual):
    if residual:
        g = data.meta["nbm"] - data.meta["persistence"][:, None]
        return np.column_stack([data.features, np.nan_to_num(g) / 8, np.isfinite(g)])
    return data.features


def intervals(q, y):
    ans = []
    for i in range(3):
        err = np.maximum(q[:, i, 0] - y[:, i], y[:, i] - q[:, i, 2])
        valid = err[np.isfinite(err)]
        if len(valid) < 10:
            raise ValueError(f"Only {len(valid)} calibration cases for horizon {i}")
        level = min(1, math.ceil((len(valid) + 1) * 0.8) / len(valid))
        ans.append(float(max(0, np.quantile(valid, level, method="higher"))))
    return {"radius": ans}


def select_amplitude(q, meta, select):
    amplitude = []
    for j in range(3):
        median = q[:, j, 1]
        base = meta["nbm"][:, j]
        actual = meta["y"][:, j]
        ok = select & np.isfinite(median) & np.isfinite(base) & np.isfinite(actual)
        if not ok.any():
            raise ValueError("Missing residual selection cases")
        candidates = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        losses = [
            np.abs(base[ok] + k * (median[ok] - base[ok]) - actual[ok]).mean()
            for k in candidates
        ]
        amplitude.append(float(candidates[np.argmin(losses)]))
    return amplitude


def platt(logits, residual):
    params = []
    for i in range(3):
        ok = np.isfinite(residual[:, i]) & np.isfinite(logits[:, i])
        x = logits[ok, i].astype(float)
        y = (np.abs(residual[ok, i]) >= 2).astype(float)

        def cost(w, x=x, y=y):
            a = x * w[0] + w[1]
            return (
                np.mean(np.logaddexp(0, a) - y * a)
                + 0.002 * (w[0] - 1) ** 2
                + 0.001 * w[1] ** 2
            )

        params.append(minimize(cost, [1.0, 0.0], bounds=[(0, 8), (-8, 8)]).x.tolist())
    return params


def distill(tr, teacher, device):
    f = torch.tensor(tr.features, device=device)
    y = torch.tensor(tr.meta["y"] - tr.meta["persistence"][:, None], device=device)
    soft = torch.tensor(teacher - tr.meta["persistence"][:, None], device=device)
    m = nn.Sequential(nn.Linear(f.shape[1], 24), nn.ReLU(), nn.Linear(24, 3)).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    for _ in range(18):
        for ids in iterate(np.random.permutation(len(f)), 512):
            pred = m(f[ids])
            hard = y[ids]
            target = soft[ids]
            loss = (
                finite_loss(
                    (pred - torch.nan_to_num(target)).abs(), torch.isfinite(target)
                )
                * 0.75
            )
            loss += (
                finite_loss((pred - torch.nan_to_num(hard)).abs(), torch.isfinite(hard))
                * 0.25
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return {
        "w1": m[0].weight.T.detach().cpu().numpy(),
        "b1": m[0].bias.detach().cpu().numpy(),
        "w2": m[2].weight.T.detach().cpu().numpy(),
        "b2": m[2].bias.detach().cpu().numpy(),
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--text", type=Path, help="Directory containing train.npz, dev.npz embeddings"
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument(
        "--resume-sensors",
        action="store_true",
        help="Reuse a completed sensor fit with identical data hashes and seed",
    )
    opt = parser.parse_args()
    torch.set_num_threads(2)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    start = time.perf_counter()
    device = opt.device
    out = opt.artifacts
    out.mkdir(parents=True, exist_ok=True)

    def load(split):
        return Batches(
            opt.data / (split + ".npz"),
            device,
            opt.text / (split + ".npz") if opt.text else None,
        )

    tr, dev = load("train"), load("dev")
    select = (dev.meta["issue"] // (7 * 86400)) % 2 == 0
    calib = ~select
    if not select.any() or not calib.any():
        raise ValueError(
            "Development requires distinct selection and calibration weeks"
        )
    sel = np.flatnonzero(select)
    prior_seconds = 0
    if opt.resume_sensors:
        previous = json.loads((out / "freeze.json").read_text())
        if (
            previous["train_sha256"] != digest(opt.data / "train.npz")
            or previous["dev_sha256"] != digest(opt.data / "dev.npz")
            or previous["seed"] != SEED
        ):
            raise ValueError("Resume data or seed mismatch")
        for name, expected in previous["files"].items():
            if digest(out / name) != expected:
                raise ValueError("Resume artifact changed: " + name)
        (out / "sensor_calibration.json").write_bytes(
            (out / "calibration.json").read_bytes()
        )
        log = previous["epochs"]
        prior_seconds = previous["wall_seconds"]
        m = load_net(out / "weather.npz").to(device)
        model = load_net(out / "residual.npz").to(device)
    else:
        log = []
        m = Network().to(device)
        fit_phase(m, tr, dev, sel, 3, "mask", log)
        initial = copy.deepcopy(m.state_dict())
        fit_phase(m, tr, dev, sel, opt.epochs, "weather", log)
        save_net(m, out / "weather.npz")
        # Refit two ablations with the same development-selection rule.
        for phase in ("no_mask", "local"):
            comparison = Network().to(device)
            if phase == "local":
                comparison.load_state_dict(initial)
            fit_phase(comparison, tr, dev, sel, opt.epochs, phase, log)
            save_net(comparison, out / (phase + ".npz"))
        teacher = outputs(m, tr, "weather")[0][:, :, 1]
        stu = distill(tr, teacher, device)
        np.savez_compressed(out / "student.npz", **stu)
        packed = dict(stu)
        for index in ["1", "2"]:
            w = stu["w" + index]
            scale = np.maximum(np.max(np.abs(w), axis=0), 1.0e-8) / 127
            packed["w" + index] = np.rint(w / scale).clip(-127, 127).astype(np.int8)
            packed["s" + index] = scale.astype(np.float32)
        np.savez_compressed(out / "student-int8.npz", **packed)
        weights = {}
        for name, base in [
            ("obs", tr.meta["persistence"][:, None]),
            ("residual", tr.meta["nbm"]),
        ]:
            weights[name] = fit_ridge(
                ridge_input(tr, name == "residual"), tr.meta["y"] - base
            )
        np.savez_compressed(out / "ridge.npz", **weights)
        model = copy.deepcopy(m)
        fit_phase(model, tr, dev, sel, opt.epochs, "residual", log)
        save_net(model, out / "residual.npz")
    obsq = outputs(m, dev, "weather")[0][calib]
    sensorq, sensorz = outputs(model, dev, "residual")
    mode = "residual"
    if opt.text:
        torch.manual_seed(SEED + 1)
        np.random.seed(SEED + 1)
        if tr.text is None or dev.text is None or not np.isfinite(tr.text).any():
            raise ValueError("No usable training discussion embeddings")
        df = Network(text=True).to(device)
        df.load_state_dict(model.state_dict(), strict=False)
        empty = copy.deepcopy(df)
        empty = fit_phase(empty, tr, dev, sel, opt.epochs, "null_text", log)
        save_net(empty, out / "null_text.npz")
        emptyq, emptyz = outputs(empty, dev, "residual")
        torch.manual_seed(SEED + 1)
        np.random.seed(SEED + 1)
        model = fit_phase(df, tr, dev, sel, opt.epochs, "fusion", log)
        mode = "fusion"
        save_net(model, out / "fusion.npz")
    corr, z = outputs(model, dev, mode)
    # Choose conservative amplitude on selection weeks, leaving interval and
    # probability calibration weeks untouched.
    amplitude = select_amplitude(corr, dev.meta, select)
    shift = (np.asarray(amplitude) - 1) * (corr[:, :, 1] - dev.meta["nbm"])
    corr = corr + shift[:, :, None]
    y = dev.meta["y"][calib]
    forecast = dev.meta["nbm"][calib]
    cal = {
        "amplitude": amplitude,
        "sensor_amplitude": select_amplitude(sensorq, dev.meta, select),
        "obs": intervals(obsq, y),
        "corrected": intervals(corr[calib], y),
        "bust_platt": platt(z[calib], y - forecast),
        "sensor_platt": platt(sensorz[calib], y - forecast),
        "disagreement_platt": platt(np.abs(obsq[:, :, 1] - forecast), y - forecast),
        "bust_reference": [],
        "raw_nbm_radius": [],
    }
    if opt.text:
        cal["null_platt"] = platt(emptyz[calib], y - forecast)
        cal["null_amplitude"] = select_amplitude(emptyq, dev.meta, select)
    a, b = np.asarray(cal["bust_platt"]).T
    pdev = np.where(np.isfinite(y - forecast), expit(z[calib] * a + b), np.nan)
    cal["high_risk_cutoff"] = np.nanquantile(pdev, 0.9, axis=0).tolist()
    for j in range(3):
        err = (y - forecast)[:, j]
        ok = np.isfinite(err)
        cal["bust_reference"].append(float(np.mean(np.abs(err[ok]) >= 2)))
        cal["raw_nbm_radius"].append(
            float(np.quantile(np.abs(err[ok]), 0.8, method="higher"))
        )
    (out / "calibration.json").write_text(json.dumps(cal, indent=2))
    manifest = {
        "seed": SEED,
        "train_examples": tr.n,
        "dev_examples": dev.n,
        "selection_examples": int(select.sum()),
        "calibration_examples": int(calib.sum()),
        "wall_seconds": time.perf_counter() - start + prior_seconds,
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated())
        if device == "cuda"
        else None,
        "epochs": log,
        "train_sha256": digest(opt.data / "train.npz"),
        "dev_sha256": digest(opt.data / "dev.npz"),
        "parameter_count": sum(p.numel() for p in m.parameters()),
        "torch": torch.__version__,
        "extreme_thresholds_c": np.nanquantile(
            np.abs(dev.meta["y"][calib] - dev.meta["persistence"][calib, None]),
            0.9,
            axis=0,
        ).tolist(),
        "files": {
            p.name: digest(p)
            for p in sorted(out.iterdir())
            if p.suffix == ".npz" or p.name == "calibration.json"
        },
    }
    if opt.text:
        manifest["text_sha256"] = {
            s: digest(opt.text / (s + ".npz")) for s in ("train", "dev")
        }
    if opt.resume_sensors:
        manifest["parent_sensor_freeze_sha256"] = digest(out / "freeze.json")
        (out / "sensor_freeze.json").write_bytes((out / "freeze.json").read_bytes())
    src = Path(__file__).resolve().parent
    manifest["release_source_sha256"] = {
        name: digest(src / name)
        for name in ("fit.py", "sky_model.py", "features.py", "PROTOCOL.md")
    }
    (out / "freeze.json").write_text(json.dumps(manifest, indent=2))
    print("Frozen", out, flush=True)


if __name__ == "__main__":
    main()
