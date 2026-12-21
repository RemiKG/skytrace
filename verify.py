"""Evaluate the frozen model on every scheduled held-out station-time. No fitting."""

import argparse
import csv
import gzip
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from features import compact_features, prepare
from fit import SEED, Batches, digest, outputs, ridge_input
from sky_model import HOURS, Forecaster, load_net
from small import decode_weights, predict_loaded


def cpu_brand():
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def clock_timing(fn, runs):
    for _ in range(5):
        fn()
    elapsed = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        fn()
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "median_ms": float(np.median(elapsed)),
        "p95_ms": float(np.quantile(elapsed, 0.95)),
        "runs": runs,
    }


def scores(actual, estimate):
    err = estimate - actual
    if len(err) == 0:
        return {"mae": None, "rmse": None, "bias": None, "p90_abs_error": None}
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(err.mean()),
        "p90_abs_error": float(np.quantile(np.abs(err), 0.9)),
    }


def paired_interval(err, weeks):
    # One shared draw per UTC calendar week across all sites.
    if len(err) == 0:
        return [None, None]
    unique, idx = np.unique(weeks, return_inverse=True)
    total = np.bincount(idx, weights=err)
    count = np.bincount(idx)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(unique), size=(4000, len(unique)))
    boot = total[draws].sum(1) / count[draws].sum(1)
    return np.quantile(boot, [0.025, 0.975]).tolist()


def save_csv(path, rows, fields=None):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    k: (
                        ""
                        if isinstance(v, (float, np.floating)) and not np.isfinite(v)
                        else v
                    )
                    for k, v in r.items()
                }
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--text", type=Path)
    args = parser.parse_args()
    d = args.artifacts
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((d / "freeze.json").read_text())
    if any(digest(d / name) != want for name, want in frozen["files"].items()):
        raise ValueError("Frozen model files differ from manifest")
    torch.set_num_threads(1)
    test = Batches(
        args.data / "test.npz", "cpu", args.text / "test.npz" if args.text else None
    )
    meta = test.meta
    y = meta["y"]
    nbm = meta["nbm"]
    station = meta["station"].astype(str)
    issue = meta["issue"]
    if len(set(zip(station, issue))) != test.n:
        raise ValueError("Duplicate station/issue")
    for split in ["train", "dev"]:
        with np.load(args.data / (split + ".npz")) as source:
            if (
                set(source["station"]) & set(station)
                or source["issue"].max() >= issue.min()
            ):
                raise ValueError(
                    "Spatial/temporal overlap between train/dev and final test"
                )
    forecast = Forecaster(d)
    meta_args = [meta[k] for k in ("issue", "lat", "lon", "persistence")]
    with np.load(args.data / "test.npz") as raw:
        x, xy = raw["x"], raw["xy"]
        source_time = {k: raw[k] for k in ("nbm_run", "nbm_posted") if k in raw}
        if "clocks" in raw:
            clocks = raw["clocks"][:, 0, -1]
            source_time["target_observed_epoch"] = clocks[:, 0]
            source_time["target_received_epoch"] = clocks[:, 1]
    data_args = [x, xy, *meta_args]
    chunks = []
    for start in range(0, test.n, 256):
        sl = slice(start, start + 256)
        chunks.append(
            forecast.predict(
                *[a[sl] for a in data_args],
                nbm=nbm[sl],
                text=None if test.text is None else test.text[sl],
            )
        )
    f = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    pred = {
        "obs": f["obs_c"],
        "corrected": f["corrected_c"],
        "nbm": nbm,
        "persistence": np.broadcast_to(meta["persistence"][:, None], y.shape),
    }
    q, _ = outputs(
        forecast.residual, test, "fusion" if forecast.with_text else "residual"
    )
    pred["unshrunk_correction"] = q[:, :, 1]
    risk_logits = {}
    for method, file, mode, local in [
        ("local", "local.npz", "weather", True),
        ("no_mask", "no_mask.npz", "weather", False),
        ("sensor_correction", "residual.npz", "residual", False),
    ]:
        q, z = outputs(load_net(d / file), test, mode, local=local)
        pred[method] = q[:, :, 1]
        if method == "sensor_correction":
            risk_logits[method] = (z, "sensor_platt")
            pred[method] = nbm + (pred[method] - nbm) * np.asarray(
                forecast.cal["sensor_amplitude"]
            )
    if forecast.with_text:
        null, z = outputs(load_net(d / "null_text.npz", True), test, "residual")
        pred["null_text"] = nbm + (null[:, :, 1] - nbm) * np.asarray(
            forecast.cal["null_amplitude"]
        )
        risk_logits["null_text"] = (z, "null_platt")
        shuffled, z = outputs(forecast.residual, test, "fusion", shuffle=True)
        pred["shuffled_text"] = nbm + (shuffled[:, :, 1] - nbm) * np.asarray(
            forecast.cal["amplitude"]
        )
        risk_logits["shuffled_text"] = (z, "bust_platt")
    valid_p = np.isfinite(meta["persistence"])
    with np.load(d / "ridge.npz") as weights:
        for name, method, base in [
            ("obs", "ridge", meta["persistence"][:, None]),
            ("residual", "ridge_correction", nbm),
        ]:
            feature = ridge_input(test, name == "residual")
            w = weights[name]
            pred[method] = feature @ w[:-1] + w[-1] + base
    with np.load(d / "student.npz") as raw:
        weights = {k: raw[k] for k in raw.files}
    pred["student"] = predict_loaded(test.features, meta["persistence"], weights)
    with np.load(d / "student-int8.npz") as packed:
        packed_weights = decode_weights(packed)
    pred["student_int8"] = predict_loaded(
        test.features, meta["persistence"], packed_weights
    )
    lamp_path = args.data / "test_lamp.csv"
    if lamp_path.is_file():
        lamp = {}
        with lamp_path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = (row["station"], int(row["issue"]))
                if key in lamp or int(row["nominal_run"]) >= key[1]:
                    raise ValueError("LAMP duplicate or run at/after decision")
                lamp[key] = [
                    float(row["lamp_" + str(h)]) if row["lamp_" + str(h)] else np.nan
                    for h in HOURS
                ]
        pred["lamp"] = np.asarray(
            [lamp.get((s, int(t)), [np.nan] * 3) for s, t in zip(station, issue)],
            np.float32,
        )
    for k, values in pred.items():
        if k not in ["nbm", "lamp", "persistence"]:
            pred[k] = np.where(valid_p[:, None], values, np.nan)
    month = issue.astype("datetime64[s]").astype("datetime64[M]").astype(int) % 12 + 1
    season = np.asarray(["winter", "spring", "summer", "autumn"])[(month % 12) // 3]
    week = (issue + 3 * 86400) // 604800
    dims = [("all", "all", np.ones(test.n, bool))]
    dims += [("airport", s, station == s) for s in sorted(set(station))]
    dims += [
        ("season", s, season == s) for s in ["winter", "spring", "summer", "autumn"]
    ]
    dims += [
        ("airport_season", s + "_" + a, (station == s) & (season == a))
        for s in sorted(set(station))
        for a in ["winter", "spring", "summer", "autumn"]
    ]
    dims += [("issue_utc", str(h), ((issue // 3600) % 24) == h) for h in [0, 6, 12, 18]]
    # Prespecified case definition using only inputs at the forecast issue.
    # This identifies upstream gradients, not a meteorologist-confirmed front.
    local_change = x[:, 0, -1, 0] - x[:, 0, -2, 0]
    wind = x[:, 0, -1, 2:4]
    wind_speed = np.linalg.norm(wind, axis=1)
    aligned = (xy[:, 1:, :] * wind[:, None, :]).sum(-1) < 0
    contrast = np.abs(x[:, 1:, -1, 0] - x[:, 0, -1, 0, None])
    quiet = (np.abs(local_change) <= 0.5) & np.isfinite(local_change)
    upstream = quiet & (wind_speed >= 1) & ((contrast >= 3) & aligned).any(axis=1)
    dims += [
        ("upstream", "quiet_target_with_upwind_gradient", upstream),
        ("upstream", "all_other_issues", ~upstream),
    ]
    metrics = []
    uncertainty = []
    reliability = []
    pairs = []
    coverage = []
    risk = []
    top = {}
    cal = forecast.cal
    risk_logits["disagreement"] = (np.abs(pred["obs"] - nbm), "disagreement_platt")
    risk_values = {}
    keep_clock = valid_p[:, None] & np.isfinite(nbm)
    for key, (values, params) in risk_logits.items():
        a, b = np.asarray(cal[params]).T
        name = "sensor" if key == "sensor_correction" else key
        risk_values[name + "_bust_probability"] = np.where(
            keep_clock, expit(values * a + b), np.nan
        )
    risk_values["climatology_bust_probability"] = np.where(
        keep_clock, np.asarray(cal["bust_reference"]), np.nan
    )
    for j, h in enumerate(HOURS):
        common = (
            np.isfinite(y[:, j])
            & np.isfinite(nbm[:, j])
            & np.isfinite(pred["corrected"][:, j])
            & np.isfinite(pred["obs"][:, j])
        )
        eligible = common.sum()
        coverage.append(
            {
                "horizon": h,
                "scheduled": test.n,
                "truth": int(np.isfinite(y[:, j]).sum()),
                "nbm": int(np.isfinite(nbm[:, j]).sum()),
                "sensor_forecasts": int(np.isfinite(pred["obs"][:, j]).sum()),
                "common": int(eligible),
            }
        )
        top[str(h)] = {"matched": int(eligible)}
        extreme = (
            np.abs(y[:, j] - meta["persistence"]) >= frozen["extreme_thresholds_c"][j]
        )
        for group, value, selected in dims + [
            ("large_observed_change", "all", extreme)
        ]:
            for method, a in pred.items():
                keep = selected & common & np.isfinite(a[:, j])
                scores1 = scores(y[keep, j], a[keep, j])
                metrics.append(
                    dict(
                        horizon=h,
                        group=group,
                        value=value,
                        method=method,
                        scheduled=int(selected.sum()),
                        matched=int(keep.sum()),
                        **scores1,
                    )
                )
                if group == "all":
                    top[str(h)][method] = scores1["mae"]
        for a, b in (
            [
                ("obs", "nbm"),
                ("obs", "ridge"),
                ("obs", "local"),
                ("obs", "no_mask"),
                ("corrected", "nbm"),
                ("corrected", "sensor_correction"),
                ("corrected", "ridge_correction"),
                ("student", "obs"),
                ("student_int8", "student"),
            ]
            + (
                [("corrected", "shuffled_text"), ("corrected", "null_text")]
                if "shuffled_text" in pred
                else []
            )
            + (
                [("corrected", "lamp"), ("obs", "lamp"), ("nbm", "lamp")]
                if "lamp" in pred
                else []
            )
        ):
            ok = common & np.isfinite(pred[a][:, j]) & np.isfinite(pred[b][:, j])
            diff = np.abs(pred[b][ok, j] - y[ok, j]) - np.abs(pred[a][ok, j] - y[ok, j])
            lo, hi = paired_interval(diff, week[ok])
            pairs.append(
                {
                    "horizon": h,
                    "method": a,
                    "reference": b,
                    "n": len(diff),
                    "mae_gain": float(diff.mean()) if len(diff) else None,
                    "lower95": lo,
                    "upper95": hi,
                }
            )
        for a in ["obs", "corrected", "nbm"]:
            mid = pred[a][common, j]
            radius = cal["raw_nbm_radius"][j]
            lo = mid - radius if a == "nbm" else f[a + "_lo"][common, j]
            hi = mid + radius if a == "nbm" else f[a + "_hi"][common, j]
            actual = y[common, j]
            err = actual[:, None] - np.stack([lo, mid, hi], axis=1)
            quant = np.array([0.1, 0.5, 0.9])
            loss = (
                np.maximum(err * quant, err * (quant - 1)).mean()
                if len(actual)
                else np.nan
            )
            uncertainty.append(
                {
                    "horizon": h,
                    "method": a,
                    "n": int(common.sum()),
                    "mean_pinball": float(loss),
                    "coverage80": float(np.mean((actual >= lo) & (actual <= hi))),
                    "width80_c": float(np.mean(hi - lo)),
                }
            )
        if common.any():
            event = np.abs(nbm[common, j] - y[common, j]) >= 2
            prob = f["bust_probability"][common, j]
            risks = {
                "corrected": prob,
                "climatology": np.full(len(prob), cal["bust_reference"][j]),
            }
            for key, (inlog, params) in risk_logits.items():
                a, b = cal[params][j]
                risks[key] = expit(inlog[common, j] * a + b)
            for key, p in risks.items():
                err = (p - event) ** 2
                gain = err - (prob - event) ** 2
                lo, hi = paired_interval(gain, week[common])
                risk.append(
                    {
                        "horizon": h,
                        "reference": key,
                        "count": len(p),
                        "brier": float(err.mean()),
                        "fusion_brier_gain": float(gain.mean()),
                        "lower95": lo,
                        "upper95": hi,
                    }
                )
            bs = np.mean((prob - event) ** 2)
            ref = np.mean((cal["bust_reference"][j] - event) ** 2)
            top[str(h)].update(
                bust_brier=float(bs),
                reference_brier=float(ref),
                bust_rate=float(event.mean()),
                bust_brier_skill=float(1 - bs / ref) if ref else None,
            )
            alerted = prob >= cal["high_risk_cutoff"][j]
            if alerted.any():
                top[str(h)].update(
                    high_risk_cutoff=cal["high_risk_cutoff"][j],
                    high_risk_count=int(alerted.sum()),
                    high_risk_event_rate=float(event[alerted].mean()),
                    high_risk_recall=float(event[alerted].sum() / max(1, event.sum())),
                )
            for lower in np.arange(10) / 10:
                ok = (prob >= lower) & (
                    (prob < lower + 0.1) if lower < 0.9 else (prob <= 1)
                )
                reliability.append(
                    {
                        "horizon": h,
                        "bin_start": lower,
                        "count": int(ok.sum()),
                        "mean_probability": float(prob[ok].mean())
                        if ok.any()
                        else None,
                        "observed_frequency": float(event[ok].mean())
                        if ok.any()
                        else None,
                    }
                )
    rows = []
    for i in range(test.n):
        for j, h in enumerate(HOURS):
            row = {
                "station": station[i],
                "issue": int(issue[i]),
                "horizon": h,
                "truth_c": y[i, j],
            }
            row.update({k + "_c": v[i, j] for k, v in pred.items()})
            row.update(
                {k: int(v[i]) if v[i] > 0 else "" for k, v in source_time.items()}
            )
            row.update(
                {k: v[i, j] for k, v in f.items() if k not in ("obs_c", "corrected_c")}
            )
            row.update({k: v[i, j] for k, v in risk_values.items()})
            rows.append(row)
    save_csv(out / "predictions.csv.gz", rows)
    for name, table in [
        ("metrics", metrics),
        ("paired_intervals", pairs),
        ("uncertainty", uncertainty),
        ("reliability", reliability),
        ("coverage", coverage),
        ("risk", risk),
    ]:
        save_csv(out / (name + ".csv"), table)
    i = int(np.flatnonzero(valid_p)[0])
    sl = slice(i, i + 1)
    args1 = [a[sl] for a in data_args]

    def small_end_to_end():
        inputs = prepare(*args1)
        return predict_loaded(compact_features(*inputs), args1[-1], weights)

    def full_end_to_end():
        return forecast.predict(
            *args1, nbm=nbm[sl], text=None if test.text is None else test.text[sl]
        )

    timing = {
        "cpu": cpu_brand(),
        "threads": 1,
        "scope": "warm batch=1; starts at assembled report arrays; text embeddings already available; excludes downloads and tokenization",
        "full_pipeline": clock_timing(full_end_to_end, 150),
        "student_pipeline": clock_timing(small_end_to_end, 500),
        "student_dense_only": clock_timing(
            lambda: predict_loaded(test.features[sl], args1[-1], weights), 500
        ),
        "weights_bytes": {p.name: p.stat().st_size for p in sorted(d.glob("*.npz"))},
    }
    summary = {
        "results": top,
        "performance": timing,
        "holdout_sha256": digest(args.data / "test.npz"),
        "freeze_sha256": digest(d / "freeze.json"),
        "text_examples": int(np.isfinite(test.text).any(axis=(1, 2)).sum())
        if test.text is not None
        else 0,
        "cases": test.n,
        "airports": sorted(set(station.tolist())),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
