"""Readable report generated from the released case-level evaluation."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def records(name):
    with (OUT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    return "—" if x in (None, "") else f"{float(x):.3f}"


def main():
    summary = json.loads((OUT / "summary.json").read_text())
    by = records("metrics.csv")
    rows = [
        "# Frozen holdout results",
        "",
        "Every value below comes from the 2025 held-out station panel. Temperature errors are in °C and lower is better. The archive contains every scheduled case. The primary comparison requires a thermometer reading, published NBM guidance, and an eligible model forecast. LAMP can have additional missing cases.",
        "",
        "| Horizon | Matched | Hold temperature | Ridge | Observation transformer | Student | NOAA NBM | Sensor correction | Discussion correction | NOAA LAMP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for h in ["1", "3", "6"]:
        s = summary["results"][h]
        rows += [
            "| "
            + " | ".join(
                [h + " h", str(s["matched"])]
                + [
                    num(s.get(k))
                    for k in [
                        "persistence",
                        "ridge",
                        "obs",
                        "student",
                        "nbm",
                        "sensor_correction",
                        "corrected",
                        "lamp",
                    ]
                ]
            )
            + " |"
        ]
    rows += [
        "",
        "## Every airport and season at six hours",
        "",
        "| Airport | Season | Matched | Observation transformer | Corrected NBM | Issued NBM |",
        "|---|---|---:|---:|---:|---:|",
    ]
    selected = {
        (r["value"], r["method"]): r
        for r in by
        if r["horizon"] == "6" and r["group"] == "airport_season"
    }
    for site in summary["airports"]:
        for season in ["winter", "spring", "summer", "autumn"]:
            key = site + "_" + season
            a, b, c = [selected[key, method] for method in ("obs", "corrected", "nbm")]
            rows += [
                "| "
                + " | ".join(
                    [
                        site,
                        season,
                        a["matched"],
                        num(a["mae"]),
                        num(b["mae"]),
                        num(c["mae"]),
                    ]
                )
                + " |"
            ]
    rows += [
        "",
        "## Paired effects at six hours",
        "",
        "Positive values indicate smaller model error relative to the named reference. Calendar weeks are resampled jointly across airports. Intervals describe sampling variability within this panel.",
        "",
        "| Model | Reference | Paired cases | MAE gain | 95% interval |",
        "|---|---|---:|---:|---|",
    ]
    for r in records("paired_intervals.csv"):
        if r["horizon"] == "6":
            rows += [
                f"| {r['method']} | {r['reference']} | {r['n']} | {num(r['mae_gain'])} | {num(r['lower95'])} to {num(r['upper95'])} |"
            ]
    rows += [
        "",
        "## Probability of a large forecast miss",
        "",
        "A large miss is an original NBM forecast at least 2°C from the thermometer. Brier scores measure the squared error of the event probability. Lower is better.",
        "",
        "| Six-hour probability source | Cases | Brier |",
        "|---|---:|---:|",
    ]
    for r in records("risk.csv"):
        if r["horizon"] == "6":
            rows += [f"| {r['reference']} | {r['count']} | {num(r['brier'])} |"]
    rows += [
        "",
        "## Uncertainty at six hours",
        "",
        "| Source | Matched | Fraction inside 80% interval | Mean width in °C | Mean pinball loss |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in records("uncertainty.csv"):
        if r["horizon"] == "6":
            rows += [
                f"| {r['method']} | {r['n']} | {num(r['coverage80'])} | {num(r['width80_c'])} | {num(r['mean_pinball'])} |"
            ]
    rows += [
        "",
        "## Large changes and upstream gradients at six hours",
        "",
        "| Subset | Matched | Observation transformer | Local-only ablation | Corrected NBM | Issued NBM |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, key in [
        ("large_observed_change", "all"),
        ("upstream", "quiet_target_with_upwind_gradient"),
        ("upstream", "all_other_issues"),
    ]:
        s = {
            r["method"]: r
            for r in by
            if r["horizon"] == "6" and r["group"] == group and r["value"] == key
        }
        name = (
            "top-decile observed change threshold from development"
            if group == "large_observed_change"
            else key.replace("_", " ")
        )
        rows += [
            "| "
            + " | ".join(
                [name, s["obs"]["matched"]]
                + [num(s[k]["mae"]) for k in ("obs", "local", "corrected", "nbm")]
            )
            + " |"
        ]
    rows += [
        "",
        "[Every scored method and subgroup](metrics.csv) · [All scheduled predictions](predictions.csv.gz) · [Coverage and missing cases](coverage.csv) · [Reliability bins](reliability.csv) · [Timings and weight sizes](summary.json)",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
