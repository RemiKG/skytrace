"""Predict 1/3/6-hour local temperature from a panel exported in benchmark format."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from small import Student


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--weights", type=Path, default=here / "student.npz")
    args = p.parse_args()
    model = Student(args.weights)
    with np.load(args.input, allow_pickle=False) as panel:
        out = model.predict(
            *[panel[k] for k in ("x", "xy", "issue", "lat", "lon", "persistence")]
        )
        issues = panel["issue"]
        stations = panel["station"]
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["station", "issue_unix_seconds", "temp_1h_c", "temp_3h_c", "temp_6h_c"])
    for station, issue, result in zip(stations, issues, out):
        w.writerow(
            [
                station,
                int(issue),
                *[round(float(r), 3) if np.isfinite(r) else "" for r in result],
            ]
        )


if __name__ == "__main__":
    main()
