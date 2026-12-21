"""Check packaged inference against the first eligible released case."""

import csv
import gzip
import unittest
from pathlib import Path

import numpy as np

from fit import aligned_text
from sky_model import Forecaster
from small import Student

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    (ROOT / "results/predictions.csv.gz").is_file()
    and (ROOT / "data/test.npz").is_file()
    and (ROOT / "data/text/test.npz").is_file(),
    "Install benchmark data and scored results for the frozen replay",
)
class ReleasedForecastTest(unittest.TestCase):
    def test_frozen_forecast_replays(self):
        with gzip.open(ROOT / "results/predictions.csv.gz", "rt", newline="") as f:
            ref = next(
                r for r in csv.DictReader(f) if r["horizon"] == "6" and r["corrected_c"]
            )
        with np.load(ROOT / "data/test.npz") as z:
            matches = np.flatnonzero(
                (z["station"] == ref["station"]) & (z["issue"] == int(ref["issue"]))
            )
            self.assertEqual(len(matches), 1)
            case = {
                k: z[k][matches]
                for k in (
                    "x",
                    "xy",
                    "station",
                    "issue",
                    "lat",
                    "lon",
                    "persistence",
                    "nbm",
                )
            }
        args = [case[k] for k in ("x", "xy", "issue", "lat", "lon", "persistence")]
        text = aligned_text(case, ROOT / "data/text/test.npz")
        net = Forecaster(ROOT / "artifacts")
        result = net.predict(*args, nbm=case["nbm"], text=text)
        for key in (
            "obs_c",
            "corrected_c",
            "corrected_lo",
            "corrected_hi",
            "bust_probability",
        ):
            self.assertAlmostEqual(float(result[key][0, 2]), float(ref[key]), places=4)
        student = Student(ROOT / "artifacts/student-int8.npz")
        self.assertAlmostEqual(
            float(student.predict(*args)[0, 2]), float(ref["student_int8_c"]), places=4
        )
