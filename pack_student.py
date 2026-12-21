"""Build a zero-PyTorch portable student and one genuine, dated sample network."""

import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    out = ROOT / "artifacts/student-kit.zip"
    with np.load(ROOT / "data/train.npz") as panel:
        keep = np.flatnonzero(np.isfinite(panel["persistence"]))[:1]
        buf = BytesIO()
        np.savez_compressed(
            buf,
            **{
                k: panel[k][keep]
                for k in (
                    "x",
                    "xy",
                    "issue",
                    "lat",
                    "lon",
                    "persistence",
                    "station",
                    "node",
                    "clocks",
                )
            },
        )
    readme = """# Portable six-hour student

Install NumPy and run `python student_cli.py example.npz` from this directory. The three outputs are point forecasts of air temperature in °C at +1, +3 and +6 hours. The example is one original weather network from the training panel. It illustrates inference.

To forecast another site, create an .npz by calling numpy.savez with these arrays. N denotes the number of forecast issues.

* x has shape (N,5,4,8). Sites are the target followed by the four nearest reporting sites, ordered by great-circle distance. Time offsets are −6, −3, −1 and 0 hours. Each token contains Celsius temperature and dew point, east and north wind in metres per second, altimeter in hPa, visibility in km, cloud cover from 0 to 1 and report age in minutes. Use each site's freshest report observed and received by its offset time, aged at most 120 minutes. Missing fields are NaN. Archived benchmark sites and rosters are in the source repository.
* xy has shape (N,5,2) with eastward and northward distance from the target in km.
* issue is a length-N array of UTC Unix seconds. lat, lon and persistence are length-N arrays giving target latitude, longitude (degrees, east positive), and latest local temperature (°C). station is a length-N Unicode array of ICAO labels used only in printed output.

The model runs fully on CPU with NumPy. Published guidance, intervals, text and probabilities require the full model. The trained weights, inference code and example are included. Package size excludes Python and NumPy.
"""
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("features.py", "small.py", "student_cli.py"):
            z.write(ROOT / name, name)
        z.write(ROOT / "artifacts/student-int8.npz", "student.npz")
        z.writestr("example.npz", buf.getvalue())
        z.writestr("README.md", readme)
    print(out.name, out.stat().st_size)


if __name__ == "__main__":
    main()
