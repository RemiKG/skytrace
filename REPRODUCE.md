# Reproduce the benchmark

Use Python 3.12. Run commands from the repository root. The public release includes the three fixed-split panels, their detailed source manifests, passage embeddings, text joins, a Parquet export and checksums. The Git repository includes the much smaller forecasting weights. In PowerShell, activate the environment with .venv\Scripts\Activate.ps1.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-research.txt
gh release download v1.0.0 -R RemiKG/skytrace -p benchmark.zip
python -m zipfile -e benchmark.zip .
python verify.py --help
```

## Training

The standalone and guidance-correction stages run sequentially. The training command uses the frozen train and development panels. The verification command then reads the held-out labels once. See the model card for selection, calibration and uncertainty. GPU availability determines the device. Training time can differ substantially on a CPU.

```sh
python fit.py --data data --artifacts rebuilt
python fit.py --data data --artifacts rebuilt --resume-sensors --text data/text
python verify.py --data data --artifacts rebuilt --text data/text --out rebuilt-results
```

## Data from upstream archives

The packed release avoids repeating many thousands of anonymous archive requests. Each original source URL, checksum or object identity is in the per-split provenance manifest. Rebuilding source observations and text requires sustained network access.

```sh
python archive_data.py metar
python archive_data.py truth
python nbm_ranges.py
python build_panel.py train dev test
python discussions.py
python syndication.py
python verify_text_clock.py
python convert_encoder.py
python embed_discussions.py
```

Run python lamp_reference.py to recreate the secondary LAMP comparison. The independent language adaptation experiment is in adaptation.py. The replay generator consumes the saved predictions without rerunning or changing a forecast.

```sh
python replay_feed.py
python benchmark_tables.py
duckdb < sql/score.sql
```

## Serve the model

```sh
docker build -t skytrace .
docker run --rm -p 8080:8080 skytrace
```

Interactive API documentation is at http://localhost:8080/docs. POST /v1/forecast accepts UTC report and receipt times, the target station, optional published guidance for all three horizons, and an optional locally issued discussion. The response includes independent temperature forecasts, corrections, 80% intervals and bust probabilities. Try the real archived request with `curl -H "Content-Type: application/json" --data-binary @examples/ohare.json http://localhost:8080/v1/forecast`. A request without eligible local temperature returns HTTP 422. The live publication workflow applies the stricter public-source and timestamp checks documented in the data card.

The static explorer runs from docs/ using any HTTP server. The GitHub Actions workflows score existing locks, preserve pre-issue artifacts and publish the updated site. Pending or unverifiable thermometers remain missing.
