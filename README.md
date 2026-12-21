# Skytrace

**Will my airport’s temperature forecast miss by two degrees in six hours?** Pick an airport, read the forecast and the local meteorologist’s discussion, then reveal the thermometer. The live view shows a timestamped prediction before the outcome. The replay includes every scheduled holdout case, including missing temperatures.

[Open the forecast explorer](https://remikg.github.io/skytrace/) · [See every airport and season](results/RESULTS.md) · [Download the benchmark and CPU model](https://github.com/RemiKG/skytrace/releases/tag/v1.0.0)

[![Explore a real Chicago forecast before revealing the thermometer](docs/assets/explorer.png)](https://remikg.github.io/skytrace/?mode=replay&airport=KORD&issue=2025-11-15T06%3A00%3A00Z)

![Forecast errors and calibration on the held-out airports](docs/assets/benchmark.png)

## What worked

On **2,185 matched six-hour forecasts at 12 unseen US airports**, correcting NOAA’s published National Blend with recent observations and forecast discussions reduced the average absolute miss from **0.981°C to 0.930°C**. The reduction was **5.3%**, with a paired calendar-week bootstrap interval of **0.033–0.071°C** for the absolute improvement. The correction helped in 32 of 48 airport–season groups and 10 of 12 airports overall. Wichita and Sacramento had higher annual error after correction.

| Lead | Matched cases | Last reading | Observation transformer | NOAA National Blend | NOAA LAMP | Sensor correction | Sensors + text correction |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 hour | 2,194 | 1.193 | 0.710 | 0.884 | 0.746 | 0.631 | 0.625 |
| 3 hours | 2,197 | 2.715 | 1.154 | 0.912 | 0.870 | 0.800 | 0.802 |
| 6 hours | 2,185 | 4.466 | 1.611 | 0.981 | 0.985 | 0.928 | 0.930 |

All values are mean absolute errors in °C. The standalone transformer uses station reports and geometry. Both correction columns also use the operational National Blend. LAMP’s historical comparison uses its nominal issue time.

**Could we see a miss coming?** NOAA missed by at least 2°C on 279 of the 2,185 six-hour cases. A warning threshold chosen on development data flagged 193 cases. Of those, 57 had a large miss. That is 29.5% among flagged cases against 12.8% overall. The system missed 222 large errors. Its nominal 80% temperature interval covered 81.1% of outcomes, averaging 3.06°C wide.

**What did the words add?** Neighbors reduced standalone error by 0.087°C against an otherwise local-only model. Adding the forecaster’s discussion to the correction yielded no clear six-hour gain against weather alone, shuffled discussions or an equal-budget empty-text control. An auxiliary last-layer LoRA experiment also found a near-zero difference from frozen MiniLM. [Ablations and uncertainty](results/RESULTS.md) · [LoRA experiment](results/lora_findings.md)

## How the experiment works

- A PyTorch transformer reads a target airport and its four nearest development stations at four cutoffs. A station-time token contains weather variables, missingness and the age of the latest eligible report. Masked pretraining reconstructs withheld sensor fields. Separate heads predict temperature quantiles at one, three and six hours.
- A second model reads published National Blend guidance and attends to up to two passages from the local NWS discussion. It predicts a correction, an interval and the probability of an absolute miss of at least 2°C. Every held-out text input requires a matching public syndication record indexed before decision time. [Model card](MODEL_CARD.md) · [Data sources and clocks](DATA_CARD.md)
- The benchmark contains **68,544 scheduled airport decisions** across 127 US airports, **205,632 station–horizon rows** and **41,901 distinct selected bulletins**. Training uses 2022–23, development uses 2024, and the geographical holdout uses 2025. The fixed schedule covers four UTC cycles on four dates every month. Archived replays and prospective locks are labeled separately. [Protocol](PROTOCOL.md) · [Forecast-level results](results/predictions.csv.gz)
- A distilled 8-bit standalone student fits in **2,448 bytes of weights**. At six hours it scored **1.795°C**. On an i7-9750H, warmed batch-one p95 latency was **0.328 ms** from assembled observations. A complete in-process CPU HTTP request with two discussion passages took **85.5 ms p95**. The 90 MB pretrained text encoder is a separate dependency of the multimodal model. [Inference measurements](results/http_profile.json) · [Runnable student, NumPy required](https://github.com/RemiKG/skytrace/releases/download/v1.0.0/student-kit.zip)

## Run it

The static explorer needs only a browser. The downloadable benchmark includes audited source manifests, fixed arrays, joined discussions, embeddings and Parquet tables. The service exposes a FastAPI forecast endpoint with a real Chicago request and unit tests. The public workflow captures fresh reports, freezes forecast bytes, obtains an independent GitHub timestamp and later scores the exact verifying minute. [Reproduce training, run the API and query the data](REPRODUCE.md) · [Public forecast runs](https://github.com/RemiKG/skytrace/actions/workflows/forecast.yml)
