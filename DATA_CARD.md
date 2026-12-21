# Data and model provenance

Each row represents an airport and UTC decision time. The three target temperatures are measured at 1, 3 and 6 hours. The station roster and sampling schedule were written down before model selection. [Frozen protocol](PROTOCOL.md)

| Input | Source clock and units | Use |
|---|---|---|
| Routine airport surface reports | Raw NOAA MADIS METAR, observed and received UTC. Temperature and dew point in °C, east/north wind in m/s, altimeter in hPa, visibility in km, cloud fraction, age in minutes. | Five stations, four cutoffs per station. Each cutoff excludes reports received later. |
| National Blend hourly station bulletin | NOAA S3 object version identified by ETag and last modification time. Fahrenheit temperatures converted to °C. | Baseline and correction input. The standalone model cannot read it. |
| Airport thermometer | QC-accepted NOAA operational five-minute ASOS record at the exact valid minute. | Labels only. Rounded temperatures can produce ties. |
| NWS Area Forecast Discussion | IEM archives of original office-specific versions. NWS point metadata maps coordinates to an issuing office. | First matching forecast-reasoning section and aviation section, up to 64 wordpieces each. |
| Discussion syndication | A public IEMBot post links the matching bulletin ID. The AT Protocol repository supplies a publication time and content ID. The independent Bluesky AppView supplies an indexing time for the same content ID. | A second publication clock for test text, required before the decision. |
| Published LAMP guidance | Archived station bulletin and its nominal issue time. | Secondary comparator. Actual public release time is unavailable for each historical bulletin. |

The development and test text joins allow versions issued 30 minutes to 24 hours before the decision. Conflicting same-minute bodies are withheld. The training and development years use nominal WMO times with this guard. The held-out year also requires a matching public syndication record created before the decision. Both the public post time and independent index time must precede the decision, with the content ID unchanged. The retained audit identifies both clocks. The input audit identifies the exact product and the hash of the archive member. For current forecasts, the live collector downloads the discussion before the prospective lock. Office assignments come from a contemporary NWS point lookup and could differ across historical boundary changes.

The model compresses each selected passage to a unit-normalized, 384-dimensional embedding from six-layer all-MiniLM-L6-v2. Training uses a PyTorch reconstruction of the published ONNX parameters. Deployment uses the pinned ONNX bundle. A two-passage CPU/GPU equivalence check produced a maximum component difference of 0.00000011. The correction model uses cross-attention over passages to estimate residual quantiles and a probability that the National Blend misses by at least 2°C. A missing passage remains missing.

The data collection and model design draw on research in observation-based weather prediction and meteorological text evaluation. Aardvark Weather demonstrated station forecasts from raw observations. WeatherQA paired atmospheric evidence with expert discussions. Axolotl studied conditioning discussion generation on model states. This benchmark uses a previously issued discussion as a measurable input to a later airport forecast and verifies the prediction with a thermometer. [Aardvark Weather](https://www.nature.com/articles/s41586-025-08897-0) · [WeatherQA](https://arxiv.org/abs/2406.11217) · [Axolotl](https://arxiv.org/abs/2612.03043)

## Sources

- [NOAA MADIS](https://madis.ncep.noaa.gov/) and [five-minute ASOS](https://madis.ncep.noaa.gov/madis_OMO.shtml)
- [National Blend of Models on AWS](https://registry.opendata.aws/noaa-nbm/) and [NOAA LAMP archive](https://vlab.noaa.gov/web/mdl/lamp-archived-bulletins)
- [IEM text archives](https://mesonet.agron.iastate.edu/nws/text.php) and [IEMBot dissemination](https://mesonet.agron.iastate.edu/projects/iembot/)
- [National Weather Service API](https://www.weather.gov/documentation/services-web-api) and [Aviation Weather Center METAR API](https://aviationweather.gov/data/api/)
- [MiniLM model card and Apache 2.0 license](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [Chroma ONNX distribution](https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz)

Archive mirrors, extracts, fonts and upstream weights retain their source terms. The release distributes derived public weather data, identifiers, short source-linked excerpts and trained forecast weights. The general-purpose text encoder is downloaded separately and checked against its pinned digest. No endorsement by NOAA, NWS or Iowa State University is implied.
