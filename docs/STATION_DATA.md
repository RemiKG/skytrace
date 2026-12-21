# Station-network benchmark data

The roster in `stations.csv` consists of 115 development airports and 12 geographically held-out airports in the contiguous United States. Coordinates and elevations come from the [Aviation Weather Center station metadata cache](https://aviationweather.gov/data/cache/stations.cache.json.gz). The roster snapshot is part of the release so nearest neighbors remain reproducible when an airport record changes. The coordinates were extracted from the 9,968-entry compressed station cache with SHA-256 `0751f77c941ee3fa5320b0fc571ba72b24f1517cbf8619dd9984a2a28aa4119d`. The schedule and splits are in [the frozen protocol](../PROTOCOL.md).

## Source records

* **Network input.** Hourly [NOAA MADIS METAR archives](https://madis-data.ncep.noaa.gov/madisPublic1/data/archive/) carry the original METAR and SPECI text, observation time, and MADIS receipt time. The loader decodes physical values from that text. Each token uses the latest eligible report by observation time, then receipt time. Its receipt must be no later than the token cutoff. A report expires after 120 minutes. Per-row clocks are retained. MADIS receipt establishes historical availability on that system. The experiment replays these records retrospectively.
* **Verification.** NOAA MADIS operational five-minute ASOS reports in the `LDAD/hfmetar/netCDF` portion of the same archive supply the target temperature at the exact valid minute. The loader accepts MADIS temperature flags V, C, S or G. It excludes conflicting duplicate values and implausible temperatures. The operational stream reports at its native precision, commonly whole degrees Celsius. Features and targets use separate reporting streams from the airport sensors.
* **Operational guidance.** [NOAA National Blend hourly station bulletins](https://registry.opendata.aws/noaa-nbm/) supply air temperature at the identical airport and valid time. The collector checks the file's original S3 Last-Modified time, the header's run date and its hourly forecast columns. It starts one hour before decision and goes back to four hours if a file is missing or posted late. The range collector retains the exact original card, byte offset, ETag, and publication timestamp. Whole-file collection retains the source SHA-256. Both methods check forecast clocks.
* **Secondary guidance.** [NOAA LAMP monthly bulletin archives](https://vlab.noaa.gov/web/mdl/lamp-archived-bulletins) identify nominal issue 30 minutes before the decision. The monthly archive does not record when each bulletin reached the public. LAMP is a separate benchmark with this timing limitation.

## Arrays

Each split is a compressed NumPy archive readable with `allow_pickle=False`. The record key is station plus UTC issue in Unix seconds. The existing row of the array remains present if an input, observation, or reference is missing. Temperatures are degrees Celsius. Missing floats are NaN and missing timestamps are -1.

| Field | Row shape | Meaning |
|---|---|---|
| station, lat, lon | scalar each | Target ICAO and coordinates in degrees |
| issue, nbm_run, nbm_posted | scalar each | Decision, guidance initialization, and original AWS publication time in Unix seconds |
| node | 5 | Target followed by the four closest development airports by great-circle distance |
| xy | 5 × 2 | Eastward and northward displacement from the target in km |
| x | 5 × 4 × 8 | Station, decision offset (-6, -3, -1, 0 hours), physical feature |
| clocks | 5 × 4 × 2 | Actual observation and receipt times in Unix seconds |
| persistence | scalar | Latest eligible target temperature |
| y, nbm | 3 each | Exact-time temperature and archived National Blend at leads 1, 3, 6 hours |

The eight features in order are air temperature (°C), dew point (°C), eastward and northward wind (m/s), altimeter setting (hPa), visibility (km), cloud cover (fraction), and age (minutes before that token's cutoff). Raw reports retain METAR quantization. Sky categories correspond to representative fractions of 2/8, 4/8, 7/8 and 8/8; a clear report gives zero. The network excludes all twelve held-out sites from the training and validation neighbor pool. Test-time reports from the forecast airport are available as at any new site.

## Regeneration

From the repository root with the release dependencies installed:

```sh
python archive_data.py metar
python archive_data.py truth
python nbm_ranges.py
python build_panel.py train dev test
python lamp_reference.py
python audit_data.py
```

Data are public NOAA observations and forecast bulletins. Regeneration downloads multi-gigabyte source records, writes only small station extracts, and resumes per completed file. Source manifests include HTTP statuses and data gaps. A non-retryable 404 produces an explicitly empty source. A transport failure raises an error so an incomplete transfer cannot silently count as missing weather. Check the generated coverage JSON and source manifest with each panel. Requests to the archive require network access. This benchmark represents a fixed set of sites and sampled UTC dates in the contiguous US.
