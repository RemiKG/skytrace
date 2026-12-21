-- Run from the repository root after extracting the benchmark tables.
-- A strictly paired scorecard, including all airports and all forecast horizons.
SELECT station, horizon, count(*) AS scored,
       round(avg(abs(obs_c-truth_c)), 3) AS standalone_mae,
       round(avg(abs(nbm_c-truth_c)), 3) AS noaa_mae,
       round(avg(abs(corrected_c-truth_c)), 3) AS correction_mae
FROM read_parquet('data/tables/forecasts.parquet')
WHERE truth_c IS NOT NULL AND obs_c IS NOT NULL AND nbm_c IS NOT NULL
  AND corrected_c IS NOT NULL
GROUP BY station, horizon ORDER BY station, horizon;
-- Verify each feature record's receipt time independently of model code.
SELECT split, count(*) FILTER (WHERE observed > received OR received > cutoff) AS clock_violations
FROM read_parquet('data/tables/reports.parquet')
GROUP BY split ORDER BY split;
