# Calendar features and hourly temperature forecasting at 107 stations

Reproduction material for manuscript V6. This is a local release candidate. The supplied summaries support the published comparisons. Raw weather files, model weights and individual forecasts are not included. The code does not require a live repository or a public link.

## Summary-only reproduction

Use a fresh directory, CPython 3.11 and curl. The tested audit environment was Windows, Python 3.11.8. The following bash commands run from the release root. Keep assertions enabled. Use a fresh output name on each run.

```bash
set -eu
sha256sum -c SHA256SUMS
python3.11 -m venv .venv
PY=.venv/bin/python
"$PY" -m pip install -r requirements.txt
"$PY" -B check_results.py
"$PY" -B figures.py outputs/figures
```

On Windows use the environment's Scripts/python.exe. Figure fonts can vary across systems. The figures script uses only released metadata and summaries. It writes the four main figures and three supplementary figures, plus selected formatted tables. The checks compute quartile means from station indicators and TCN validation contrasts from matched station and seed scores. Expected Q2 is 0.1455497248967488 °C, printed as 0.1455. There are 72,015 shared validation station–origin pairs and 35,259 shared test pairs. Count each site once. Do not sum repeated method or seed rows.

|Published item|Inputs and calculation|
|---|---|
|Tables 1–2, Appendix A and Figure 1|references/stations.csv, annual manifest, S1 and S2. Split the 52,608 UTC hours at indices 36,825 and 47,347.|
|Table 3, Figure 2 and S5|core_summary, core_contrasts and S5. Five seeds, archive-specific observations and common origins.|
|Table 4|ablation.csv, IEM validation only. Average the five seeds and seven sites per history and mode.|
|Table 5 and Figure 3|expanded_summary.csv from the saved metrics. See below for humidity replay.|
|Table 6, S3–S4 and Figures S1–S2|baseline_comparison_summary and S3–S4. Group A uses all eligible origins. B requires observed pairs for 24 input and three target hours. The current-observed filter in S4 requires only temperature in the origin bin.|
|Tables 7–8 and Figure 4|station_indicators, associations, test_climate and validation_climate. The E9 code uses 10,000 stratified draws and 20,000 within-group permutations.|

The primary short-history penalty is the difference in error between 7 and 24 hours. Subtract the combined penalty from the unencoded penalty. For the percentage divide the mean difference by the mean unencoded penalty. Score each seed and station before averaging. Pool leads before taking RMSE. Draw ten stations with replacement in each of ten strata using RandomState(2024) and the preserved roster order for 20,000 paired replicates. Use percentile endpoints 2.5 and 97.5. The export-based estimate differs from the original metadata estimate by about 4.2 × 10⁻⁹ °C.

## Rebuilding data in a clean workspace

The [NOAA annual archive](https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year/) is the source for the expanded panel. Every selected URL and reference SHA-256 is in references/manifest.csv. These commands retrieve the 600 selected station-years and fail closed during preprocessing if a digest differs.

```bash
"$PY" -B recover.py inputs/noaa --manifest references/manifest.csv --all
"$PY" -B preprocess.py outputs/hourly inputs/noaa
```

Inspect recovery.csv before using any downloaded file. An unavailable response is recorded separately from a hash mismatch. The downloader retains readable differing versions in the new destination for comparison. Preprocessing requires the historical hashes. For a partial archive, omit --all and keep the previously acquired files under data/e8_ghcnh/raw. Supply both locations to preprocess.py, for example `"$PY" -B preprocess.py outputs/rebuilt inputs/noaa data/e8_ghcnh/raw`. The quality codes are 1 and 5 for both temperature and dew point. Keep valid temperatures from −90 to 60 °C and dew points from −110 to 60 °C no higher than air temperature. Use the original Magnus calculation and retain the last valid report per UTC bin. The expected result is 100 matching hourly digests and 5,167,367 valid hours. The released panel is fixed. Historical re-selection additionally requires the six annual inventory tarballs, kg.tif and stations.txt. See select_e8.py and download_e8.py in research_experiments.

The core sites use separate GHCNh PSV and [IEM ASOS](https://mesonet.agron.iastate.edu/request/download.phtml) workflows. In a new, empty data workspace only, the original NOAA commands are:

```bash
"$PY" -B research_experiments/download_ghcnh.py
"$PY" -B research_experiments/ghcnh_experiments.py prepare
"$PY" -B download_iem.py inputs/iem
```

The IEM downloader is a reconstruction for a new request using routine reports, UTC, LAX and ATL. The original full request log was unavailable. Current IEM responses may differ from the saved files. Do not substitute a new response for a historical input if the digest differs. Compare references/iem_sources.csv and references/core_ghcnh.csv. These core download commands were not re-run for the final audit.

## Checkpoint and forecast replay

For this part use a separate working copy with authorized access to the original data and research_results trees. Preserve relative paths and file bytes. The frozen manifests list all configuration paths. Run the commands below only in a clean copy with no previous evaluation outputs. The original training programs are included for provenance. No training or test-export job is required by these commands.

```bash
"$PY" -m pip install -r requirements-replay.txt
"$PY" -B research_experiments/main_climate.py main
"$PY" -B research_experiments/verify_receptive_field.py
"$PY" -B evaluation/audit.py
"$PY" -B evaluation/analyze.py
"$PY" -B evaluation/verify.py
"$PY" -B evaluation/paired.py
"$PY" -B evaluation/s4.py
"$PY" -B replay_rh.py outputs/rh_demo --export
```

The first command after installation checks untrained input shapes without fitting. The audit checks source, checkpoint and file digests and creates a local prediction cache under evaluation. It needs data/climate_zone, data/e8_ghcnh including stations.csv and hourly, research_results/ghcnh_2020_2025/v1/hourly, the run paths named in the manifests with config.json, best.pth and val/test CSV and JSON files, heldout_plan_b_v1/per_seed.csv and core_test_v1/paired/{per_seed,coverage}.csv under research_results. The evaluation scripts write derived files inside evaluation only. Do not run historical training entry points against a source archive.

The RH demo uses all 12 fits for the first expanded site. To evaluate all 1,200 frozen expanded LSTMs use `"$PY" -B replay_rh.py outputs/rh_full --all --export`. Omit --export to keep only summary discrepancies. The code loads state dictionaries with weights_only=True. Channel 0 is checked against the temperature CSV and channel 1 is inverse-transformed using the training humidity statistics. These are regenerated values. Original humidity prediction rows are unavailable.

Historical training metadata reports torch 1.5.0, numpy 1.22.3 and pandas 0.25.3. Historical reference models used scikit-learn 0.23.1, XGBoost 1.1.0 and joblib 0.15.1. The audit uses the separate modern environment listed here. No exact training environment or cross-platform bitwise identity is asserted. No device measurements are included.

## Source and release scope

Research source files and protocol snapshots retain their original bytes for digest checks. Preserve line endings on checkout. The repository does not grant a new license or redistribute source archives. Confirm rights and choose the intended license before public distribution. The release contains no authentication material or trained checkpoints.
