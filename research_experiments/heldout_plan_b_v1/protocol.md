# Held-out temporal evaluation of E8 Plan B

All 100 frozen GHCNh sites, seeds 42, 123 and 2024, histories 7 and 24, calendar none and both. Use the validation-selected LSTM checkpoint without refitting. No exclusion based on results. No tuning after evaluation.

Use the original E8 chronological split and preprocessing. All three target bins must lie within 2025-05-26 19:00 through 2025-12-31 23:00 UTC inclusive and be complete for both variables. Rolling observations before each forecast are allowed, including history before the boundary. Each site's origins and targets must match across all 12 fits.

Primary contrast in degrees Celsius equals (MAE7none - MAE24none) - (MAE7both - MAE24both). Average absolute errors over all eligible targets across leads 1 to 3, average the three seed scores within each station, then weight stations equally. Estimate the mean and 95% percentile interval from 20,000 paired station resamples stratified by the ten climate groups, RNG seed 2024. Report station signs. The directional hypothesis is supported if the lower interval bound exceeds zero. Spatial dependence may narrow these intervals artificially.

Secondary outcomes include the ratio of the mean interaction to the mean unencoded penalty, the residual encoded penalty, absolute gains, comparison of encoded 7h versus unencoded 24h, lead-specific MAE, temperature RMSE and humidity MAE. No equivalence claim. This temporal holdout evaluates known stations. Data completeness was screened before fitting.

Use the original environment from the project root. Run evaluate.py in run mode once. Rerun after interruption only with unchanged inputs. Raw test exports go alongside each checkpoint. Aggregates go to research_results/heldout_plan_b_v1. The status mode counts files only. Summary mode rechecks and aggregates existing predictions without running inference.
