# Full PMLB predictors — stage 10

119 rows, 217 numeric predictors and four identity columns. The predictor order
is identical to the historical pilot export; 207 META ONLY + 10 LANDMARKERS.
Join on (dataset_id, split_id, seed); dataset_source=pmlb. Registry groups and
development flags are metadata in manifest.json, not model inputs.
Only frozen outer train is used. Missing mathematically undefined values remain
NaN/null. No global imputation. See diagnostics.json for phase timings, fold
audit, source identity, warnings and missing-value diagnostics.
No candidate results or meta-model labels are included.
