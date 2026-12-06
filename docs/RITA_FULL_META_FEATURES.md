# RITA — full meta-features (stage 10)

Status: **PASS**

Registry protocol ID: `2330d347b8aa1b610575d3430cd5ca4d7f484d291972ff1ca342df75cbd2c2d2`
Feature protocol ID: `1df321bbee57f19c64bcc8a3a874456676c0fa36a56bf70d943a305946e0ead2`
Expected datasets: 119
Selected/attempted: 119
Successfully processed: 119
Partial/failed/unprocessed: 0
Meta-only features: 207
Landmarker features: 10
Total predictors: 217
Expected landmarker fits: 1785
Successful/failed or interrupted/not attempted fits: 1785/0/0
Undefined feature records: 492
Meta-only seconds / additional landmarkers seconds: 948.662 / 1350.775
Hardware: Windows-11-10.0.22000-SP0, Intel64 Family 6 Model 140 Stepping 1, GenuineIntel, logical CPUs=8, RAM={'total_ram_bytes': 16969424896, 'available_ram_bytes': 4273336320}

## Leakage audit
Frozen positional outer train only; explicit registry categories on the train copy; no outer validation/test features.
Each successful landmarker fit/scoring call was checked against the existing inner folds; fold-local ColumnTransformer fit audited.
No candidate outcomes or origin flags are predictors. No global imputation.

## Pilot reproduction

- pmlb_car_evaluation: ok; exact=217, close=217
- pmlb_hill_valley_without_noise: ok; exact=217, close=217
- pmlb_kr_vs_kp: ok; exact=217, close=217
- pmlb_mushroom: ok; exact=217, close=217
- pmlb_penguins: ok; exact=217, close=217
- pmlb_saheart: ok; exact=217, close=217
- pmlb_tic_tac_toe: ok; exact=217, close=217
- pmlb_twonorm: ok; exact=217, close=217
- pmlb_vehicle: ok; exact=217, close=217
- pmlb_waveform_21: ok; exact=217, close=217

## Failures and missing inputs


## Artifacts and SHA-256

- `pmlb_full_meta_features_217.csv`: `f887e996bfb934dcfb80260d07b8e329fdcf2dfbc334d94f8774ef9ba2797891`
- `pmlb_full_meta_features_217.parquet`: `20fb76c0cbd513a14efcb3ce15e48dd148c90ae5487f0cc8ad253e0fb461e849`
- `diagnostics.json`: `8f27f61edca09305f91db88d27c3a3cb9fcfb29cc437544d894a54a2a1ab01c2`
- `README.md`: `1de0f2d5c3f0a1b56c7bde24f1b6534e977ce53d20f76eaa6d8c0c1969af1bbe`

Diagnostics and individual attempts: `data/derived/full_meta_features/stage10_v4/`.
Regression tests (manual, not run in batch): manual log SHA256=dcd737badcc7048ae4722cd8c852ec5542fd7a27b47a407122ae030dbd17a637: 478 passed, 7 skipped in 151.30s (0:02:31)

## Git status
```
## main...origin/main
?? scripts/run_pmlb_features_full.py
?? src/meta_selector/full_features.py
?? tests/test_full_meta_features.py
```

Created code: scripts/run_pmlb_features_full.py, src/meta_selector/full_features.py, tests/test_full_meta_features.py.
No commit/push performed. Historical pilot export was not overwritten.
