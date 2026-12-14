# Full PMLB candidate results — stage 11

Execution finished: 2026-12-12. Result: PARTIAL.
119 datasets; 476 candidate slots: 441 ok, 35 error, 0 missing.
2975 validation trial slots: 2956 ok, 0 error, 19 missing (MNIST timeout).

Canonical join: dataset_id + split_id + seed. Use model_family + variant to distinguish four candidates per join key.
PriorTune is lightgbm/priortune_t_k25, not a separate family.

Use balanced_accuracy for future meta-selector targets. test_score is the legacy score named by test_metric
(ROC-AUC for binary, log-loss for multiclass); it is not Balanced Accuracy.
roc_auc for multiclass follows the existing macro one-vs-rest definition.
Binary PriorTune selection: validation ROC-AUC/maximize; multiclass: validation log-loss/minimize.
All 25 successful trials are required; exact ties select the smallest config_id. Test is used only for the retained winner,
with no refit train+validation. No winner or test result exists for the incomplete MNIST portfolio.

Failed rows are not scores or exclusions. All 119 datasets remain present. Do not compute a four-candidate oracle
from an incomplete group. There are 89 complete groups, including 33 exact BA ties; no arbitrary tie winner.
Resource failures and missing trials are execution-dependent and cannot be treated as randomly missing.

origin_group, is_development_pilot and origin_group_contains_development_pilot are in provenance.full_benchmark.
The 10 development pilot datasets and 13 tasks in their origin groups are not an untouched confirmation set.
Registry protocol: 2330d347b8aa1b610575d3430cd5ca4d7f484d291972ff1ca342df75cbd2c2d2
Candidate/worker protocol: 3a66df6137c13855409a419a8b296fba6846147836cdb1bcac1189bc19da18d1

protocol.json pins worker/model/config sources and exact resources. All those sources remained unchanged.
execution_driver_20261212.py is a source evidence copy of a one-off external continuation controller, not an entrypoint
from this export directory. Its SHA256 is e07664f0dcd9f315f0a2eb42b4fa6ea8874a5e5fb963cbcbe95ba7167a5fd2ac.
Rows produced through it carry provenance.execution_supervision. It handles delayed worker termination outside the
unchanged worker API, recovers only recorded resource/timeout errors after exit confirmation, and never accepts a late
score after a budget stop. The original CLI has a known unhandled subprocess termination-wait timeout on macOS;
this limitation did not change model semantics and is documented in DIANA_FULL_CANDIDATE_BENCHMARK.md.

Manifest SHA256 covers all exported files. Weights, tokens, caches and large logs are not included.
Independent artifact readback: protocol integrity PASS; leakage audit PASS. No stage-12 integration was performed.
