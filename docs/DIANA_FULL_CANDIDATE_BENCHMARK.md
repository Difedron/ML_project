# Этап 11 — полный candidate benchmark на 119 PMLB datasets

**Результат: PARTIAL. Все 476 candidate slots обработаны.** Дата завершения основного прохода — 12 декабря 2026 года, 14:29:51 Europe/Moscow. Заключительный readback выполнен после завершения workers. Технические ошибки и незавершённые validation trials сохранены; научный протокол не менялся.

## Scope и фактические результаты

| Показатель | Значение |
|---|---:|
| Datasets | 119 |
| Binary / multiclass | 67 / 52 |
| Origin groups | 91 |
| Development pilot datasets | 10 |
| Задач в группах с development pilot | 13 |
| Expected candidates | 476 |
| Successful / failed / missing candidates | 441 / 35 / 0 |
| Expected PriorTune validation trials | 2975 |
| Successful / failed / missing trials | 2956 / 0 / 19 |

| Variant | Успех | Ошибка | Missing |
|---|---:|---:|---:|
| lightgbm | 119 | 0 | 0 |
| lightgbm_priortune_t_k25 | 118 | 1 | 0 |
| tabicl_v2 | 89 | 30 | 0 |
| tabpfn_2_6 | 115 | 4 | 0 |

Все 119 datasets сохранены в registry независимо от качества и ошибок. Ни один dataset, feature или объект не исключался ради успешного прохождения. PriorTune — вариант LightGBM, а не отдельная family. 19 missing trials относятся только к MNIST: 6 из 25 trials завершились, затем сработал timeout. Полноценный winner и test result для этого неполного портфеля отсутствуют.

## Environment и exact resources

Mac15,6, Apple M3 Pro, RAM 18 GiB. Native preflight 12 декабря: все четыре варианта READY; MPS arithmetic PASS. На старте available RAM 5252792320 bytes (около 4.89 GiB), свободный диск 206703116288 bytes (около 206.7 GB); AC Power, 73%, charging. READY означает imports/API constructor/локальные ресурсы и device arithmetic; возможность полного inference проверялась самими запусками.

Python 3.13.7; platform `macOS-26.6.2-arm64-arm-64bit-Mach-O`; psutil 7.2.2. Пакеты не обновлялись ради PASS.

| Package | Version |
|---|---|
| numpy | 2.5.4 |
| pandas | 3.0.6 |
| scikit-learn | 1.9.1 |
| torch | 2.14.1 |
| lightgbm | 4.7.0 |
| tabpfn | 9.2.0 |
| tabicl | 2.2.0 |

| Ресурс | Exact identity | SHA256 |
|---|---|---|
| TabPFN-2.6, SDK 9.2.0 | checkpoints/tabpfn/tabpfn-v2.6-classifier-v2.6_default.ckpt | `0578fa56f97e11024e31735aaec2c4e7332584b7730242fbaf6c0bbd0299206a` |
| TabICLv2, SDK 2.2.0 | checkpoints/tabicl/tabicl-classifier-v2-20260212.ckpt | `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0` |
| PriorTune | mrsergazinov/PriorTune, revision 8b9cab4c0d6569ddda5cc2a18d78e0de75c526ee; portfolios/lgbm/T_K25.json | `322a4e87966223ec268cdf390ba8d7a58e3b13d2a2a4a7f4dddd3989ab2688e5` |
| LightGBM 4.7.0 baseline | config/candidates/lightgbm_baseline.yaml | `c0b98a798fb01f8da3e62df206dd4698f41af332a9d7e8969c4518f8e7c174f6` |

Оба exact checkpoint доступны локально и повторно проверены аудитором по SHA256. Портфель K=25 проверен по revision и SHA256. Checkpoints, веса, токены и runtime caches не добавлялись в Git.

## Protocol identities и сохранность inputs

Registry protocol ID: `2330d347b8aa1b610575d3430cd5ca4d7f484d291972ff1ca342df75cbd2c2d2`.
Candidate/worker protocol ID: `3a66df6137c13855409a419a8b296fba6846147836cdb1bcac1189bc19da18d1`.

Frozen inputs: config/full_datasets.yaml, config/full_splits/, config/full_registry_policy.yaml, config/pmlb_metadata.yaml. Loader использует только load_full_dataset/load_full_shared_split; holdout_0, seed 42, second-stage seed 43. Исходные positional indices, raw CSV и split manifests не менялись. Для десяти pilot datasets дополнительно подтверждено совпадение indices с pilot splits.

Все 271 защищённый файл совпали с исходным снимком, включая исходные CSV, shared/pilot splits, старые candidate artifacts и pre-existing файл Риты src/meta_selector/batch.py. Все relevant source/config hashes из protocol.json совпали. Source snapshots старого протокола и исходный snapshot остановки сохранены отдельно.

## Execution policy и устройства

Политика зафиксирована до получения результатов качества в config/candidates/full_benchmark.yaml: один candidate worker; 1800 секунд на candidate; sampling interval 2 секунды; worker budget 55% физической RAM (10630044057 bytes, около 9.9 GiB); минимум 1 GiB available memory на протяжении трёх последовательных samples; SIGTERM, затем SIGKILL с grace period 5 секунд; минимум 10 GiB свободного диска. Foundation models одновременно не запускались. После остановки worker подтверждалось завершение перед следующей моделью.

Budget учитывает max(RSS с descendants, MPS driver allocation). Driver allocation включает cache/reservations и не равен физическому RSS; значения выше 18 GiB в диагностике нельзя трактовать как такой же объём физической RAM. Sampling может пропустить мгновенный allocation peak. SDK OOM и консервативный resource_limit различаются.

| Actual device | Успех | Ошибка | Всего |
|---|---:|---:|---:|
| CPU: LightGBM / PriorTune | 237 | 1 | 238 |
| MPS: TabPFN / TabICL | 204 | 34 | 238 |

Устройство выбиралось native preflight и фиксировалось по family; silent device fallback отсутствует. SDK memory guards, параметры моделей, K, seed, rows/features и threshold ради завершения не менялись. Runtime receipts/logs/resource diagnostics сохранены для каждого из 476 результатов. После завершения controller/caffeinate отсутствуют, writer lock свободен; автоматический перезапуск не настроен.

## Resume и обработка сбоя controller

145 успешных записей текущего протокола переиспользованы только после проверки exact model ID, environment, source/config digest, registry/candidate IDs, shared split identity, log/resource hashes, dimensions/classes/metrics и, для PriorTune, всех 25 trials. Старые pilot results из других директорий не копировались. Ошибки предыдущей остановки повторно выполнялись 12 декабря.

Исходный --all --resume controller завершился на Connect-4/TabPFN: после достигнутого timeout второй process.wait(timeout=5) в terminate_worker выбросил необработанный subprocess.TimeoutExpired. До остановки были сохранены resources.json и log; model result отсутствовал. Это bug обработки завершения subprocess на macOS, а не ошибка selection/label/probability logic. Готовые успешные результаты он не инвалидирует; незавершённому запуску не присваивался score.

Frozen worker/model/config файлы после этого не редактировались и старые results не переименовывались под новый protocol ID. Для продолжения того же pass применён отдельный runtime controller, вызывающий неизменённые run_monitored, BenchmarkArtifacts/CandidateResult и тот же worker entrypoint. Он перехватывает termination-wait TimeoutExpired, допускает восстановление только error outcome из уже записанного timeout/resource-limit, подтверждает остановку worker и не принимает поздний result после budget stop. Это дополнительный execution source, не скрытое изменение замороженного worker bundle.

Execution source: data/derived/candidate_full_benchmark/runtime_continuation_20261212.py.
Execution source SHA256: `e07664f0dcd9f315f0a2eb42b4fa6ea8874a5e5fb963cbcbe95ba7167a5fd2ac`.
Он указан в provenance.execution_supervision и независимо проверен. Восстановлены 7 error outcomes после задержки завершения; все без model scores. Все последующие outcomes записаны исходным Artifact API. 325 оставшихся slots выполнены после сохранения шести уже обработанных ошибок этого же pass.

Известное ограничение: исходный CLI сохраняет описанный bug ожидания процесса; его общий safe-resume путь при таком kernel/MPS exit не следует считать исправленным. Данный полный проход завершён через документированный контроллер. Дополнительное ожидание очистки процесса могло занимать минуты; новые foundation models до подтверждения завершения не стартовали. Это cleanup latency, а не принятие model result за пределами бюджета.

Исторические resource probes старого протокола 9bc2eb52f056ed1c60317255778c1faaf1616e3d7dbd79e396e27625fe77ea20: Iris 4/4 успешно; Adult baseline/PriorTune/TabPFN успешно, TabPFN около 1407.8 секунды; TabICL resource budget с driver около 23.08 GB и live tensors около 4.64 GB. Старые 7 успехов/50 trials не смешиваются с current protocol. Output и source snapshots находятся в data/derived/candidate_full_benchmark_history/9bc2eb52f056ed1c60317255778c1faaf1616e3d7dbd79e396e27625fe77ea20/. Новый controlled Adult/TabICL probe корректно сохранил resource_limit, около 21.50 GiB sampled driver peak. Крупные/wide задачи затем обработаны в полном scope; GAMETES с 1000 features и Sleep не исключались.

## Полный список 35 технических ошибок

30 resource_limit относятся к TabICL, 4 timeout — к трём TabPFN и PriorTune/MNIST, 1 native SDK OOM — к TabPFN/MNIST. Это технические outcomes под зафиксированным hardware/budget, а не заключение о качестве или принципиальной поддержке datasets. Все ошибки сохранены в failure_summary.json и canonical rows с точным error_type/message, stage, device, timing и artifact references.

Peak ниже — sampled max(RSS, MPS driver), а не точный physical RAM peak. Для всех resource_limit обнаружено превышение budget; отключать guards не пытались.

| Dataset | Variant | Причина | Stage | Elapsed, s | Sampled peak, GiB |
|---|---|---|---:|---:|
| pmlb_adult | tabicl_v2 | resource_limit | score_validation | 15.687 | 21.503 |
| pmlb_agaricus_lepiota | tabicl_v2 | resource_limit | score_validation | 8.954 | 14.217 |
| pmlb_ann_thyroid | tabicl_v2 | resource_limit | score_validation | 6.134 | 12.542 |
| pmlb_clean2 | tabicl_v2 | resource_limit | score_validation | 13.908 | 22.450 |
| pmlb_coil2000 | tabicl_v2 | resource_limit | score_validation | 13.559 | 22.171 |
| pmlb_connect_4 | tabicl_v2 | resource_limit | score_validation | 6.146 | 10.952 |
| pmlb_connect_4 | tabpfn_2_6 | timeout | score_validation | 1801.855 | 4.568 |
| pmlb_dna | tabicl_v2 | resource_limit | score_validation | 10.403 | 19.124 |
| pmlb_fars | tabicl_v2 | resource_limit | score_validation | 14.798 | 10.825 |
| pmlb_fars | tabpfn_2_6 | timeout | score_validation | 1801.644 | 4.295 |
| pmlb_gametes_epistasis_2_way_1000atts_0_4h_edm_1_edm_1_1 | tabicl_v2 | resource_limit | score_validation | 14.218 | 23.581 |
| pmlb_hill_valley_without_noise | tabicl_v2 | resource_limit | score_validation | 4.097 | 9.948 |
| pmlb_kr_vs_kp | tabicl_v2 | resource_limit | score_validation | 6.094 | 10.179 |
| pmlb_magic | tabicl_v2 | resource_limit | score_validation | 11.511 | 18.661 |
| pmlb_mfeat_factors | tabicl_v2 | resource_limit | score_validation | 4.178 | 10.354 |
| pmlb_mfeat_fourier | tabicl_v2 | resource_limit | score_validation | 4.528 | 11.014 |
| pmlb_mfeat_karhunen | tabicl_v2 | resource_limit | score_validation | 12.091 | 9.976 |
| pmlb_mfeat_pixel | tabicl_v2 | resource_limit | score_validation | 6.099 | 30.848 |
| pmlb_mnist | lightgbm_priortune_t_k25 | timeout | validation_trials | 1800.244 | 3.374 |
| pmlb_mnist | tabicl_v2 | resource_limit | score_validation | 34.247 | 13.739 |
| pmlb_mnist | tabpfn_2_6 | oom | score_validation | 42.280 | 6.179 |
| pmlb_mushroom | tabicl_v2 | resource_limit | score_validation | 4.585 | 14.193 |
| pmlb_nursery | tabicl_v2 | resource_limit | score_validation | 4.087 | 10.875 |
| pmlb_optdigits | tabicl_v2 | resource_limit | score_validation | 4.037 | 24.041 |
| pmlb_pendigits | tabicl_v2 | resource_limit | score_validation | 4.575 | 16.107 |
| pmlb_ring | tabicl_v2 | resource_limit | score_validation | 6.316 | 12.815 |
| pmlb_satimage | tabicl_v2 | resource_limit | score_validation | 6.414 | 17.957 |
| pmlb_shuttle | tabicl_v2 | resource_limit | score_validation | 17.481 | 21.370 |
| pmlb_sleep | tabicl_v2 | resource_limit | score_validation | 19.758 | 23.147 |
| pmlb_sleep | tabpfn_2_6 | timeout | score_validation | 1800.774 | 3.140 |
| pmlb_spambase | tabicl_v2 | resource_limit | score_validation | 11.618 | 19.210 |
| pmlb_splice | tabicl_v2 | resource_limit | score_validation | 6.510 | 14.089 |
| pmlb_twonorm | tabicl_v2 | resource_limit | score_validation | 6.507 | 12.815 |
| pmlb_waveform_21 | tabicl_v2 | resource_limit | score_validation | 8.260 | 9.943 |
| pmlb_waveform_40 | tabicl_v2 | resource_limit | score_validation | 14.253 | 15.954 |

TabPFN/MNIST: SDK сообщил MPS OOM при 42000 train / 14000 validation rows, 784 features; live allocation около 9.30 GiB при SDK limit около 9.32 GiB и запросе ещё 2.06 GiB. В error text содержатся предложения изменить batching/subsampling/guards, но они не выполнялись. PriorTune/MNIST достиг timeout после 6 validation trials; test callback и refit не выполнялись.

## Metrics и диагностика

Основная reporting metric и будущая meta-selector target — отдельное поле balanced_accuracy. Поле test_score сохраняет legacy score, названный test_metric: ROC-AUC для binary, log-loss для multiclass. Его нельзя трактовать как BA. Multiclass ROC-AUC — existing macro one-vs-rest.

Средние test metrics по каждому набору успешных runs; N различается, поэтому это не сопоставимое сравнение моделей и не научный вывод.

| Variant | N | BA | ROC-AUC | Log-loss |
|---|---:|---:|---:|---:|
| lightgbm | 119 | 0.708053 | 0.848444 | 0.450612 |
| lightgbm_priortune_t_k25 | 118 | 0.694552 | 0.879354 | 0.462934 |
| tabpfn_2_6 | 115 | 0.821234 | 0.913469 | 0.299363 |
| tabicl_v2 | 89 | 0.792583 | 0.896273 | 0.339669 |

На одних и тех же 89 полностью успешных группах:

| Variant | N | BA | ROC-AUC | Log-loss |
|---|---:|---:|---:|---:|
| lightgbm | 89 | 0.662693 | 0.819830 | 0.517377 |
| lightgbm_priortune_t_k25 | 89 | 0.655008 | 0.858191 | 0.527566 |
| tabicl_v2 | 89 | 0.792583 | 0.896273 | 0.339669 |
| tabpfn_2_6 | 89 | 0.796022 | 0.899348 | 0.349446 |

Best BA, best variants/exact ties и gap_to_best вычислены только для этих 89 групп; 33 группы содержат exact ties, искусственный winner не назначен. Для 30 неполных групп oracle/gaps не вычислялись. 89 complete groups — не случайная подвыборка; resource-dependent missingness и development flags нужно учитывать в следующем исследовательском этапе. Statistical significance tests, meta-model/LODO/ablation и научные выводы здесь не выполнялись.

Mushroom/PriorTune сохранил ожидаемое поведение фиксированного argmax: validation ROC-AUC=1.0, test ROC-AUC=1.0, BA=0.5, log-loss=0.6674377840668589. Threshold не менялся.

## Independent audit и leakage guards

Independent readback: integrity PASS; leakage audit PASS. Аудитор не импортирует runners и не обучает модели. Заново прочитаны все 119 source identities и split manifests, подтверждены 476 logical candidate slots, четыре variants на dataset, 2975 trial slots и отсутствие duplicates. Counts совпали между canonical tables, run_summary и handoff. Checkpoint/portfolio/source SHA, exact devices/versions, dimensions, canonical classes/probability order и logs проверены.

Learned preprocessing, категориальные словари и LabelEncoder строятся только по train; target отсутствует среди features. Все split partitions покрывают исходные positional rows без пересечения, содержат нужные classes. Binary PriorTune выбирает validation ROC-AUC/maximize, multiclass — validation log-loss/minimize; exact ties выбирают меньший config_id. Effective parameters восстановлены независимо из опубликованного JSON. All-25 requirement, validation order, selection-before-test, one final_test только trained winner, отсутствие refit train+validation проверены по исходному engine, provenance и logs. Для MNIST с неполным портфелем final_test отсутствует.

Это аудит сохранённых artifacts и контролируемого pipeline; он не заменяет будущую научную оценку. Development pilot 10 и 13 связанных задач не объявляются untouched confirmation set. Origin groups и development flags сохраняются в provenance.full_benchmark для будущей group-aware meta-level evaluation; сама такая evaluation не запускалась.

## Runtime

- Текущий pass 12 декабря: 09:46:11–14:29:51 Europe/Moscow, 17020.02 секунды (4.728 часа), включая верификацию, сбой controller и continuation.
- Сумма monitored elapsed для 476 canonical workers: 19567.21 секунды (5.435 часа), включая сохранённые успехи предыдущих дней.
- Все 482 attempts текущего protocol с записанным resources.json, включая повторные ошибки: 19638.33 секунды. Незавершённые старые attempts без resources.json сюда не входят; это не полный расход времени всей истории.
- run_summary.wall_clock_sec=14840.81 — сумма только закрытых run sessions: probe и continuation. Она не включает прерванные controllers и не является всей календарной историей benchmark.
- Таймер model/worker runtime использует monotonic clock. Длительные периоды сна Mac 7–8 декабря и остановка по просьбе пользователя 8–12 декабря не считаются непрерывным compute. Новая работа 12 декабря шла на AC; постоянные настройки питания не менялись.

## Artifacts и handoff

Primary: data/derived/candidate_full_benchmark/. CandidateResult v2 сохранён совместимым; trials содержат только validation outcomes, без test metrics. В каждом provenance имеются log/resource SHA и относительный attempt path; attempts/logs/heartbeats/recoveries сохранены. Старые global pilot и PriorTune artifacts не перезаписывались.

Основные artifacts: candidate_results.parquet, priortune_validation_trials.parquet, protocol.json, preflight.json, hardware*.json, run_summary.json, failure_summary.json, run_sessions.json, independent_audit.json, protected_inputs_audit.json, regression_tests.json, performance_matrix.parquet, best_by_balanced_accuracy.json. Snapshot остановки 8 декабря: data/derived/candidate_full_benchmark_snapshots/user_stop_20261208/.

Handoff: results/exports/pmlb_full_candidate_results/; около 963 KB, без весов, токенов, caches и больших logs. Включает candidate/trial Parquet, protocol.json, README, manifest и source evidence execution controller. Join: dataset_id + split_id + seed, затем model_family + variant. Origin/development annotations — в provenance.full_benchmark. Абсолютные локальные пути очищены и независимо проверены; SHA manifest покрывает все exported files.

| Artifact | SHA256 |
|---|---|
| `data/derived/candidate_full_benchmark/candidate_results.parquet` | `097c00c82ba183f8816eb0c881be6c5500c8d1e862a46f152f9a61bcd92a14cd` |
| `data/derived/candidate_full_benchmark/priortune_validation_trials.parquet` | `6cc1f84e497ccab89cf296ee683a75c287ff53ebf9a89f9aad36332702bbcdc6` |
| `data/derived/candidate_full_benchmark/protocol.json` | `31dc9443f57878013b625da3e556b3ee32082f45a65b323c0d6d624ced4bfe6c` |
| `data/derived/candidate_full_benchmark/preflight.json` | `ac9a533e0419067354ac78260018405ea4eaf979b498d18a3779814775ff3caa` |
| `data/derived/candidate_full_benchmark/run_summary.json` | `714cce70de390519a760d50f850af3337719915979f62ccd0c5cd5b51478ee19` |
| `data/derived/candidate_full_benchmark/independent_audit.json` | `82020d4864e4cf9943134a8ae193f543b7f4d07a91d7926833f3c0eb62033665` |
| `data/derived/candidate_full_benchmark/performance_matrix.parquet` | `cb4b909646ead462cf0d278167b4980f1bb21a40fcfea81764e019c64f8259db` |
| `data/derived/candidate_full_benchmark/best_by_balanced_accuracy.json` | `683ea6c400dcf42e7a824f696edc9c179e3263ae2a70c2dfd7a88a6c16ea3563` |
| `data/derived/candidate_full_benchmark/protected_inputs_audit.json` | `79b91a472e054184a93d1dbd1bc16a2b47abde2c6c955720ee776ca9bbc8c8f7` |
| `data/derived/candidate_full_benchmark/regression_tests.json` | `f86e0b03262145f97058103e0f75b751780bdf6ab5ece01a0a7c41364bed2d05` |
| `results/exports/pmlb_full_candidate_results/candidate_results.parquet` | `aa12af9423f87027b35247905c8dbffb60268f1e00ff14ae6f81e80913be06b6` |
| `results/exports/pmlb_full_candidate_results/priortune_validation_trials.parquet` | `6cc1f84e497ccab89cf296ee683a75c287ff53ebf9a89f9aad36332702bbcdc6` |
| `results/exports/pmlb_full_candidate_results/manifest.json` | `2cf68929ed3c12022773d91914f06f371b8347236e9bd4f49465ab69376e1457` |

## Regression tests

```bash
.venv/bin/python -m pytest -q tests/test_full_benchmark.py tests/test_candidate_api.py tests/test_priortune.py tests/test_full_pilot_cli.py tests/test_mini_pilot_cli.py tests/test_shared_pilot.py tests/test_full_dataset_registry.py tests/test_pilot_meta_integration.py
```

230 passed за 39.24 секунды; 25 stage-11 fake-worker/readback test cases. Проверены scope/order, frozen split loading, identities, resume, atomic persistence/duplicates, failure preservation, resource/timeout handling, all-25 completeness, deferred test guard, export integrity, oracle/ties/gaps и execution source digest. Дополнительно три synthetic recovery checks подтвердили отказ принять late success после budget stop и отказ восстановить outcome без корректной termination диагностики. Реальные 476 моделей внутри pytest не запускались.

Independent audit: `.venv/bin/python scripts/candidates/audit_full_benchmark.py`. После финальной упаковки handoff он повторён без обучения.

## Git и изменённые файлы

Ветка main, HEAD 6c49928d7a3cfe268d3dd9d4920d7a3d8c67c297. Commit/push не выполнялись. Первоначальный pull --rebase остановился из-за pre-existing изменения Риты; fetch тогда подтвердил HEAD==origin/main. Её файл не stash/commit/переписывался.

Созданы:

- config/candidates/full_benchmark.yaml;
- scripts/candidates/run_full_benchmark.py;
- scripts/candidates/_full_benchmark_execution.py;
- scripts/candidates/_full_benchmark_artifacts.py;
- scripts/candidates/audit_full_benchmark.py;
- tests/test_full_benchmark.py;
- docs/DIANA_FULL_CANDIDATE_BENCHMARK.md.

Изменён pyproject.toml: добавлена psutil>=5.9,<8. Pre-existing изменение src/meta_selector/batch.py принадлежит Рите и совпадает с исходным снимком. Checkpoints/ и incoming/ остаются untracked и не добавлялись в index. Runtime outputs, source evidence controller и handoff находятся в ignored paths; SHA и места хранения указаны выше.

## Итог и границы следующего этапа

ЭТАП 11 ЗАВЕРШЁН со статусом PARTIAL: все candidate slots обработаны, но 35 технических ошибок и 19 missing trials не позволяют объявить PASS. Frozen identities и leakage audit подтверждены, результаты/ошибки/экспорт сохранены, tests PASS. Ограничения не скрыты и не исправлялись изменением scientific protocol.

От Дианы: ознакомиться с полным списком ошибок; отдельным решением можно обсуждать их rerun на подходящих ресурсах или исправление общего CLI. Это здесь автоматически не выполняется. От Риты для завершения этапа 11 ничего не требовалось; её feature-side не изменялся. Для будущего этапа 12 понадобится её full feature-side export с совместимыми identities.

Следующий этап — ЭТАП 12: объединение полного feature-side и candidate-side. Без отдельной команды он не запускается. Meta-model, LODO, landmarkers, meta-features, statistical tests и commit/push на этом проходе не выполнялись.
