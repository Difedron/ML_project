# Этап 9. Полный PMLB registry

Статус — **PASS. FROZEN FOR FULL EXPERIMENT**. Обучение кандидатов, извлечение метапризнаков, landmarking и обучение метамодели на этом этапе не выполнялись.

## Результат

| Показатель | Значение |
|---|---:|
| CSV в текущем checkout | 131 |
| Таблицы датасетов | 130 |
| Служебные CSV | 1 — catalog.csv |
| Вложенные директории датасетов | 0 |
| Materialized CSV | 131, включая каталог |
| Materialized datasets | 130 |
| LFS pointers / unavailable | 0 / 0 |
| Classification datasets | 130 |
| Выбрано всего | 119 |
| Eligible без предупреждений | 22 |
| Eligible with warning | 97 |
| Исключено | 11 |
| Binary / multiclass среди выбранных | 67 / 52 |
| Development pilot сохранён | 10 / 10 |
| Origin groups среди выбранных | 91 |
| Задач в группах с development pilot | 13 |

Количество получено сканированием, без заданного целевого размера пула. CSV-каталог распознаётся по отдельному имени и проверяемой схеме; он не трактуется как задача с неизвестным target.

Registry protocol ID:

`2330d347b8aa1b610575d3430cd5ca4d7f484d291972ff1ca342df75cbd2c2d2`

## Источники и архитектура

Существующий `data/registry/datasets.csv` содержит 13 локальных наборов, включая 10 PMLB pilot datasets и три служебных примера. Его 14 колонок и источник истины `data/raw/<dataset_id>/metadata.yaml` сохранены. Этот CSV — пересобираемый индекс локальных raw-каталогов.

`config/full_datasets.yaml` — единственный frozen список задач полного научного эксперимента. Это развитие pilot contract, а не второй независимый raw-реестр. Он читает исходные `data/PMLB/*.csv` напрямую, без копирования в raw.

`config/pmlb_metadata.yaml` содержит небольшой snapshot официальных metadata всех 130 датасетов. Revision — `7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68`. Сохранены URL, SHA256 исходного metadata.yaml и декларации типов. Полный SHA snapshot закреплён в policy. Последующие audit/freeze работают без сети.

`config/full_registry_policy.yaml` фиксирует policy, типизацию, SDK/checkpoint evidence, aliases и origin groups. Политика принята до получения полного результата отбора. CandidateResult и результаты моделей аудит не читает.

## Eligibility policy pmlb_full_v1

Target — явно `target` по [документированному формату PMLB](https://epistasislab.github.io/pmlb/reference.html). Последняя колонка автоматически не выбирается. Classification подтверждается официальным task и фактическим дискретным target. Integer-coded regression не становится classification из-за своего dtype.

Отдельные reason codes предусмотрены для отсутствующего target, некорректного CSV, пустой таблицы, отсутствующих features, одноклассового или пропущенного target, regression/ambiguous task, неразрешённой типизации и нечисловых значений в заявленном continuous-признаке. Inf несовместим с текущим TabPFN reader и требует отдельного решения, без автоматической замены.

Семантические binary/categorical/nominal/ordinal передаются как категории, continuous — как количественные признаки. Для десяти pilot datasets приоритет имеют уже проверенные categorical_columns. Числовые имена признаков в YAML сопоставляются с CSV после явного преобразования имени в строку. Малое число уникальных значений само по себе не определяет тип.

NaN в X, дисбаланс, категории, постоянные признаки и повторные строки не исключают задачу. Строки не удаляются, кодирование и imputation не обучаются. Нули и специальные коды неизвестных категорий сохраняются.

Статусы — eligible, eligible_with_warning, rejected, unavailable_lfs. reason_codes и warnings разделены и отсортированы. Оценки моделей, победители, runtime и будущие оценки метамодели не используются.

### Поддержка классов

Минимум три объекта класса необходим для его присутствия в трёх частях, но не гарантирует это при конкретном stratified allocation. Аудит проверяет фактические части.

Дополнительно каждый класс должен иметь не менее трёх объектов в outer train — это следует из существующих трёх folds landmarkers. Внутреннюю CV этап 9 не запускает.

### Exact модели и реальные ограничения

| Модель | Подтверждение | Ограничение для текущего протокола |
|---|---|---|
| TabPFN-2.6, SDK 9.2.0 | inference_config exact checkpoint и SDK validation.py | train ≤ 100 000, features ≤ 2 000, classes ≤ 10 |
| TabICLv2, SDK 2.2.0 | exact checkpoint max_classes=10; официальный classifier.py | 10 нативных классов; many-class extension включён по умолчанию |
| TabICLv2 rows/features | установленный SDK и model sources | фиксированного численного hard guard не найдено |

Для TabPFN row/feature guards могут быть отключены SDK-параметром, но действующий wrapper оставляет `ignore_pretraining_limits=False`. Ограничение числа классов этим параметром не отменяется. Проверяется размер train, поэтому датасет с общим числом строк больше 100 000 может пройти policy.

Для TabICL текущие defaults — `support_many_classes=True`, `kv_cache=False`; wrapper их не переопределяет. Поэтому 10 классов не являются универсальным hard limit TabICLv2. Общий предел полного четырёхкандидатного эксперимента обусловлен TabPFN.

CPU guard TabPFN выше 1 000 обучающих строк зависит от устройства и имеет override в SDK. Он записан как предупреждение для ускоренного MPS/CUDA-протокола. Override не включается. Примеры TabICL с 50k rows/100 features и offloading для 500k описывают масштабирование, а не универсальный предел или гарантию памяти.

Проверены SHA256 обоих локальных exact checkpoint:

- TabPFN — `0578fa56f97e11024e31735aaec2c4e7332584b7730242fbaf6c0bbd0299206a`.
- TabICL — `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0`.

Метаданные checkpoint прочитаны как ZIP/pickle opcodes, без unpickle объектов, materialization тензоров, импорта torch или создания estimator. SHA исходников SDK и действующих wrappers закреплены в policy и проверены. Отсутствие checkpoint на другой машине не вызывает загрузку весов; остаётся документированная metadata-only проверка.

## Все исключённые датасеты

| dataset_id | Объекты | Классы | Причины |
|---|---:|---:|---|
| pmlb_chess | 3196 | 2 | duplicate_dataset_alias → pmlb_kr_vs_kp |
| pmlb_collins | 485 | 13 | unsupported_n_classes |
| pmlb_kddcup | 494020 | 23 | hard_row_limit; insufficient_class_support; unsupported_n_classes |
| pmlb_krkopt | 28056 | 18 | unsupported_n_classes |
| pmlb_letter | 20000 | 26 | unsupported_n_classes |
| pmlb_lymphography | 148 | 4 | insufficient_class_support |
| pmlb_movement_libras | 360 | 15 | unsupported_n_classes |
| pmlb_poker | 1025010 | 10 | hard_row_limit |
| pmlb_soybean | 675 | 18 | unsupported_n_classes |
| pmlb_texture | 5500 | 11 | unsupported_n_classes |
| pmlb_vowel | 990 | 11 | unsupported_n_classes |

По reason codes: unsupported_n_classes — 8, hard_row_limit — 2, insufficient_class_support — 2, duplicate_dataset_alias — 1. Причины пересекаются.

У kddcup и lymphography минимальный класс содержит два объекта. Для poker train содержит 615 006 строк. Для kddcup номинальный размер train был бы 296 412 строк даже без независимой проблемы редких классов.

## Проверка chess и kr_vs_kp

Сравнены исходные значения всех 36 признаков вместе с target. Имена признаков заменены позиционными именами только в памяти; строки отсортированы для точного сравнения мультимножеств с сохранением повторов. Использован assert_frame_equal(check_exact=True), а не только совпадение хешей или названий.

Содержимое совпало для всех 3 196 строк. Классы — 0:1527 и 1:1669. Исходный порядок строк различается, поэтому индексы chess нельзя применять к kr_vs_kp. Canonical representation и прежние pilot indices остаются у pmlb_kr_vs_kp. Проверка alias повторяется при каждом аудите.

## Origin groups и development pilot

Для связанных представлений сохранены общие origin_group: chess/kr_vs_kp, mushroom/agaricus_lepiota, Hill Valley, waveform, mfeat, MONKS, Musk, LED, parity, wine quality, thyroid collection, Cy Young, boxing, GAMETES.

Группы с неполным описанием происхождения помечены консервативным основанием. Общее семейство не означает доказанного совпадения объектов. Singleton group — технический placeholder; он не доказывает независимость задачи от всех остальных. Новые подтверждённые связи потребуют версии протокола.

У всех строк есть is_development_pilot и evaluation_role. Для десяти исходных задач is_development_pilot=true, evaluation_role=development_pilot. Флаг origin_group_contains_development_pilot отмечает 13 выбранных задач, включая три связанные версии вне исходной десятки.

При будущем дизайне научной оценки pilot datasets и их родственные задачи нельзя автоматически объявлять нетронутым подтверждающим тестом. Группы позволяют подготовить group-aware оценку без утечки между родственными задачами. На этапе 9 такая оценка не запускалась, отбор по результатам не выполнялся.

## Общие splits и заморозка

Split ID — holdout_0. Сначала stratified test 20%, seed 42. Затем stratified validation 25% оставшихся строк, seed 43. Это номинальные 60/20/20 с округлением sklearn.

Логика выделена в build_split_indices из существующего make_split, без смены алгоритма. Для pilot datasets переносились уже утверждённые индексы, с сохранением их порядка. Все 10 совпали index-for-index. Исходные manifests не перезаписывались.

119 full manifests размещены в config/full_splits. Они содержат source SHA, source fingerprint, row count, protocol, seeds и positional indices. Проверены уникальность, границы, отсутствие пересечений, объединение всех строк и присутствие всех классов в каждой части. Full schema расширена, поэтому scientific continuity пилота проверяется по точному порядку индексов, а не по байтам разных форматов JSON.

Protocol ID включает policy, список выбранных задач, source SHA, типизацию, origin/development annotations, seeds и точное содержимое splits. Timestamps и машинные абсолютные пути в идентичность не входят.

После freeze изменение состава, критериев, seed или splits требует нового protocol ID и полного downstream пересчёта. Нельзя добавлять или удалять задачи из-за полученного качества. Повторный идентичный freeze не перезаписывает файлы; при отличиях выдаётся ошибка. Registry записывается после подготовки manifests. Импорт модулей ничего не создаёт.

.gitattributes сохраняет точные байты full manifests и metadata/policy YAML независимо от настройки LF/CRLF.

## Распределения выбранного пула

| Свойство | min | median | max |
|---|---:|---:|---:|
| Rows | 32 | 846 | 105908 |
| Features | 2 | 13 | 1000 |
| Classes | 2 | 2 | 10 |
| Missing fraction | 0 | 0 | 0 |
| Imbalance max-class/min-class | 1 | 1.785714 | 4679.555556 |
| Categorical features | 0 | 3 | 1000 |

По размеру <1000 / 1000–9999 / ≥10000 — 63 / 47 / 9.
По размерности ≤20 / 21–100 / >100 — 76 / 36 / 7.
По дисбалансу <3 / 3–<10 / ≥10 — 82 / 20 / 17.
Numeric / categorical / mixed — 38 / 34 / 47.
Задачи с категориями, включая mixed — 81.
Задачи с pandas-NaN — 0. Закодированные неизвестные значения этим подсчётом не обнаруживаются и не заменяются.

Предупреждения среди выбранных: duplicate_rows — 58, accelerator/default CPU guard — 44, related_dataset_family — 42, class_imbalance — 37, constant_features — 13, upstream_metadata_unreviewed — 2. Эти причины могут пересекаться. Последний флаг означает отсутствие текстового Reviewed by в upstream snapshot; у car_evaluation при этом сохранён проверенный pilot override.

Static dense OHE upper bound использует только train, число категорий и существующий budget 20 000 000 cells. Это предупреждение, если верхняя оценка превышает budget; оно не доказывает неработоспособность конкретного inner fold. В текущем пуле таких предупреждений нет. Сходимость, ресурсы и успешность будущих вычислений не проверялись обучением.

## CLI и чтение

```bash
.venv/bin/python scripts/build_full_dataset_registry.py --audit
.venv/bin/python scripts/build_full_dataset_registry.py --freeze
```

--audit записывает только ignored audit artifacts. --freeze выполняет аудит, выводит summary и все исключения, затем явно сохраняет scientific contract. Интерактивное подтверждение не требуется.

```python
from meta_selector.datasets.full_registry import load_full_dataset, load_full_shared_split

dataset = load_full_dataset("pmlb_saheart")
split = load_full_shared_split(dataset.dataset_id)
X_train, y_train = split.portion(dataset, "train")

# Для Rita feature-side: явная аннотация типов на копии outer train.
# Никакого обучения кодировщика здесь нет.
for column in dataset.metadata.categorical_columns:
    X_train[column] = X_train[column].astype("category")
```

Loader сохраняет исходные значения и dtype CSV. Категории берутся из metadata, а не определяются по числу уникальных значений. Diana wrapper получает dataset.categorical_columns; Rita должна явно аннотировать эти колонки перед существующими extractors. Все обучаемые преобразования остаются train/fold-local на следующем этапе.

Generated artifacts: pmlb_dataset_audit.parquet, inventory.json, summary.json, verification.json в data/derived/full_registry. Registry и splits отслеживаются Git, audit остаётся ignored. Веса, токены и исходные CSV не добавлялись и не изменялись.

## Тесты и проверка

```bash
.venv/bin/python -m pytest -q tests/test_full_dataset_registry.py \
  tests/test_dataset_loading.py tests/test_pmlb_import.py tests/test_shared_pilot.py \
  tests/test_pmlb_export.py tests/test_pilot_meta_integration.py \
  tests/test_pmlb_meta_features_export.py
```

**188 passed**, включая 33 случая этапа 9. Проверены discovery/LFS, ID collisions, task/target, counts/missingness, hard guards, class support, детерминированные reason codes, split partition/seed, pilot preservation, origin/development flags, exact aliases, digest, freeze idempotence, CLI и запрет model/extractor imports.

При расширенном запуске выявлена существующая проблема legacy export test fixture: исторический pandas DataFrame fingerprint Hill Valley отличается от fingerprint текущего reader. Ошибка воспроизведена check_manifest из неизменённого HEAD. Исправлена только фикстура tests/test_pmlb_export.py: fingerprint пересчитывается в её временной копии. Root CSV, historical manifests и их индексы сохранены. Production legacy exporter не переписывался.

Независимая проверка перечитывает 119 manifests и исходные CSV, сверяет digest, SHA, partition/class support, flags/groups, exact alias и pilot indices. Повторный --audit проверяет воспроизводимость generated artifacts и сохранность frozen-файлов. Контрольные суммы 177 защищённых входных файлов этапов 0–8 проверены отдельно.

## Handoff

**Rita input** — config/full_datasets.yaml, config/full_splits, protocol ID выше, 119 задач. Следующая отдельно разрешаемая работа — 207 meta-only + 10 landmarker features на outer train, с явной типизацией metadata.

**Diana candidate input** — тот же registry, те же splits и protocol ID, 119 задач и четыре target variants на каждую. Запуски будут разрешены отдельно.

Следующий этап не запускался. Commit и push не выполнялись.
