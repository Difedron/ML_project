"""Stage 10: frozen full-registry adapter for the existing feature batch.

No split generation, candidate runs, imputation of the meta-table or edits to inputs.
"""
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import tempfile
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import traceback
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold

from . import batch
from .artifacts import _atomic, atomic_json, config_hash, environment, research_config
from .datasets.full_registry import read_full_registry, load_full_dataset, load_full_shared_split
from .datasets.full_policy import load_policy, is_lfs_pointer
from .datasets.shared_pilot import file_sha256
from .landmarkers import custom
from .meta_features import extraction
from .paths import read_yaml_mapping

REGISTRY_ID = "2330d347b8aa1b610575d3430cd5ca4d7f484d291972ff1ca342df75cbd2c2d2"
IDENTITY = ["dataset_id", "split_id", "seed", "dataset_source"]
PILOT = "results/exports/pmlb_pilot_meta_features"
OUTPUT = "results/exports/pmlb_full_meta_features"
DERIVED = "data/derived/full_meta_features"
SMOKE_IDS = (
    "pmlb_shuttle", "pmlb_adult", "pmlb_connect_4",
    "pmlb_gametes_epistasis_2_way_1000atts_0_4h_edm_1_edm_1_1",
    "pmlb_mnist", "pmlb_sleep",
)
# These are source identities, not new scientific features.
PROTOCOL_FILES = (
    "scripts/run_pmlb_features_full.py", "src/meta_selector/full_features.py", "src/meta_selector/batch.py",
    "src/meta_selector/meta_features/extraction.py",
    "src/meta_selector/meta_features/controls.py",
    "src/meta_selector/landmarkers/custom.py",
    "src/meta_selector/landmarkers/preprocessing.py", "src/meta_selector/metrics.py",
    "src/meta_selector/datasets/full_registry.py",
    "src/meta_selector/datasets/shared_pilot.py",
    "src/meta_selector/datasets/full_policy.py",
)
PHASES = ("controls", "paper_features", "custom_landmarking")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest_indices(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def source_digest(path):
    # Source code LF/CRLF does not change the execution protocol across OSes.
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def frozen_contract(root, threads):
    root = Path(root)
    registry = read_full_registry(project_root=root)
    entries = registry["datasets"]
    require(registry["full_registry_protocol_id"] == REGISTRY_ID, "Unexpected frozen registry protocol ID")
    require(len(entries) == 119 and Counter(e["task_type"] for e in entries) ==
            {"binary": 67, "multiclass": 52}, "Frozen cohort size/task counts changed")
    require(len({e["origin_group"] for e in entries}) == 91 and
            sum(e["is_development_pilot"] for e in entries) == 10 and
            sum(e["origin_group_contains_development_pilot"] for e in entries) == 13,
            "Frozen development/origin groups changed")
    policy = load_policy(root)
    require(policy == registry["policy"], "Policy differs from frozen registry")
    require(file_sha256(root / "config/pmlb_metadata.yaml") == policy["metadata_snapshot_sha256"],
            "Pinned metadata snapshot SHA mismatch")
    config = research_config(root)
    pilot_manifest = read_json(root / PILOT / "manifest.json")
    pilot_csv = root / PILOT / "pmlb_pilot_meta_features_217.csv"
    require(file_sha256(pilot_csv) == pilot_manifest["outputs"][pilot_csv.name], "Historical pilot CSV SHA mismatch")
    pilot_parquet = root / PILOT / "pmlb_pilot_meta_features_217.parquet"
    require(file_sha256(pilot_parquet) == pilot_manifest["outputs"][pilot_parquet.name], "Historical pilot Parquet SHA mismatch")
    predictors = pilot_manifest["predictor_columns"]
    require(len(predictors) == len(set(predictors)) == 217 and
            Counter(c.split("::")[1] for c in predictors) ==
            {"paper_features": 202, "controls": 5, "custom_landmarking": 10},
            "Unexpected historical predictor schema")
    require(list(pd.read_csv(pilot_csv, nrows=0).columns) == IDENTITY + predictors,
            "Historical predictor order mismatch")
    controls_id = config_hash(dict(log_base="e", missing="cells", categorical="nonnumeric_including_bool", version="1"))
    require(pilot_manifest["feature_config_ids"] == {
        "controls": controls_id, "paper_features": config_hash(config["paper_features"])},
        "Meta-feature protocol changed from pilot")
    require(pilot_manifest["custom_config_id"] == config_hash(config["custom_landmarkers"]),
            "Landmarker protocol changed from pilot")
    lm = config["custom_landmarkers"]
    require(lm["n_splits"] == 3 and lm["scoring"] == "balanced_accuracy" and lm["random_seed"] == 42 and
            tuple(lm["models"]) == custom.CUSTOM_LANDMARKER_MODELS, "Unexpected inner CV configuration")
    env = environment()
    protocol = dict(schema_version=1, registry_protocol_id=REGISTRY_ID,
                    predictor_columns=predictors, feature_config_ids=pilot_manifest["feature_config_ids"],
                    custom_config_id=pilot_manifest["custom_config_id"],
                    source_hashes={p: source_digest(root / p) for p in PROTOCOL_FILES},
                    versions={**{k: env[k] for k in ("python", "numpy", "pandas", "scikit-learn", "pymfe")},
                              **{k: package_version(k) for k in ("scipy", "threadpoolctl", "statsmodels")}},
                    threads=threads, typing="explicit categorical_columns on outer-train copy",
                    inner_cv="StratifiedKFold, shuffle=True, random_state=42, ddof=0",
                    historical_pilot_csv_sha256=file_sha256(pilot_csv))
    return registry, config, predictors, protocol, config_hash(protocol)


def input_identity(entry, feature_id):
    return dict(registry_protocol_id=REGISTRY_ID, feature_protocol_id=feature_id,
                dataset_id=entry["dataset_id"], dataset_source="pmlb", split_id="holdout_0",
                seed=42, second_stage_seed=43, csv_sha256=entry["file_sha256"],
                dataset_fingerprint=entry["file_sha256"], split_manifest_sha256=entry["shared_manifest_sha256"],
                split_content_id=entry["split_content_id"], categorical_columns=entry["categorical_columns"],
                origin_group=entry["origin_group"], is_development_pilot=entry["is_development_pilot"],
                origin_group_contains_development_pilot=entry["origin_group_contains_development_pilot"])


def verify_inputs(root, entries):
    """No fitting, no split generation, no modification. Check canonical source bytes."""
    for e in entries:
        source = root / e["path"]
        require(source.is_file(), f"Missing source CSV: {source}")
        require(not is_lfs_pointer(source), f"Git LFS pointer, not a CSV: {source}. Run git lfs pull.")
        require(file_sha256(source) == e["file_sha256"], f"CSV SHA mismatch: {e['dataset_id']}")
        path = root / "config/full_splits" / e["shared_manifest"]
        require(file_sha256(path) == e["shared_manifest_sha256"], f"Split SHA mismatch: {e['dataset_id']}")
        manifest = read_json(path)
        require(config_hash(manifest) == e["split_content_id"], f"Split content ID mismatch: {e['dataset_id']}")


def outer_train(dataset, split, entry):
    X, y = split.portion(dataset, "train")
    positions = tuple(split.train_indices)
    require(tuple(X.index) == positions and X.index.equals(y.index), "Outer train positions/order mismatch")
    require(not set(positions).intersection(split.validation_indices) and
            not set(positions).intersection(split.test_indices), "Outer leakage")
    cats = list(entry["categorical_columns"])
    require(cats == list(dataset.categorical_columns) and len(cats) == len(set(cats)) and
            set(cats) <= set(X), "Registry categorical metadata mismatch")
    # Explicit semantics: only these columns are categorical, not low-cardinality numeric columns.
    for name in cats:
        X[name] = X[name].astype("category")
    numeric = [name for name in X if name not in cats]
    require(all(is_numeric_dtype(X[name].dtype) and not is_bool_dtype(X[name].dtype) for name in numeric),
            "Registry continuous column is not numeric; review without silently inferring its type")
    require(set(X.select_dtypes("category").columns) == set(cats), "Categorical annotation mismatch")
    return X, y


def error_kind(message):
    text = (f"{type(message).__name__}: {message}" if isinstance(message,BaseException) else str(message)).lower()
    if any(x in text for x in ("memoryerror", "out of memory", "unable to allocate", "bad_alloc",
                               "memory limit", "max_dense_cells", "arraymemoryerror")):
        return "resource_error"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    return "computation_error"



def summary_evidence(feature_name, feature_values, numeric, ddof):
    """Observe raw PyMFE feature vectors and its actual encoded numeric matrix.
    Do not calculate replacement predictors or mutate either array.
    """
    raw = np.asarray(feature_values, dtype=float)
    if raw.ndim != 1:
        return {}
    evidence = dict(raw_count=int(raw.size), raw_nan_count=int(np.isnan(raw).sum()),
                    raw_inf_count=int(np.isinf(raw).sum()), ddof=int(ddof))
    # Exact canonical correlations, not a tolerance or a replacement estimate.
    if feature_name == "can_cor" and raw.size and np.isfinite(raw).all():
        evidence["raw_min"] = float(raw.min())
        evidence["raw_max"] = float(raw.max())
    # Domain evidence is required for these specific undefined statistics.
    # Work with reductions, not full-size temporary masks on MNIST.
    if feature_name in {"cor", "kurtosis", "skewness", "g_mean", "h_mean"}:
        N = np.asarray(numeric)
        if N.ndim == 2 and N.shape[0] and N.shape[1]:
            lo, hi = N.min(axis=0), N.max(axis=0)
            if np.isfinite(lo).all() and np.isfinite(hi).all():
                evidence.update(
                    numeric_columns=int(N.shape[1]),
                    constant_columns=int(np.count_nonzero(lo == hi)),
                    negative_columns=int(np.count_nonzero(lo < 0)),
                )
                if evidence["raw_nan_count"]:
                    bad = np.isnan(raw)
                    if feature_name == "cor" and raw.size == N.shape[1]*(N.shape[1]-1)//2:
                        i, j = np.tril_indices(N.shape[1], k=-1)
                        invalid = (lo == hi)[i] | (lo == hi)[j]
                        evidence["domain_matches_nan_positions"] = bool(np.array_equal(bad, invalid))
                    elif feature_name != "cor" and raw.size == N.shape[1]:
                        invalid = lo < 0 if feature_name in {"g_mean", "h_mean"} else lo == hi
                        evidence["domain_matches_nan_positions"] = bool(np.array_equal(bad, invalid))
    return evidence


def justified_summary(feature, summary, evidence):
    """Only approve a mathematically supported NaN, not a generic failure."""
    if not evidence or evidence.get("raw_inf_count", 1):
        return False
    count = evidence.get("raw_count")
    nan = evidence.get("raw_nan_count", 0)
    if count is None:
        return False
    # Empty legitimate vectors or insufficient samples for sample SD.
    # Any separate extraction exception is still independently reported.
    if count == 0:
        return True
    if summary == "sd" and count <= evidence.get("ddof", 1):
        return True
    if not nan or not evidence.get("domain_matches_nan_positions", False):
        return False
    d = evidence.get("numeric_columns", 0)
    c = evidence.get("constant_columns", 0)
    neg = evidence.get("negative_columns", 0)
    if feature in {"g_mean", "h_mean"}:
        return d > 0 and count == d and 0 < nan <= neg
    if feature in {"kurtosis", "skewness"}:
        return d > 0 and count == d and 0 < nan <= c
    if feature == "cor":
        return d >= 2 and count == d*(d-1)//2 and 0 < nan <= c*(2*d-c-1)//2
    return False


@contextmanager
def audit_pymfe_summaries(evidence):
    """Intercept the exact summaries used by the pinned PyMFE, preserving results."""
    # The existing synthetic tests can substitute the entire extractor.
    try:
        from pymfe.mfe import MFE
    except ModuleNotFoundError as exc:
        if exc.name != "pymfe":
            raise
        yield
        return
    original = MFE._call_summary_methods
    def observe(instance, feature_values, feature_name, *args, **kwargs):
        stats = summary_evidence(feature_name, feature_values,
                                 instance._custom_args_ft.get("N"),
                                 instance._custom_args_sum.get("ddof", 1))
        require(feature_name not in evidence, "Duplicate PyMFE raw summary audit")
        evidence[feature_name] = stats
        return original(instance, feature_values, feature_name, *args, **kwargs)
    with patch.object(MFE, "_call_summary_methods", observe):
        yield


@contextmanager
def pymfe_recursion_budget():
    """PyMFE's categorical formula can contain thousands of additive terms.
    Increase only Python's recursion budget in the isolated worker.
    """
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 10000))
    try:
        yield
    finally:
        sys.setrecursionlimit(old)


CANONICAL_SINGULAR_FEATURES = {"lh_trace", "roy_root"}


def canonical_singularity(evidence):
    """The actual finite CCA vector contains an exact +/-1, so r^2/(1-r^2) diverges."""
    ev = (evidence or {}).get("can_cor", {})
    lo, hi = ev.get("raw_min"), ev.get("raw_max")
    return bool(ev.get("raw_count", 0) > 0 and ev.get("raw_nan_count") == 0
                and ev.get("raw_inf_count") == 0 and lo is not None and hi is not None
                and -1.0 <= lo <= hi <= 1.0 and (lo == -1.0 or hi == 1.0))


def canonical_singularity_note(name):
    return f"PyMFE mathematical singularity: {name}=+inf; abs(canonical correlation)=1 exactly; stored as NaN"


def warning_kind(message, *, namespace=None, missing=(), n_classes=None, evidence=None):
    """Keep warnings verbatim; flag explicit failures that cannot be justified as undefined."""
    text = str(message).lower()
    kind = error_kind(text)
    if kind in {"resource_error", "timeout"}:
        return kind
    if namespace == "paper_features":
        for name in CANONICAL_SINGULAR_FEATURES:
            if text == canonical_singularity_note(name).lower():
                return ("mathematically_undefined" if
                        f"feature::paper_features::{name}" in missing and canonical_singularity(evidence)
                        else "unresolved_extractor_warning")
    # PyMFE 0.4.4 reports an undefined sample SD with a generic summary warning.
    # A binary task has at most one canonical correlation. Only accept this exact
    # warning if the matching feature is present and explicitly undefined.
    if (namespace == "paper_features" and n_classes == 2
            and "feature::paper_features::can_cor.sd" in missing
            and text == "can't summarize feature 'can_cor' with summary 'sd'. will set it as 'np.nan'."):
        return "mathematically_undefined"
    match = re.fullmatch(r"can't summarize feature '([^']+)' with summary '([^']+)'\. will set it as 'np\.nan'\.", text)
    if namespace == "paper_features" and match:
        feature, summary = match.groups()
        if (summary in {"max", "min", "mean", "median", "sd"} and
                f"feature::paper_features::{feature}.{summary}" in missing and
                justified_summary(feature, summary, (evidence or {}).get(feature, {}))):
            return "mathematically_undefined"
    if any(x in text for x in ("can't extract", "cannot extract", "failed to extract", "exception message",
                               "something went wrong", "error while", "failed to compute", "can't summarize", "cannot summarize")):
        if any(x in text for x in ("zero-size array", "division by zero", "divide by zero", "empty slice",
                                   "all-nan", "all nan", "constant input", "degrees of freedom",
                                   "singular matrix", "insufficient data")):
            return "mathematically_undefined"
        return "unresolved_extractor_warning"
    return "numeric_or_informational_warning"


def float_or_none(value):
    value = float(value)
    require(not math.isinf(value), "Infinite predictor")
    return value if math.isfinite(value) else None


def feature_result(table, expected, namespace, *, evidence=None):
    require(not table.name.duplicated().any(), f"Duplicate {namespace} feature name")
    require(set(table.source) == {namespace}, f"Unexpected feature namespace: {namespace}")
    names = {f"feature::{namespace}::{name}" for name in table.name}
    require(names == set(expected), f"Feature names mismatch ({namespace}): missing={sorted(set(expected)-names)}, extra={sorted(names-set(expected))}")
    values, missing, notes = {}, [], set()
    for row in table.itertuples():
        require(row.status in ("ok", "undefined") and not row.error_message, f"Extractor error: {row.name}: {row.error_message}")
        key = f"feature::{namespace}::{row.name}"
        raw_value = float(row.value)
        if math.isinf(raw_value):
            require(namespace == "paper_features" and row.name in CANONICAL_SINGULAR_FEATURES
                    and raw_value == math.inf and row.status == "undefined"
                    and canonical_singularity(evidence),
                    f"Infinite predictor: {key} ({raw_value}) without confirmed mathematical singularity")
            val = None
            notes.add(canonical_singularity_note(row.name))
        else:
            val = float_or_none(raw_value)
        require((val is None) == (row.status == "undefined"), f"NaN/status mismatch: {row.name}")
        values[key] = val
        if val is None:
            missing.append(key)
        notes.update(json.loads(row.provenance).get("warnings", []))
    if namespace == "controls":
        require(not missing, "Unexpected undefined control")
    return values, missing, sorted(notes)


@contextmanager
def audit_inner_cv(X, y, config, events, persist=lambda: None):
    """Observe the existing CV, without changing its estimators or its fold generation."""
    folds = list(StratifiedKFold(n_splits=config["n_splits"], shuffle=True,
                                 random_state=config["random_seed"]).split(X, y))
    counts = Counter()
    state = {"event": None, "model": None, "held": None}
    make_original = custom.make_landmarker
    score_original = custom.classification_score
    columns_original = ColumnTransformer.fit_transform

    def make(name, source_X, model_config):
        pd.testing.assert_frame_equal(source_X, X)
        model = make_original(name, source_X, model_config)
        fold = counts[name]
        counts[name] += 1
        train, held = folds[fold]
        old_fit = model.fit
        event = dict(model_id=name, fold=fold, train_rows=len(train), inner_validation_rows=len(held),
                     train_index_sha256=digest_indices(X.iloc[train].index),
                     validation_index_sha256=digest_indices(X.iloc[held].index),
                     fit_status="not_attempted", score_status="not_attempted", preprocessing_fit_calls=0)
        events.append(event)
        persist()

        def fit(X_fit, y_fit, **kwargs):
            event["fit_status"] = "running"
            persist()
            state.update(event=event, model=model, held=held)
            try:
                pd.testing.assert_frame_equal(X_fit, X.iloc[train])
                pd.testing.assert_series_equal(y_fit, y.iloc[train])
                require(not set(X_fit.index).intersection(X.iloc[held].index), "Inner leakage")
                value = old_fit(X_fit, y_fit, **kwargs)
                require(event["preprocessing_fit_calls"] == 1, "Expected exactly one fold-local ColumnTransformer fit")
                event["fit_status"] = "ok"
                return value
            except Exception as exc:
                event["fit_status"] = "error"
                event["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                state["event"] = None
                persist()
        model.fit = fit
        return model

    def column_fit(instance, frame, *args, **kwargs):
        event = state["event"]
        require(event is not None, "Preprocessing fit outside inner train")
        require(isinstance(frame, pd.DataFrame) and len(frame) == event["train_rows"] and
                digest_indices(frame.index) == event["train_index_sha256"], "Preprocessing inner train mismatch")
        event["preprocessing_fit_calls"] += 1
        return columns_original(instance, frame, *args, **kwargs)

    def score(model, frame, target, metric, classes):
        require(state["event"] is None and state["model"] is model, "Unexpected inner scoring scope")
        event = events[-1]
        event["score_status"] = "running"
        persist()
        try:
            pd.testing.assert_frame_equal(frame, X.iloc[state["held"]])
            pd.testing.assert_series_equal(target, y.iloc[state["held"]])
            result = score_original(model, frame, target, metric, classes)
            require(np.isfinite(result), "Nonfinite inner score")
            event.update(score_status="ok", score=float(result))
            return result
        except Exception as exc:
            event["score_status"] = "error"
            event["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            persist()

    with patch.object(custom, "make_landmarker", make), \
            patch.object(custom, "classification_score", score), \
            patch.object(ColumnTransformer, "fit_transform", column_fit):
        yield


def landmarker_result(table, expected, events):
    require(len(table) == 5 and not table.model_id.duplicated().any() and
            set(table.model_id) == set(custom.CUSTOM_LANDMARKER_MODELS), "Landmarker model coverage mismatch")
    values, failures, notes = {}, [], set()
    for row in table.itertuples():
        require(row.metric == "balanced_accuracy", "Wrong landmarker metric")
        model_events = [e for e in events if e["model_id"] == row.model_id]
        if row.status != "ok":
            message = str(row.error_message)
            failures.append(dict(model_id=row.model_id, kind=error_kind(message), message=message))
            continue
        require(row.n_folds == 3 and len(model_events) == 3 and
                all(e["fit_status"] == e["score_status"] == "ok" for e in model_events),
                "Landmarker fold audit incomplete")
        scores = [e["score"] for e in model_events]
        require(np.isclose(row.score_mean, np.mean(scores), rtol=0, atol=1e-14) and
                np.isclose(row.score_std, np.std(scores, ddof=0), rtol=0, atol=1e-14), "Landmarker aggregate mismatch")
        require(0 <= row.score_mean <= 1 and np.isfinite(row.score_std) and row.score_std >= 0,
                "Invalid landmarker score")
        for stat in ("mean", "std"):
            values[f"feature::custom_landmarking::{row.model_id}_balanced_accuracy_{stat}"] = \
                float(getattr(row, "score_" + stat))
        notes.update(json.loads(row.provenance).get("warnings", []))
    require(set(values) <= set(expected), "Unexpected landmarker predictors")
    if not failures:
        require(set(values) == set(expected), "Missing landmarker predictors")
    return values, failures, sorted(notes)


def compute_dataset(root, entry, config, predictors, feature_id, checkpoint):
    """One isolated dataset, atomic phase checkpoints; never writes pilot results."""
    identity = input_identity(entry, feature_id)
    record = dict(identity=identity, status="running", active_phase="load", phases={}, fold_events=[])
    atomic_json(checkpoint, record)
    started = time.perf_counter()
    try:
        dataset = load_full_dataset(entry["dataset_id"], project_root=root)
        split = load_full_shared_split(entry["dataset_id"], project_root=root, dataset=dataset)
        require(split.metadata["full_registry_protocol_id"] == REGISTRY_ID and
                split.second_stage_seed == 43 and split.fingerprint == identity["dataset_fingerprint"],
                "Loaded split provenance mismatch")
        X, y = outer_train(dataset, split, entry)
        record["train_rows"] = len(X)
        record["train_index_sha256"] = digest_indices(X.index)
        record["outer_train_audit"] = True
        del dataset
        basic = {k: identity[k] for k in ("dataset_source", "dataset_id", "split_id")}
        provenance = dict(identity, input_role="outer_training_only", train_rows=len(X),
                          train_index_sha256=record["train_index_sha256"])
        for namespace in PHASES:
            record["active_phase"] = namespace
            atomic_json(checkpoint, record)
            begin = time.perf_counter()
            expected = [p for p in predictors if p.startswith(f"feature::{namespace}::")]
            phase = dict(status="error", values={}, undefined=[], warnings=[], errors=[])
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    if namespace == "controls":
                        table = batch.extract_controls(X, identity=basic, provenance=provenance)
                    elif namespace == "paper_features":
                        original = extraction._pymfe_input
                        def audited_input(frame):
                            pd.testing.assert_frame_equal(frame, X)
                            data, cats = original(frame)
                            expected_cats = [i for i,n in enumerate(X) if n in entry["categorical_columns"]]
                            require(cats==expected_cats and data.shape==X.shape, "PyMFE prepared input mismatch")
                            record["pymfe_audit"] = dict(rows=len(frame), categorical_indices=cats,
                                train_index_sha256=digest_indices(frame.index))
                            return data,cats
                        summary_audit = {}
                        phase["summary_evidence"] = summary_audit
                        with patch.object(extraction,"_pymfe_input",audited_input), \
                                pymfe_recursion_budget(), audit_pymfe_summaries(summary_audit):
                            table = batch.extract_pymfe(X, y, identity=basic, config=config[namespace],
                                                       source=namespace, provenance=provenance)
                        require("pymfe_audit" in record, "Missing PyMFE train/typing audit")
                    else:
                        with audit_inner_cv(X, y, config["custom_landmarkers"], record["fold_events"],
                                            lambda: atomic_json(checkpoint, record)):
                            table = batch.run_custom_landmarkers(X, y, identity=basic,
                                config=config["custom_landmarkers"], split_provenance=provenance)
                    if namespace == "custom_landmarking":
                        values, failures, notes = landmarker_result(table, expected, record["fold_events"])
                        phase["errors"].extend(failures)
                    else:
                        values, missing, notes = feature_result(table, expected, namespace,
                                                                evidence=phase.get("summary_evidence"))
                        phase["undefined"] = missing
                        if namespace == "controls":
                            require(np.isclose(values["feature::controls::log_n"], math.log(len(X))) and
                                    np.isclose(values["feature::controls::cat_fraction"],
                                               len(entry["categorical_columns"]) / X.shape[1]), "Control train/typing mismatch")
                        else:
                            require(values["feature::paper_features::nr_inst"] == len(X), "PyMFE train size mismatch")
                    phase["values"] = values
                    phase["warnings"] = [
                        dict(message=w, kind=warning_kind(
                            w, namespace=namespace, missing=phase["undefined"],
                            n_classes=y.nunique(), evidence=phase.get("summary_evidence")))
                        for w in sorted(set(notes + [str(w.message) for w in caught]))
                    ]
                    phase["errors"].extend(w for w in phase["warnings"] if w["kind"] in
                                           {"resource_error", "timeout", "unresolved_extractor_warning"})
                    phase["status"] = "ok" if not phase["errors"] else "partial"
            except Exception as exc:
                phase["errors"].append(dict(kind=error_kind(exc), message=f"{type(exc).__name__}: {exc}",
                                            traceback=traceback.format_exc()))
            finally:
                phase["seconds"] = time.perf_counter() - begin
                record["phases"][namespace] = phase
                atomic_json(checkpoint, record)
        record["status"] = "ok" if all(record["phases"][n]["status"] == "ok" for n in PHASES) else "partial"
    except Exception as exc:
        record["error"] = dict(kind=error_kind(exc), message=f"{type(exc).__name__}: {exc}")
        record["status"] = "error"
    record["active_phase"] = None
    record["wall_seconds"] = time.perf_counter() - started
    atomic_json(checkpoint, record)
    return record


def resumable(record, identity, predictors):
    if record.get("identity") != identity:
        raise ValueError("Checkpoint protocol/source/split identity mismatch; use a new run-id")
    if record.get("status") != "ok":
        return False
    phases = record.get("phases", {})
    require(set(phases) == set(PHASES) and all(p["status"] == "ok" and not p["errors"] for p in phases.values()),
            "Invalid successful checkpoint")
    actual = [key for p in phases.values() for key in p["values"]]
    require(len(actual) == len(set(actual)) and set(actual) == set(predictors) and record.get("outer_train_audit") and record.get("pymfe_audit"),
            "Incomplete successful checkpoint")
    require(all(v is None or (isinstance(v, (int,float)) and not isinstance(v,bool) and math.isfinite(v))
                for p in phases.values() for v in p["values"].values()), "Nonfinite/malformed saved value")
    require(all(v is not None for v in phases["custom_landmarking"]["values"].values()), "Missing saved landmarker score")
    events = record["fold_events"]
    require(len(events) == 15 and len({(e["model_id"], e["fold"]) for e in events}) == 15 and
            all(e["fit_status"] == e["score_status"] == "ok" for e in events), "Invalid successful fold audit")
    return True


def checkpoint_for(run_dir, entry, feature_id, predictors):
    folder = run_dir / "checkpoints" / entry["dataset_id"]
    folder.mkdir(parents=True, exist_ok=True)
    identity = input_identity(entry, feature_id)
    files = sorted(folder.glob("*.json"))
    for path in reversed(files):
        record = read_json(path)
        if resumable(record, identity, predictors):
            return path, True
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    return folder / f"{stamp}.json", False


def latest_records(run_dir, entries, feature_id, predictors):
    result = {}
    for entry in entries:
        did = entry["dataset_id"]
        files = sorted((run_dir / "checkpoints" / did).glob("*.json"))
        if files:
            records = [read_json(p) for p in files]
            valid = [r for r in records if resumable(r, input_identity(entry, feature_id), predictors)]
            result[did] = valid[-1] if valid else records[-1]
    return result


def compare_pilot(root, frame, predictors, entries, records):
    old = pd.read_csv(root / PILOT / "pmlb_pilot_meta_features_217.csv", float_precision="round_trip")
    ids = {e["dataset_id"] for e in entries if e["is_development_pilot"]}
    require(set(old.dataset_id) == ids, "Historical pilot dataset IDs differ")
    old = old.set_index("dataset_id")
    current = frame.set_index("dataset_id")
    report = []
    for did in sorted(ids):
        if records.get(did, {}).get("status") != "ok":
            report.append(dict(dataset_id=did, status="not_successfully_recomputed"))
            continue
        a, b = old.loc[did, predictors].to_numpy(dtype=float), current.loc[did, predictors].to_numpy(dtype=float)
        equal = (a == b) | (np.isnan(a) & np.isnan(b))
        close = np.isclose(a, b, rtol=1e-8, atol=1e-10, equal_nan=True)
        report.append(dict(dataset_id=did, exact_count=int(equal.sum()), close_count=int(close.sum()),
                           differences=[dict(predictor=p, historical=float_or_none(x), current=float_or_none(y))
                                        for p, x, y, ok in zip(predictors, a, b, close) if not ok],
                           status="ok" if close.all() else "difference_requires_review"))
    return report


def memory_info():
    try:
        import psutil
        return dict(total_ram_bytes=int(psutil.virtual_memory().total))
    except ImportError:
        pass
    if os.name == "nt":
        try:
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in
                    ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_extended")]
            info = MemoryStatus()
            info.length = ctypes.sizeof(info)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
                return dict(total_ram_bytes=int(info.total_phys), available_ram_bytes=int(info.avail_phys))
        except (AttributeError, OSError):
            pass
    try:
        return dict(total_ram_bytes=int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")))
    except (AttributeError, ValueError, OSError):
        return dict(total_ram_bytes=None)


def write_report(root, run_dir, summary, final):
    # Smoke reports stay in the run directory; the final stage report is only written for --all.
    path = root / "docs/RITA_FULL_META_FEATURES.md" if final else run_dir / "SMOKE_REPORT.md"
    lines = ["# RITA — full meta-features (stage 10)", "", f"Status: **{summary['status']}**", "",
             f"Registry protocol ID: `{REGISTRY_ID}`",
             f"Feature protocol ID: `{summary['feature_protocol_id']}`",
             "Expected datasets: 119",
             f"Selected/attempted: {summary['selected_datasets']}",
             f"Successfully processed: {summary['successful_datasets']}",
             f"Partial/failed/unprocessed: {119-summary['successful_datasets']}",
             "Meta-only features: 207", "Landmarker features: 10", "Total predictors: 217",
             "Expected landmarker fits: 1785",
             f"Successful/failed or interrupted/not attempted fits: {summary['successful_fits']}/{summary['failed_fits']}/{1785-summary['successful_fits']-summary['failed_fits']}",
             f"Undefined feature records: {summary['undefined_features']}",
             f"Meta-only seconds / additional landmarkers seconds: {summary['meta_seconds']:.3f} / {summary['landmarker_seconds']:.3f}",
             f"Hardware: {platform.platform()}, {platform.processor()}, logical CPUs={os.cpu_count()}, RAM={summary['hardware']['memory']}",
             "", "## Leakage audit",
             "Frozen positional outer train only; explicit registry categories on the train copy; no outer validation/test features.",
             "Each successful landmarker fit/scoring call was checked against the existing inner folds; fold-local ColumnTransformer fit audited.",
             "No candidate outcomes or origin flags are predictors. No global imputation.",
             "", "## Pilot reproduction", ""]
    lines += [f"- {r['dataset_id']}: {r['status']}; exact={r.get('exact_count','n/a')}, close={r.get('close_count','n/a')}" for r in summary["pilot_comparison"]]
    lines += ["", "## Failures and missing inputs", ""]
    lines += [f"- {d}: {status}" for d, status in summary["dataset_status"].items() if status != "ok"]
    lines += ["", "## Artifacts and SHA-256", ""]
    lines += [f"- `{k}`: `{v}`" for k,v in summary.get("outputs", {}).items()]
    lines += ["", f"Diagnostics and individual attempts: `{run_dir.relative_to(root).as_posix()}/`.",
              f"Regression tests (manual, not run in batch): {summary['regression_tests']}",
              "", "## Git status", "```"]
    try:
        git = subprocess.run(["git", "status", "-sb"], cwd=root, capture_output=True, text=True)
        git_status = git.stdout.strip() or git.stderr.strip()
    except OSError as exc:
        git_status = str(exc)
    lines += [git_status, "```", "",
              "Created code: scripts/run_pmlb_features_full.py, src/meta_selector/full_features.py, tests/test_full_meta_features.py.",
              "No commit/push performed. Historical pilot export was not overwritten."]
    _atomic(path, lambda p: p.write_text("\n".join(lines)+"\n", encoding="utf-8"))
    return path


def finalize(root, run_dir, registry, predictors, protocol, feature_id, selected, final):
    entries = registry["datasets"]
    records = latest_records(run_dir, entries, feature_id, predictors)
    rows, diagnostics = [], []
    for entry in entries:
        did = entry["dataset_id"]
        rec = records.get(did, {})
        values = {k: v for phase in rec.get("phases", {}).values() for k,v in phase.get("values", {}).items()}
        rows.append(dict(dataset_id=did, split_id="holdout_0", seed=42, dataset_source="pmlb",
                         **{p: values.get(p) for p in predictors}))
        diagnostics.append(dict(identity=input_identity(entry, feature_id), status=rec.get("status", "unprocessed"),
                                **{k:v for k,v in rec.items() if k not in {"identity","status"}}))
    frame = pd.DataFrame(rows, columns=IDENTITY + predictors).sort_values("dataset_id").reset_index(drop=True)
    frame[predictors] = frame[predictors].astype("float64")
    require(frame.shape == (119, 221) and not frame.duplicated(IDENTITY[:3]).any() and
            not np.isinf(frame[predictors].to_numpy()).any(), "Full schema/identity/finite check failed")
    comparison = compare_pilot(root, frame, predictors, entries, records)
    successful = sum(r.get("status") == "ok" for r in records.values())
    events = [e for r in records.values() for e in r.get("fold_events", [])]
    fit_ok = sum(e["fit_status"] == "ok" for e in events)
    fit_fail = sum(e["fit_status"] in {"error","running"} for e in events)
    test_log = root / ".cache/stage10_tests.log"
    log_bytes = test_log.read_bytes() if test_log.exists() else b""
    # Windows PowerShell 5.1 Tee-Object can write UTF-16 with a BOM.
    encoding = "utf-16" if log_bytes.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    test_lines = log_bytes.decode(encoding, errors="replace").strip().splitlines()
    test_line = test_lines[-1] if test_lines else ""
    tests_ok = bool(re.search(r"\b[1-9]\d* passed\b", test_line)) and not re.search(r"\b(?:failed|errors?)\b", test_line)
    test_evidence = ("manual log SHA256="+file_sha256(test_log)+": "+test_line
                     if test_line else "not recorded; run regression tests separately")
    summary = dict(hardware=dict(platform=platform.platform(), cpu=platform.processor(), logical_cpus=os.cpu_count(), memory=memory_info()),
                   regression_tests=test_evidence, status="PASS" if final and successful == 119 and fit_ok == 1785 and fit_fail == 0
                   and all(x["status"] == "ok" for x in comparison) and tests_ok else
                   ("PARTIAL" if successful else "FAIL"),
                   registry_protocol_id=REGISTRY_ID, feature_protocol_id=feature_id,
                   feature_protocol=protocol, expected_datasets=119, selected_datasets=len(selected),
                   successful_datasets=successful, successful_fits=fit_ok, failed_fits=fit_fail,
                   undefined_features=sum(len(p.get("undefined", [])) for r in records.values() for p in r.get("phases",{}).values()),
                   meta_seconds=sum(p["seconds"] for r in records.values() for n,p in r.get("phases",{}).items() if n!="custom_landmarking"),
                   landmarker_seconds=sum(p["seconds"] for r in records.values() for n,p in r.get("phases",{}).items() if n=="custom_landmarking"),
                   dataset_status={r["identity"]["dataset_id"]:r["status"] for r in diagnostics},
                   pilot_comparison=comparison,
                   predictor_columns=predictors, identity_columns=IDENTITY,
                   join_keys=IDENTITY[:3], datasets=[r["identity"] for r in diagnostics])
    if not final:
        summary["status"] = "SMOKE_PASS" if all(records.get(d, {}).get("status")=="ok" for d in selected) and all(
            x["status"]=="ok" for x in comparison if x["dataset_id"] in selected) else "PARTIAL"
    atomic_json(run_dir / "diagnostics.json", diagnostics)
    # Only a complete, audited run can publish the canonical scientific export.
    if summary["status"] == "PASS":
        output = root / OUTPUT
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            previous = read_json(output / "manifest.json")
            require(previous.get("status")=="PASS" and previous.get("feature_protocol_id")==feature_id,
                    "Existing full export has another protocol/status; archive it explicitly")
            for filename, sha in previous["outputs"].items():
                require(file_sha256(output / filename)==sha, "Existing full export checksum mismatch")
            pd.testing.assert_frame_equal(frame,pd.read_parquet(output/"pmlb_full_meta_features_217.parquet"),check_exact=True)
            summary["outputs"] = previous["outputs"]
        else:
            with tempfile.TemporaryDirectory(prefix=".stage10_", dir=output.parent) as temp:
                staging = Path(temp) / "export"
                staging.mkdir()
                csv_path = staging / "pmlb_full_meta_features_217.csv"
                pq_path = staging / "pmlb_full_meta_features_217.parquet"
                _atomic(csv_path, lambda p: frame.to_csv(p, index=False, float_format="%.17g", na_rep="NaN"))
                _atomic(pq_path, lambda p: frame.to_parquet(p, index=False))
                for restored in (pd.read_csv(csv_path, float_precision="round_trip", dtype={p:"float64" for p in predictors}),
                                 pd.read_parquet(pq_path)):
                    pd.testing.assert_frame_equal(frame, restored, check_exact=True)
                atomic_json(staging / "diagnostics.json", diagnostics)
                readme = """# Full PMLB predictors — stage 10

119 rows, 217 numeric predictors and four identity columns. The predictor order
is identical to the historical pilot export; 207 META ONLY + 10 LANDMARKERS.
Join on (dataset_id, split_id, seed); dataset_source=pmlb. Registry groups and
development flags are metadata in manifest.json, not model inputs.
Only frozen outer train is used. Missing mathematically undefined values remain
NaN/null. No global imputation. See diagnostics.json for phase timings, fold
audit, source identity, warnings and missing-value diagnostics.
No candidate results or meta-model labels are included.
"""
                _atomic(staging / "README.md", lambda p: p.write_text(readme,encoding="utf-8"))
                summary["outputs"] = {p.name:file_sha256(p) for p in
                                      (csv_path,pq_path,staging/"diagnostics.json",staging/"README.md")}
                atomic_json(staging / "manifest.json", summary)
                os.replace(staging,output)
    elif final:
        # Keep a partial table separate from the canonical export: no accidental use as a PASS.
        _atomic(run_dir / "partial_217.csv", lambda p: frame.to_csv(p, index=False,float_format="%.17g",na_rep="NaN"))
    atomic_json(run_dir / "summary.json", summary)
    write_report(root, run_dir, summary, final)
    print(f"{summary['status']}: {successful}/119 datasets; fits ok={fit_ok}/1785; diagnostics={run_dir}")
    return summary


def run(root, script, run_id, threads, selected_ids, full, check_only, timeout):
    root = Path(root).resolve()
    registry, config, predictors, protocol, feature_id = frozen_contract(root, threads)
    entries = registry["datasets"]
    lookup = {e["dataset_id"]:e for e in entries}
    require(selected_ids and len(selected_ids) == len(set(selected_ids)) and set(selected_ids) <= set(lookup),
            "Invalid selected registry subset")
    verify_inputs(root, entries if check_only or full else [lookup[d] for d in selected_ids])
    print(f"Preflight PASS: {len(entries) if check_only or full else len(selected_ids)} source/split identities; protocol={feature_id}", flush=True)
    print("Feature environment:", protocol["versions"], flush=True)
    expected_versions = {"numpy":"2.1.2", "pandas":"2.3.3", "scikit-learn":"1.9.1",
                         "pymfe":"0.4.4", "scipy":"1.18.1", "statsmodels":"0.15.0"}
    mismatches = {k: (protocol["versions"].get(k), v) for k,v in expected_versions.items()
                  if protocol["versions"].get(k)!=v}
    require(not mismatches, f"Historical scientific package versions differ (installed, expected): {mismatches}. Do not auto-upgrade; review environment.")
    require(package_version("pyarrow") is not None, "Required pyarrow missing")
    if check_only:
        return 0
    run_dir = root / DERIVED / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = run_dir / "protocol.json"
    if protocol_path.exists():
        require(read_json(protocol_path) == protocol, "Resume protocol changed; choose new run-id")
    else:
        atomic_json(protocol_path, protocol)
    # Exclusive one-writer guard; stale locks require an explicit manual check after a crash.
    lock = run_dir / ".running"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd,"w") as stream:
        stream.write(str(os.getpid()))
    try:
        if full:
            smoke_records = latest_records(run_dir, [lookup[d] for d in SMOKE_IDS], feature_id, predictors)
            require(all(smoke_records.get(d,{}).get("status")=="ok" for d in SMOKE_IDS),
                    "Run --smoke successfully with the same run-id/threads before --all.")
        for i,did in enumerate(selected_ids,1):
            entry = lookup[did]
            checkpoint, reuse = checkpoint_for(run_dir, entry, feature_id, predictors)
            if reuse:
                print(f"[{i}/{len(selected_ids)}] {did}: RESUME OK", flush=True)
                continue
            print(f"[{i}/{len(selected_ids)}] {did}: running", flush=True)
            env = dict(os.environ)
            for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
                env[name] = str(threads)
            args = [sys.executable, "-B", str(script), "--_worker", did,
                    "--_checkpoint", str(checkpoint), "--threads", str(threads)]
            begin = time.perf_counter()
            status = None
            try:
                with checkpoint.with_suffix(".log").open("w",encoding="utf-8") as log:
                    proc = subprocess.run(args,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,
                                          timeout=timeout or None)
                if proc.returncode:
                    tail = checkpoint.with_suffix(".log").read_text(encoding="utf-8",errors="replace")[-8000:]
                    kind = error_kind(tail)
                    status = dict(kind=kind if kind in {"resource_error","timeout"} else "worker_exit",
                                  message=f"Worker exit code {proc.returncode}; see attempt log")
            except subprocess.TimeoutExpired:
                status = dict(kind="timeout",message=f"Dataset exceeded {timeout} seconds; see attempt log")
            if status is not None or not checkpoint.exists():
                rec = read_json(checkpoint) if checkpoint.exists() else dict(identity=input_identity(entry,feature_id),phases={},fold_events=[])
                rec.update(status="error",error=status or dict(kind="worker_exit",message="Missing checkpoint"),
                           wall_seconds=time.perf_counter()-begin)
                atomic_json(checkpoint,rec)
            rec = read_json(checkpoint)
            print(f"  {rec['status']}: {rec.get('wall_seconds',time.perf_counter()-begin):.1f}s",flush=True)
        verify_inputs(root, entries if full else [lookup[d] for d in selected_ids])
        require(frozen_contract(root,threads)[-1] == feature_id, "Feature protocol changed during run")
        summary = finalize(root,run_dir,registry,predictors,protocol,feature_id,selected_ids,full)
        return 0 if summary["status"] in {"PASS","SMOKE_PASS"} else 1
    finally:
        lock.unlink(missing_ok=True)
