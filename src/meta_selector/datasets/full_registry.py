"""Objective PMLB audit, explicit freeze, and read-only full experiment inputs."""
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.utils.multiclass import type_of_target
import yaml

from meta_selector.artifacts import _atomic, atomic_json, config_hash, dataset_fingerprint
from meta_selector.paths import DEFAULT_PROJECT_ROOT, read_yaml_mapping
from .full_policy import (POLICY_VERSION, PROTOCOL, SPLIT_ID, canonical_id, effective_types,
                          inspect_compatibility, is_lfs_pointer, load_policy,
                          registry_protocol_id, verify_alias)
from .loader import _check_headers
from .models import Dataset, DatasetMetadata, FileMetadata, ProblemMetadata, SourceMetadata
from .shared_pilot import (PARTS, JOIN_KEYS, SharedSplit, class_counts, contained_path,
                           file_sha256, load_shared_split, read_pilot_manifest, validate_indices)
from .splits import build_split_indices


FULL_REGISTRY = "config/full_datasets.yaml"
FULL_SPLITS = "config/full_splits"
AUDIT_DIRECTORY = "data/derived/full_registry"
ELIGIBLE = {"eligible", "eligible_with_warning"}
CATALOG_HEADER = ["dataset", "rows", "features", "classes", "missing_values", "csv", "existing",
                  "small_n_flag", "large_n_flag", "wide_flag", "source"]


def _root(root):
    return Path(root or DEFAULT_PROJECT_ROOT).resolve()


def discover_pool(root):
    folder = root / "data/PMLB"
    if not folder.is_dir():
        raise ValueError("Missing data/PMLB source pool")
    records, ids = [], set()
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.casefold() != ".csv":
            continue
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("PMLB source symlink escapes source pool")
        materialized = not is_lfs_pointer(path)
        auxiliary = path == folder / "catalog.csv"
        if auxiliary and materialized:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                if next(csv.reader(stream), []) != CATALOG_HEADER:
                    raise ValueError("Known auxiliary catalog has an unexpected schema")
        dataset_id = None if auxiliary else canonical_id(path.stem)
        if dataset_id in ids:
            raise ValueError(f"Canonical ID collision: {dataset_id}")
        if dataset_id is not None:
            ids.add(dataset_id)
        records.append(dict(dataset_id=dataset_id, original_name=path.stem, file_name=path.name,
                            path=path.relative_to(root).as_posix(), file_size_bytes=path.stat().st_size,
                            file_sha256=file_sha256(path), lfs_materialized=materialized,
                            artifact_kind="catalog" if auxiliary else "dataset"))
    if not records:
        raise ValueError("No PMLB CSV files found")
    return records, sum(path.is_dir() for path in folder.rglob("*"))


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    _check_headers(header)
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def _origin(name, policy, pilot):
    matches = [group for group in policy["origin_groups"] if name in group["members"]]
    if len(matches) > 1:
        raise ValueError(f"Overlapping origin groups: {name}")
    if matches:
        return matches[0]["origin_group"], matches[0]["basis"], True
    entry = pilot.get(canonical_id(name))
    if entry:
        return entry["rita_metadata"]["provenance"]["origin_group"], "Existing development pilot provenance", False
    return canonical_id(name), "Singleton placeholder; absence of related tasks has not been established", False


def _base_row(inventory, policy, pilot, development_groups):
    group, basis, related = _origin(inventory["original_name"], policy, pilot)
    return dict(inventory, dataset_source="pmlb", canonical_dataset_id=inventory["dataset_id"],
                task_type=None, target_column=policy["target_column"], n_rows=None, n_columns_total=None,
                n_features=None, n_classes=None, class_counts_json=None, minority_class_count=None,
                majority_class_fraction=None, imbalance_ratio=None, missing_count=None,
                feature_missing_count=None, target_missing_count=None, missing_fraction=None,
                duplicate_rows=None, constant_feature_count=None, numeric_feature_count=None,
                categorical_feature_count=None, dtype_numeric_feature_count=None, mixed_types=None,
                mixed_value_type_columns=[], infinite_feature_count=None, categorical_columns=[],
                column_dtypes_json=None, metadata_sha256=None, typing_basis=None,
                origin_group=group, origin_group_basis=basis,
                origin_group_contains_development_pilot=group in development_groups,
                is_development_pilot=inventory["dataset_id"] in pilot,
                evaluation_role="development_pilot" if inventory["dataset_id"] in pilot else "full_pool",
                eligibility_policy_version=POLICY_VERSION, eligibility="rejected", reason_codes=[], warnings=[],
                split_id=SPLIT_ID, seed=42, second_stage_seed=43, train_size=None, validation_size=None,
                test_size=None, split_class_counts_json=None, dense_ohe_upper_bound_cells=None,
                alias_proof_json=None, related_family=related)


def audit_table(frame, row, metadata_record, policy, *, pilot_entry=None, indices=None):
    """Static measurements and split feasibility only. Does not fit any estimator."""
    row.update(n_rows=len(frame), n_columns_total=len(frame.columns),
               missing_count=int(frame.isna().sum().sum()),
               missing_fraction=float(frame.isna().to_numpy().mean()) if frame.size else 0.,
               duplicate_rows=int(frame.duplicated().sum()),
               column_dtypes_json=json.dumps({str(c): str(t) for c, t in frame.dtypes.items()}, sort_keys=True))
    reasons, warnings = row["reason_codes"], row["warnings"]
    if frame.empty:
        reasons.append("empty_dataset")
    if metadata_record is None:
        reasons.append("ambiguous_task")
    elif metadata_record["metadata"].get("task") != "classification":
        reasons.append("not_classification")
    if row["target_column"] not in frame:
        reasons.append("missing_target")
        return None
    y = frame[row["target_column"]]
    X = frame.drop(columns=[row["target_column"]])
    counts = y.value_counts(dropna=True)
    row.update(n_features=X.shape[1], n_classes=int(y.nunique()), class_counts_json=json.dumps(class_counts(y), sort_keys=True),
               minority_class_count=int(counts.min()) if len(counts) else 0,
               majority_class_fraction=float(counts.max() / len(y)) if len(y) and len(counts) else None,
               imbalance_ratio=float(counts.max() / counts.min()) if len(counts) else None,
               target_missing_count=int(y.isna().sum()), feature_missing_count=int(X.isna().sum().sum()),
               constant_feature_count=int(X.nunique(dropna=True).eq(1).sum()),
               dtype_numeric_feature_count=sum(is_numeric_dtype(dtype) for dtype in X.dtypes))
    if not X.shape[1]:
        reasons.append("no_features")
    if y.isna().any():
        reasons.append("invalid_target")
    if y.nunique() < 2:
        reasons.append("constant_target")
    if not y.isna().any() and len(y):
        try:
            task = type_of_target(y)
        except ValueError:
            task = "unknown"
        if task not in {"binary", "multiclass"}:
            reasons.append("not_classification" if task.startswith("continuous") else "ambiguous_task")
        elif y.nunique() >= 2 and metadata_record and metadata_record["metadata"].get("task") == "classification":
            row["task_type"] = "binary" if y.nunique() == 2 else "multiclass"
    if metadata_record:
        row["metadata_sha256"] = metadata_record["metadata_sha256"]
        try:
            cats = effective_types(list(X), metadata_record, pilot_entry)
            row.update(categorical_columns=cats, categorical_feature_count=len(cats),
                       numeric_feature_count=X.shape[1] - len(cats), mixed_types=bool(cats and len(cats) < X.shape[1]),
                       typing_basis="verified_pilot_override" if pilot_entry else "pinned_pmlb_metadata")
            if any(not is_numeric_dtype(X[c].dtype) for c in X if c not in cats):
                reasons.append("invalid_numeric_feature")
        except ValueError:
            reasons.append("categorical_metadata_unresolved")
        if not metadata_record.get("reviewed_marker", False):
            warnings.append("upstream_metadata_unreviewed")
    numeric = X.select_dtypes(include=np.number)
    row["infinite_feature_count"] = int(np.isinf(numeric.to_numpy(dtype=float)).sum())
    if row["infinite_feature_count"]:
        reasons.append("nonfinite_features")
    row["mixed_value_type_columns"] = [str(c) for c in X if X[c].dtype == object and
                                        len({type(v).__name__ for v in X[c].dropna()}) > 1]
    if row["feature_missing_count"]:
        warnings.append("feature_missing_values")
    if row["duplicate_rows"]:
        warnings.append("duplicate_rows")
    if row["constant_feature_count"]:
        warnings.append("constant_features")
    if row["imbalance_ratio"] is not None and row["imbalance_ratio"] >= 3:
        warnings.append("class_imbalance")
    limits = policy["model_limits"]["tabpfn"]
    if y.nunique() > limits["max_classes"]:
        reasons.append("unsupported_n_classes")
    if X.shape[1] > limits["max_features"]:
        reasons.append("hard_feature_limit")
    # Float test_size is rounded upward in each stage by sklearn. The size
    # incompatibility remains relevant even if rare labels prevent splitting.
    test_size = math.ceil(len(y) * policy["split_protocol"]["test_fraction"])
    validation_size = math.ceil((len(y) - test_size) * (
        policy["split_protocol"]["validation_fraction"] / (1 - policy["split_protocol"]["test_fraction"])))
    if len(y) - test_size - validation_size > limits["max_train_rows"]:
        reasons.append("hard_row_limit")
    can_split = len(counts) >= 2 and not y.isna().any() and row["task_type"] is not None
    if can_split and int(counts.min()) < 3:
        reasons.append("insufficient_class_support")
        can_split = False
    if can_split:
        try:
            indices = indices if indices is not None else build_split_indices(y, policy["split_protocol"])
            validate_indices(indices, len(y))
            distributions = {part: class_counts(y.iloc[indices[part]]) for part in PARTS}
            if any(set(y.iloc[indices[part]].unique()) != set(y.unique()) for part in PARTS):
                raise ValueError("Missing classification label in holdout portion")
            if y.iloc[indices["train"]].value_counts().min() < policy["inner_folds"]:
                raise ValueError("Insufficient outer train class support for configured inner folds")
            row.update(**{part + "_size": len(indices[part]) for part in PARTS},
                       split_class_counts_json=json.dumps(distributions, sort_keys=True))
            if len(indices["train"]) > limits["max_train_rows"]:
                reasons.append("hard_row_limit")
            if len(indices["train"]) > limits["cpu_guard_train_rows"]:
                warnings.append("tabpfn_accelerator_required_by_default_cpu_guard")
            train_categories = X.loc[:, row["categorical_columns"]].iloc[indices["train"]]
            cells = len(indices["train"]) * sum(max(1, train_categories[c].nunique())
                                               for c in row["categorical_columns"])
            row["dense_ohe_upper_bound_cells"] = int(cells)
            if cells > policy["max_dense_cells"]:
                warnings.append("dense_ohe_budget_risk_upper_bound")
        except ValueError:
            reasons.append("insufficient_class_support")
            indices = None
    return indices


def _split_manifest(row, indices, protocol, pilot_entry):
    manifest = dict(schema_version=2, dataset_source="pmlb", dataset_id=row["dataset_id"],
                    split_id=SPLIT_ID, seed=42, second_stage_seed=43, n_rows=row["n_rows"],
                    file_sha256=row["file_sha256"], source_fingerprint=row["file_sha256"],
                    fingerprint_method="sha256_raw_csv_bytes", row_positions=dict(kind="positional", base=0,
                        order="raw_csv_data_rows_after_header_no_filtering"), protocol=protocol,
                    protocol_hash=config_hash(protocol), indices=indices)
    if pilot_entry:
        manifest["pilot_manifest_sha256"] = pilot_entry["shared_manifest_sha256"]
    return manifest


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _entry(row, manifest):
    names = ("dataset_id", "dataset_source", "file_name", "path", "file_sha256", "target_column", "task_type",
             "n_rows", "n_features", "n_classes", "eligibility_policy_version", "categorical_columns",
             "origin_group", "origin_group_basis", "origin_group_contains_development_pilot",
             "is_development_pilot", "evaluation_role", "metadata_sha256", "typing_basis", "eligibility",
             "reason_codes", "warnings", "split_id", "seed", "second_stage_seed")
    return {**{name: row[name] for name in names},
            "shared_manifest": f"{row['dataset_id']}/{SPLIT_ID}.json",
            "shared_manifest_sha256": hashlib.sha256(_json_bytes(manifest)).hexdigest(),
            "split_content_id": config_hash(manifest)}


@dataclass
class FullAudit:
    rows: list[dict]
    inventory: list[dict]
    splits: dict[str, dict]
    contract: dict
    summary: dict

    @property
    def frame(self):
        return pd.DataFrame(self.rows)


def audit_pool(*, project_root=None):
    root = _root(project_root)
    policy = load_policy(root)
    compatibility = inspect_compatibility(root, policy)
    snapshot_path = root / "config/pmlb_metadata.yaml"
    if file_sha256(snapshot_path) != policy["metadata_snapshot_sha256"]:
        raise ValueError("Pinned upstream metadata snapshot changed")
    snapshot = read_yaml_mapping(snapshot_path)
    if snapshot["revision"] != policy["metadata_revision"] or snapshot["target_column"] != policy["target_column"]:
        raise ValueError("PMLB metadata revision/target contract mismatch")
    records = {record["file_name"]: record for record in snapshot["datasets"]}
    if len(records) != len(snapshot["datasets"]):
        raise ValueError("Duplicate metadata source identity")
    catalog = read_pilot_manifest(project_root=root)
    pilot = {entry["dataset_id"]: entry for entry in catalog["datasets"]}
    groups = {_origin(entry["file"][:-4], policy, pilot)[0] for entry in pilot.values()}
    inventory, directories = discover_pool(root)
    rows, splits = [], {}
    for item in inventory:
        if item["artifact_kind"] != "dataset":
            continue
        row = _base_row(item, policy, pilot, groups)
        if row["related_family"]:
            row["warnings"].append("related_dataset_family")
        if not item["lfs_materialized"]:
            row.update(eligibility="unavailable_lfs", reason_codes=["lfs_not_materialized"])
            rows.append(row)
            continue
        path = contained_path(root, item["path"])
        try:
            frame = _read_csv(path)
        except Exception as error:
            row.update(reason_codes=["invalid_csv"], error_message=f"{type(error).__name__}: {error}")
            rows.append(row)
            continue
        pilot_entry = pilot.get(item["dataset_id"])
        indices = None
        if pilot_entry:
            # Validate the approved source and existing manifests before using any pilot indices.
            shared = load_shared_split(item["dataset_id"], SPLIT_ID, seed=42, project_root=root)
            indices = {part: list(getattr(shared, part + "_indices")) for part in PARTS}
        indices = audit_table(frame, row, records.get(item["file_name"]), policy,
                              pilot_entry=pilot_entry, indices=indices)
        if file_sha256(path) != item["file_sha256"]:
            raise ValueError(f"Source changed during audit: {path.name}")
        row["reason_codes"] = sorted(set(row["reason_codes"]))
        row["warnings"] = sorted(set(row["warnings"]))
        row["eligibility"] = "rejected" if row["reason_codes"] else (
            "eligible_with_warning" if row["warnings"] else "eligible")
        if row["eligibility"] in ELIGIBLE:
            if indices is None:
                raise ValueError("Eligible dataset has no verified split")
            splits[item["dataset_id"]] = _split_manifest(row, indices, policy["split_protocol"], pilot_entry)
        rows.append(row)
    by_name = {row["original_name"]: row for row in rows}
    for alias in policy["aliases"]:
        if alias["alias"] not in by_name:
            continue
        row, other = by_name[alias["alias"]], by_name.get(alias["canonical"])
        if not other or not row["lfs_materialized"] or not other["lfs_materialized"]:
            raise ValueError("Cannot verify declared alias against canonical materialized source")
        proof = verify_alias(_read_csv(root / row["path"]), _read_csv(root / other["path"]))
        row.update(canonical_dataset_id=other["dataset_id"], alias_proof_json=json.dumps(proof, sort_keys=True),
                   eligibility="rejected", reason_codes=sorted(set(row["reason_codes"] + ["duplicate_dataset_alias"])))
        splits.pop(row["dataset_id"], None)
    rows.sort(key=lambda row: row["dataset_id"])
    selected = [row for row in rows if row["eligibility"] in ELIGIBLE]
    contract = dict(schema_version=1, frozen=True, join_keys=list(JOIN_KEYS), policy=policy,
                    source_pool="data/PMLB", split_directory=FULL_SPLITS,
                    development_pilot_ids=sorted(pilot),
                    datasets=[_entry(row, splits[row["dataset_id"]]) for row in selected])
    contract["full_registry_protocol_id"] = registry_protocol_id(contract)
    summary = summarize(rows, inventory, directories, contract, compatibility)
    return FullAudit(rows, inventory, splits, contract, summary)


def summarize(rows, inventory, directories, contract, compatibility):
    chosen = [row for row in rows if row["eligibility"] in ELIGIBLE]
    statuses = Counter(row["eligibility"] for row in rows)
    def distribution(field):
        values = [row[field] for row in chosen]
        return dict(min=min(values), median=float(np.median(values)), max=max(values)) if values else None
    def bins(values, low, high, inclusive_low=False):
        return dict(low=sum(v <= low if inclusive_low else v < low for v in values),
                    medium=sum(low < v <= high if inclusive_low else low <= v < high for v in values),
                    high=sum(v > high if inclusive_low else v >= high for v in values))
    return dict(schema_version=1, found_total=len(inventory), dataset_directories=directories,
                datasets_discovered=len(rows), auxiliary_csv_count=sum(i["artifact_kind"] != "dataset" for i in inventory),
                materialized_csv=sum(i["lfs_materialized"] for i in inventory),
                materialized_datasets=sum(r["lfs_materialized"] for r in rows),
                lfs_pointers=[i["path"] for i in inventory if not i["lfs_materialized"]],
                classification=sum(r["task_type"] in {"binary", "multiclass"} for r in rows),
                eligible=len(chosen), eligible_without_warning=statuses["eligible"],
                eligible_with_warning=statuses["eligible_with_warning"], rejected=statuses["rejected"],
                unavailable=statuses["unavailable_lfs"],
                exclusions=[dict(dataset_id=r["dataset_id"], reason_codes=r["reason_codes"],
                                 canonical_dataset_id=r["canonical_dataset_id"]) for r in rows if r["eligibility"] not in ELIGIBLE],
                rejection_reason_counts=dict(sorted(Counter(code for r in rows if r["eligibility"] == "rejected"
                                                            for code in r["reason_codes"]).items())),
                warning_counts=dict(sorted(Counter(code for r in chosen for code in r["warnings"]).items())),
                binary=sum(r["task_type"] == "binary" for r in chosen),
                multiclass=sum(r["task_type"] == "multiclass" for r in chosen),
                rows=distribution("n_rows"), features=distribution("n_features"), classes=distribution("n_classes"),
                missing_fraction=distribution("missing_fraction"), imbalance_ratio=distribution("imbalance_ratio"),
                categorical_feature_counts=distribution("categorical_feature_count"),
                missing_value_datasets=sum(bool(r["feature_missing_count"]) for r in chosen),
                imbalanced_datasets=sum(r["imbalance_ratio"] >= 3 for r in chosen),
                categorical_datasets=sum(r["categorical_feature_count"] > 0 for r in chosen),
                mixed_datasets=sum(bool(r["mixed_types"]) for r in chosen),
                diversity=dict(size=bins([r["n_rows"] for r in chosen], 1000, 10000),
                    dimensionality=bins([r["n_features"] for r in chosen], 20, 100, True),
                    imbalance=bins([r["imbalance_ratio"] for r in chosen], 3, 10),
                    feature_kind=dict(numeric=sum(r["categorical_feature_count"] == 0 for r in chosen),
                        categorical=sum(r["numeric_feature_count"] == 0 for r in chosen),
                        mixed=sum(bool(r["mixed_types"]) for r in chosen))),
                origin_groups=len({r["origin_group"] for r in chosen}),
                development_pilot_count=sum(r["is_development_pilot"] for r in chosen),
                development_related_count=sum(r["origin_group_contains_development_pilot"] for r in chosen),
                full_registry_protocol_id=contract["full_registry_protocol_id"],
                audit_content_id=config_hash(dict(inventory=inventory, rows=rows)), model_compatibility=compatibility,
                models_run=False, meta_features_extracted=False, landmarkers_run=False, meta_model_trained=False)


def write_audit(audit, *, project_root=None):
    root = _root(project_root)
    folder = root / AUDIT_DIRECTORY
    _atomic(folder / "pmlb_dataset_audit.parquet", lambda path: audit.frame.to_parquet(path, index=False))
    atomic_json(folder / "inventory.json", audit.inventory)
    atomic_json(folder / "summary.json", audit.summary)


def freeze_registry(audit, *, project_root=None):
    root = _root(project_root)
    if registry_protocol_id(audit.contract) != audit.contract["full_registry_protocol_id"]:
        raise ValueError("Scientific contract changed after audit")
    expected_pilot = set(audit.contract["development_pilot_ids"])
    included_pilot = {row["dataset_id"] for row in audit.rows if row["is_development_pilot"] and row["eligibility"] in ELIGIBLE}
    if included_pilot != expected_pilot:
        raise ValueError("STOP: development pilot exclusion contradicts scientific continuity")
    if not audit.contract["datasets"]:
        raise ValueError("Cannot freeze an empty scientific registry")
    # Recheck source identity and existing files before writing any tracked artifact.
    current_inventory, _ = discover_pool(root)
    if current_inventory != audit.inventory:
        raise ValueError("Source pool changed since audit; rerun --audit")
    if load_policy(root) != audit.contract["policy"]:
        raise ValueError("Policy changed since audit")
    path = root / FULL_REGISTRY
    if path.exists():
        existing = read_full_registry(project_root=root)
        if existing != audit.contract:
            raise ValueError("Frozen registry differs: new protocol version and downstream recomputation required")
    for item in audit.contract["datasets"]:
        manifest = audit.splits[item["dataset_id"]]
        if config_hash(manifest) != item["split_content_id"]:
            raise ValueError("Split changed after scientific identity was computed")
        if item["is_development_pilot"]:
            shared = load_shared_split(item["dataset_id"], SPLIT_ID, seed=42, project_root=root)
            if manifest["indices"] != {part: list(getattr(shared, part + "_indices")) for part in PARTS}:
                raise ValueError("STOP: full indices differ from development pilot")
        target = contained_path(root / FULL_SPLITS, item["shared_manifest"])
        payload = _json_bytes(manifest)
        if target.exists() and target.read_bytes() != payload:
            raise ValueError("Existing full split differs; preserved without overwrite")
    for item in audit.contract["datasets"]:
        target = contained_path(root / FULL_SPLITS, item["shared_manifest"])
        if not target.exists():
            _atomic(target, lambda temporary, value=audit.splits[item["dataset_id"]]: temporary.write_bytes(_json_bytes(value)))
    if not path.exists():
        _atomic(path, lambda temporary: temporary.write_text(
            yaml.safe_dump(audit.contract, sort_keys=False, allow_unicode=True), encoding="utf-8"))
    for item in audit.contract["datasets"]:
        load_full_shared_split(item["dataset_id"], project_root=root)
    return audit.contract


def read_full_registry(*, project_root=None):
    root = _root(project_root)
    contract = read_yaml_mapping(root / FULL_REGISTRY)
    if contract.get("schema_version") != 1 or contract.get("frozen") is not True or contract.get("join_keys") != list(JOIN_KEYS):
        raise ValueError("Unsupported/unfrozen full dataset registry")
    entries = contract["datasets"]
    if not entries or len({item["dataset_id"] for item in entries}) != len(entries):
        raise ValueError("Full registry dataset IDs must be nonempty and unique")
    if registry_protocol_id(contract) != contract["full_registry_protocol_id"]:
        raise ValueError("Frozen registry protocol ID mismatch")
    for item in entries:
        if (item["dataset_source"] != "pmlb" or item["split_id"] != SPLIT_ID
                or type(item["seed"]) is not int or item["seed"] != 42 or item["second_stage_seed"] != 43
                or item["eligibility"] not in ELIGIBLE or item["eligibility_policy_version"] != POLICY_VERSION):
            raise ValueError("Full registry identity/source/seed mismatch")
    if set(contract["development_pilot_ids"]) != {item["dataset_id"] for item in entries if item["is_development_pilot"]}:
        raise ValueError("Development pilot flags/list mismatch")
    return contract


def _full_entry(root, dataset_id):
    for entry in read_full_registry(project_root=root)["datasets"]:
        if entry["dataset_id"] == dataset_id:
            return entry
    raise ValueError(f"Dataset not in frozen full registry: {dataset_id}")


@dataclass
class FullDataset(Dataset):
    dataset_source: str
    split_id: str
    seed: int
    categorical_columns: tuple[str, ...]
    fingerprint: str
    origin_group: str
    is_development_pilot: bool


def load_full_dataset(dataset_id, *, project_root=None):
    root = _root(project_root)
    item = _full_entry(root, dataset_id)
    path = contained_path(root, item["path"])
    if not path.is_relative_to(root / "data/PMLB") or path.name != item["file_name"] or file_sha256(path) != item["file_sha256"]:
        raise ValueError("Frozen dataset source identity mismatch")
    frame = _read_csv(path)
    X, y = frame.drop(columns=[item["target_column"]]), frame[item["target_column"]]
    if (len(frame), X.shape[1], y.nunique()) != (item["n_rows"], item["n_features"], item["n_classes"]):
        raise ValueError("Frozen dataset dimensions/classes mismatch")
    cats = tuple(item["categorical_columns"])
    if y.isna().any() or len(cats) != len(set(cats)) or not set(cats) <= set(X):
        raise ValueError("Frozen target/categorical metadata invalid")
    metadata = DatasetMetadata(dataset_id, path.stem, "classification", item["target_column"],
        SourceMetadata("pmlb", f"https://github.com/EpistasisLab/pmlb/tree/{read_full_registry(project_root=root)['policy']['metadata_revision']}/datasets/{path.stem}", path.stem),
        FileMetadata(path.name, "csv", sha256=item["file_sha256"]), ProblemMetadata(item["task_type"]),
        "Canonical CSV values/order; categorical semantics are explicit metadata, not dtype inference.", cats)
    return FullDataset(dataset_id, X, y, metadata, "pmlb", SPLIT_ID, 42, cats, item["file_sha256"],
                       item["origin_group"], item["is_development_pilot"])


def load_full_shared_split(dataset_id, split_id=SPLIT_ID, *, seed=42, project_root=None, dataset=None):
    root = _root(project_root)
    item = _full_entry(root, dataset_id)
    if split_id != SPLIT_ID or type(seed) is not int or seed != 42:
        raise ValueError("Full split_id/seed mismatch")
    path = contained_path(root / FULL_SPLITS, item["shared_manifest"])
    if file_sha256(path) != item["shared_manifest_sha256"]:
        raise ValueError("Frozen split manifest SHA256 mismatch")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if config_hash(manifest) != item["split_content_id"]:
        raise ValueError("Frozen split content mismatch")
    if (manifest["dataset_id"], manifest["dataset_source"], manifest["split_id"], manifest["seed"],
        manifest["second_stage_seed"], manifest["n_rows"], manifest["file_sha256"], manifest["source_fingerprint"]) != (
        dataset_id, "pmlb", SPLIT_ID, 42, 43, item["n_rows"], item["file_sha256"], item["file_sha256"]):
        raise ValueError("Frozen split identity/source fingerprint mismatch")
    if (manifest["schema_version"] != 2 or manifest["fingerprint_method"] != "sha256_raw_csv_bytes"
            or manifest["row_positions"] != dict(kind="positional", base=0, order="raw_csv_data_rows_after_header_no_filtering")
            or manifest["protocol"] != PROTOCOL or manifest["protocol_hash"] != config_hash(PROTOCOL)):
        raise ValueError("Frozen split protocol mismatch")
    current = load_full_dataset(dataset_id, project_root=root)
    if dataset is not None and (not dataset.X.equals(current.X) or not dataset.y.equals(current.y)
                                or dataset.dataset_id != dataset_id or dataset.fingerprint != current.fingerprint):
        raise ValueError("Dataset modified before shared slicing")
    indices = manifest["indices"]
    validate_indices(indices, len(current.y))
    if any(set(current.y.iloc[indices[part]].unique()) != set(current.y.unique()) for part in PARTS):
        raise ValueError("Frozen split lacks a classification label")
    return SharedSplit(dataset_id, SPLIT_ID, 42, 43, *(tuple(indices[part]) for part in PARTS),
        "pmlb", item["file_sha256"], False, None,
        dict(reader_dataframe_fingerprint=dataset_fingerprint(current), original_manifest=manifest,
             class_counts={part: class_counts(current.y.iloc[indices[part]]) for part in PARTS},
             full_registry_protocol_id=read_full_registry(project_root=root)["full_registry_protocol_id"],
             origin_group=item["origin_group"], is_development_pilot=item["is_development_pilot"]))
