"""Static audit/freeze tests. No estimator, extractor or inner CV runs."""
import builtins
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from meta_selector.artifacts import config_hash
from meta_selector.datasets.full_policy import (PROTOCOL, canonical_id, effective_types,
    is_lfs_pointer, registry_protocol_id, verify_alias)
from meta_selector.datasets.full_registry import (FULL_REGISTRY, FULL_SPLITS, _base_row,
    audit_pool, audit_table, discover_pool, freeze_registry, load_full_dataset,
    load_full_shared_split, read_full_registry, write_audit)
from meta_selector.datasets.models import Dataset
from meta_selector.datasets.shared_pilot import file_sha256, read_pilot_manifest, validate_indices
from meta_selector.datasets.splits import build_split_indices, make_split
from meta_selector.paths import DEFAULT_PROJECT_ROOT as ROOT


def save_yaml(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def example_frame():
    return pd.DataFrame(dict(code=[0, 1, 2] * 40, quantity=np.arange(120), target=[0, 1] * 60))


def upstream(name, frame, task="classification"):
    meta = dict(dataset=name, task=task, target=dict(type="binary"), features=[
        dict(name=c, type="categorical" if c == "code" else "continuous") for c in frame if c != "target"])
    return dict(original_name=name, file_name=name + ".csv", metadata=meta,
                metadata_sha256=hashlib.sha256(json.dumps(meta).encode()).hexdigest(), reviewed_marker=True)


@pytest.fixture
def project(tmp_path):
    (tmp_path / "data/PMLB").mkdir(parents=True)
    (tmp_path / "config").mkdir()
    shutil.copyfile(ROOT / "config/research.yaml", tmp_path / "config/research.yaml")
    policy = yaml.safe_load((ROOT / "config/full_registry_policy.yaml").read_text())
    policy.update(origin_groups=[], aliases=[])
    entries, records = [], []
    for i in range(10):
        name, dataset_id = f"test_{i}", f"pmlb_test_{i}"
        frame = example_frame()
        path = tmp_path / "data/PMLB" / f"{name}.csv"
        frame.to_csv(path, index=False)
        digest = file_sha256(path)
        indices = build_split_indices(frame.target, PROTOCOL)
        manifest = dict(schema_version=1, fingerprint_version=2, dataset_source="local", dataset_id=dataset_id,
            split_id="holdout_0", dataset_fingerprint="a" * 64, protocol=PROTOCOL,
            protocol_hash=config_hash(PROTOCOL), indices=indices)
        target = tmp_path / "config/pilot_splits" / dataset_id / "holdout_0.json"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(manifest))
        meta = dict(dataset_id=dataset_id, name=name, task_type="classification", target="target",
            source=dict(type="pmlb", url="https://example.invalid", external_id=name),
            file=dict(name=path.name, sha256=digest, separator=",", encoding="utf-8"),
            problem=dict(type="binary"), categorical_columns=["code"], provenance=dict(origin_group=dataset_id))
        entries.append(dict(dataset_id=dataset_id, file=path.name, target="target", dataset_source="pmlb",
            fingerprint_method="sha256_raw_csv_bytes", fingerprint=digest, n_rows=120, n_features=2, n_classes=2,
            split_id="holdout_0", seed=42, second_stage_seed=43, categorical_columns=["code"],
            rita_metadata=meta, rita_dataset_source="local", rita_fingerprint_present=True,
            rita_dataset_fingerprint="a" * 64, protocol_hash=config_hash(PROTOCOL),
            shared_manifest=f"{dataset_id}/holdout_0.json", shared_manifest_sha256=file_sha256(target),
            split_sizes={part: len(values) for part, values in indices.items()}))
        records.append(upstream(name, frame))
    save_yaml(tmp_path / "config/pilot_datasets.yaml", dict(schema_version=1, join_keys=["dataset_id", "split_id", "seed"],
        row_positions=dict(kind="positional", base=0, order="raw_csv_data_rows_after_header_no_filtering"), datasets=entries))
    save_yaml(tmp_path / "config/pmlb_metadata.yaml", dict(schema_version=1, revision=policy["metadata_revision"],
        target_column="target", datasets=records))
    policy["metadata_snapshot_sha256"] = file_sha256(tmp_path / "config/pmlb_metadata.yaml")
    save_yaml(tmp_path / "config/full_registry_policy.yaml", policy)
    return tmp_path


def append_dataset(root, name, frame=None, *, task="classification", payload=None):
    frame = example_frame() if frame is None else frame
    path = root / "data/PMLB" / (name + ".csv")
    if payload is None:
        frame.to_csv(path, index=False)
    else:
        path.write_bytes(payload)
    snapshot = yaml.safe_load((root / "config/pmlb_metadata.yaml").read_text())
    snapshot["datasets"].append(upstream(name, frame, task))
    save_yaml(root / "config/pmlb_metadata.yaml", snapshot)
    policy = yaml.safe_load((root / "config/full_registry_policy.yaml").read_text())
    policy["metadata_snapshot_sha256"] = file_sha256(root / "config/pmlb_metadata.yaml")
    save_yaml(root / "config/full_registry_policy.yaml", policy)


def inspect(frame, *, task="classification", policy=None):
    policy = copy.deepcopy(policy or yaml.safe_load((ROOT / "config/full_registry_policy.yaml").read_text()))
    item = dict(dataset_id="pmlb_unit", original_name="unit", file_name="unit.csv", path="data/PMLB/unit.csv",
                lfs_materialized=True, file_sha256="a" * 64, artifact_kind="dataset", file_size_bytes=100)
    row = _base_row(item, policy, {}, set())
    indices = audit_table(frame, row, upstream("unit", frame, task), policy)
    return row, indices


def test_discovery_all_files_and_auxiliary_catalog(project):
    (project / "data/PMLB/catalog.csv").write_text(
        "dataset,rows,features,classes,missing_values,csv,existing,small_n_flag,large_n_flag,wide_flag,source\n")
    inventory, directories = discover_pool(project)
    assert len(inventory) == 11 and directories == 0
    assert {r["file_name"] for r in inventory} == {p.name for p in (project / "data/PMLB").glob("*.csv")}
    assert sum(r["artifact_kind"] == "catalog" for r in inventory) == 1
    assert len({r["dataset_id"] for r in inventory if r["dataset_id"]}) == 10


def test_lfs_pointer_not_parsed_as_csv(project):
    append_dataset(project, "pointer", payload=b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"a" * 64 + b"\nsize 100\n")
    assert is_lfs_pointer(project / "data/PMLB/pointer.csv")
    assert not is_lfs_pointer(project / "data/PMLB/test_0.csv")
    row = next(r for r in audit_pool(project_root=project).rows if r["dataset_id"] == "pmlb_pointer")
    assert row["eligibility"] == "unavailable_lfs" and row["n_rows"] is None
    assert row["reason_codes"] == ["lfs_not_materialized"]


def test_canonical_ids_and_case_collision(project):
    assert canonical_id("GAMETES_0.4") == "pmlb_gametes_0_4"
    assert canonical_id("parity5+5") == "pmlb_parity5_5"
    assert canonical_id("Hill_Valley_without_noise") == "pmlb_hill_valley_without_noise"
    assert canonical_id("TEST_0") == canonical_id("test_0")
    # Case-only filenames cannot coexist on the default macOS filesystem.
    shutil.copyfile(project / "data/PMLB/test_0.csv", project / "data/PMLB/test-0.csv")
    with pytest.raises(ValueError, match="collision"):
        discover_pool(project)


@pytest.mark.parametrize("kind,reason", [
    ("regression", "not_classification"), ("continuous", "not_classification"),
    ("constant", "constant_target"), ("missing", "invalid_target"), ("absent", "missing_target"),
    ("empty", "empty_dataset"), ("rare", "insufficient_class_support"), ("small_train", "insufficient_class_support")])
def test_target_task_and_class_support(kind, reason):
    frame = example_frame()
    if kind == "continuous": frame["target"] = np.linspace(.001, .999, len(frame))
    if kind == "constant": frame["target"] = 0
    if kind == "missing":
        frame["target"] = frame.target.astype(float)
        frame.loc[0, "target"] = np.nan
    if kind == "absent": frame = frame.rename(columns={"target": "last_column_is_not_a_contract"})
    if kind == "empty": frame = frame.iloc[:0]
    if kind == "rare": frame["target"] = [0] * 118 + [1] * 2
    if kind == "small_train": frame["target"] = [0] * 116 + [1] * 4
    row, _ = inspect(frame, task="regression" if kind == "regression" else "classification")
    assert reason in row["reason_codes"]


@pytest.mark.parametrize("multiclass", [False, True])
def test_counts_missing_categories_and_binary_multiclass(multiclass):
    frame = example_frame()
    if multiclass: frame["target"] = [0, 1, 2] * 40
    frame["quantity"] = frame.quantity.astype(float)
    frame.loc[0, "quantity"] = np.nan
    row, indices = inspect(frame)
    assert not row["reason_codes"] and indices
    assert row["task_type"] == ("multiclass" if multiclass else "binary")
    assert (row["n_rows"], row["n_columns_total"], row["n_features"], row["n_classes"]) == (120, 3, 2, 3 if multiclass else 2)
    assert row["missing_count"] == row["feature_missing_count"] == 1 and row["missing_fraction"] == 1 / 360
    assert row["categorical_feature_count"] == row["numeric_feature_count"] == 1
    assert row["mixed_types"] and row["categorical_columns"] == ["code"]
    assert json.loads(row["class_counts_json"]) == ({"0": 40, "1": 40, "2": 40} if multiclass else {"0": 60, "1": 60})


def test_semantic_typing_not_dtype_and_pilot_override():
    record = upstream("unit", example_frame())
    assert effective_types(["code", "quantity"], record) == ["code"]
    assert effective_types(["code", "quantity"], record, {"categorical_columns": []}) == []
    record["metadata"]["features"][0].update(name=0, type="nominal")
    assert effective_types(["0", "quantity"], record) == ["0"]
    with pytest.raises(ValueError, match="unresolved"):
        effective_types(["wrong", "quantity"], record)


@pytest.mark.parametrize("limit,expected", [("max_features", "hard_feature_limit"),
    ("max_train_rows", "hard_row_limit"), ("max_classes", "unsupported_n_classes")])
def test_hard_guards_versus_warnings(limit, expected):
    policy = yaml.safe_load((ROOT / "config/full_registry_policy.yaml").read_text())
    policy["model_limits"]["tabpfn"][limit] = 1
    assert expected in inspect(example_frame(), policy=policy)[0]["reason_codes"]


def test_reason_order_deterministic_and_no_quality_selection(project):
    append_dataset(project, "regression", task="regression")
    one, two = audit_pool(project_root=project), audit_pool(project_root=project)
    assert one.rows == two.rows and one.summary == two.summary
    assert not (project / FULL_REGISTRY).exists()
    assert all(r["reason_codes"] == sorted(set(r["reason_codes"])) for r in one.rows)
    assert all(not any(s in k for s in ["balanced_accuracy", "roc_auc", "winner", "runtime"]) for r in one.rows for k in r)


def test_pure_split_matches_old_api_and_partition(project):
    audit = audit_pool(project_root=project)
    for row in audit.rows:
        manifest = audit.splits[row["dataset_id"]]
        indices = manifest["indices"]
        y = pd.read_csv(project / row["path"]).target
        assert indices == build_split_indices(y, PROTOCOL) == build_split_indices(y, PROTOCOL)
        validate_indices(indices, len(y))
        assert sum(map(len, indices.values())) == len(y)
        assert set(indices["train"]).isdisjoint(indices["validation"])
        assert set(indices["train"]).isdisjoint(indices["test"])
        assert set(indices["validation"]).isdisjoint(indices["test"])
        assert all(set(y.iloc[part]) == {0, 1} for part in indices.values())
        assert (manifest["seed"], manifest["second_stage_seed"], manifest["split_id"]) == (42, 43, "holdout_0")
    frame = example_frame()
    dataset = Dataset("unit", frame.drop(columns="target"), frame.target, None)
    (project / "config/project.yaml").write_text("paths:\n  splits: data/splits\n  derived: data/derived\n")
    assert make_split(dataset, root=project, protocol=PROTOCOL)["indices"] == build_split_indices(frame.target, PROTOCOL)


def test_freeze_pilot_indices_preserved_and_idempotent(project):
    protected = {p: p.read_bytes() for folder in ["data/PMLB", "config/pilot_splits"]
                 for p in (project / folder).rglob("*") if p.is_file()}
    audit = audit_pool(project_root=project)
    assert audit.summary["development_pilot_count"] == 10
    assert len({r["dataset_id"] for r in audit.contract["datasets"]}) == 10
    freeze_registry(audit, project_root=project)
    frozen = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (project / "config").rglob("*") if p.is_file()}
    freeze_registry(audit, project_root=project)
    assert frozen == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in frozen}
    for entry in read_pilot_manifest(project_root=project)["datasets"]:
        old = json.loads((project / "config/pilot_splits" / entry["shared_manifest"]).read_text())
        new = json.loads((project / FULL_SPLITS / entry["shared_manifest"]).read_text())
        assert old["indices"] == new["indices"]
    assert all(p.read_bytes() == value for p, value in protected.items())


def test_full_reader_raw_values_and_slicing(project):
    freeze_registry(audit_pool(project_root=project), project_root=project)
    dataset = load_full_dataset("pmlb_test_0", project_root=project)
    assert dataset.metadata.categorical_columns == dataset.categorical_columns == ("code",)
    assert dataset.X.code.dtype.kind == "i" and dataset.is_development_pilot
    shared = load_full_shared_split(dataset.dataset_id, project_root=project)
    X, y = shared.portion(dataset, "train")
    assert X.index.tolist() == list(shared.train_indices) and y.index.equals(X.index)
    dataset.X.iloc[0, 0] += 100
    with pytest.raises(ValueError, match="modified"):
        load_full_shared_split(dataset.dataset_id, dataset=dataset, project_root=project)
    with pytest.raises(ValueError, match="modified"):
        shared.portion(dataset, "train")
    with pytest.raises(ValueError, match="split_id/seed"):
        load_full_shared_split(dataset.dataset_id, seed=True, project_root=project)


def test_origin_and_development_related_flag(project):
    append_dataset(project, "related")
    path = project / "config/full_registry_policy.yaml"
    policy = yaml.safe_load(path.read_text())
    policy["origin_groups"] = [dict(origin_group="pmlb_test_0", members=["test_0", "related"], basis="Fixture family")]
    save_yaml(path, policy)
    related = next(r for r in audit_pool(project_root=project).rows if r["original_name"] == "related")
    assert related["eligibility"] == "eligible_with_warning" and related["origin_group_contains_development_pilot"]
    assert not related["is_development_pilot"] and related["origin_group"] == "pmlb_test_0"


def test_alias_exact_joint_values_with_target():
    frame = example_frame()
    other = frame.iloc[::-1].rename(columns={"code": "other_code", "quantity": "other_quantity"}).reset_index(drop=True)
    proof = verify_alias(frame, other)
    assert proof["verified"] and not proof["same_row_order"] and proof["n_rows"] == 120
    other.loc[0, "target"] = 1 - other.loc[0, "target"]
    with pytest.raises(ValueError, match="feature/target"):
        verify_alias(frame, other)


def test_alias_rejected_canonical_retained(project):
    append_dataset(project, "alias", frame=example_frame().iloc[::-1])
    path = project / "config/full_registry_policy.yaml"
    policy = yaml.safe_load(path.read_text())
    policy["aliases"] = [dict(alias="alias", canonical="test_0")]
    save_yaml(path, policy)
    audit = audit_pool(project_root=project)
    row = next(r for r in audit.rows if r["original_name"] == "alias")
    assert row["reason_codes"] == ["duplicate_dataset_alias"] and row["canonical_dataset_id"] == "pmlb_test_0"
    assert "pmlb_alias" not in audit.splits and len(audit.contract["datasets"]) == 10


def test_digest_stable_and_tracks_science(project):
    contract = audit_pool(project_root=project).contract
    original = registry_protocol_id(contract)
    contract.update(timestamp="tomorrow", absolute_path="/different/machine")
    contract["datasets"][0].update(timestamp="another day", path="/another/machine/data.csv")
    assert registry_protocol_id(contract) == original
    contract["datasets"][0]["origin_group"] = "other"
    assert registry_protocol_id(contract) != original


def test_audit_rerun_determinism_no_frozen_writes(project):
    audit = audit_pool(project_root=project)
    freeze_registry(audit, project_root=project)
    protected = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (project / "config").rglob("*") if p.is_file()}
    write_audit(audit, project_root=project)
    output = project / "data/derived/full_registry/pmlb_dataset_audit.parquet"
    original = output.read_bytes()
    again = audit_pool(project_root=project)
    write_audit(again, project_root=project)
    assert again.summary == audit.summary and output.read_bytes() == original
    assert protected == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in protected}


def test_tampered_frozen_manifest_rejected(project):
    audit = audit_pool(project_root=project)
    freeze_registry(audit, project_root=project)
    path = project / FULL_SPLITS / "pmlb_test_0/holdout_0.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA256"):
        load_full_shared_split("pmlb_test_0", project_root=project)
    with pytest.raises(ValueError, match="preserved"):
        freeze_registry(audit, project_root=project)


def test_source_changed_before_freeze(project):
    audit = audit_pool(project_root=project)
    append_dataset(project, "new")
    with pytest.raises(ValueError, match="pool changed"):
        freeze_registry(audit, project_root=project)
    assert not (project / FULL_REGISTRY).exists()


def test_freeze_stops_if_pilot_excluded(project):
    audit = audit_pool(project_root=project)
    audit.rows[0]["eligibility"] = "rejected"
    with pytest.raises(ValueError, match="development pilot exclusion"):
        freeze_registry(audit, project_root=project)


def test_new_contract_does_not_replace_frozen(project):
    freeze_registry(audit_pool(project_root=project), project_root=project)
    path = project / FULL_REGISTRY
    original = path.read_bytes()
    append_dataset(project, "new")
    with pytest.raises(ValueError, match="Frozen registry differs"):
        freeze_registry(audit_pool(project_root=project), project_root=project)
    assert path.read_bytes() == original


def test_no_models_extractors_imported(project, monkeypatch):
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"tabpfn", "tabicl", "lightgbm", "pymfe", "torch"}:
            pytest.fail(f"Forbidden model/extractor import: {name}")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    assert audit_pool(project_root=project).summary["eligible"] == 10


def test_cli_modes(project):
    script = ROOT / "scripts/build_full_dataset_registry.py"
    for flag in ["--audit", "--freeze"]:
        result = subprocess.run([sys.executable, str(script), flag, "--project-root", str(project)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert (project / FULL_REGISTRY).exists() == (flag == "--freeze")


def test_real_pool_metadata_coverage_and_pilot_ids():
    records = yaml.safe_load((ROOT / "config/pmlb_metadata.yaml").read_text())["datasets"]
    inventory, _ = discover_pool(ROOT)
    assert {r["file_name"] for r in records} == {r["file_name"] for r in inventory if r["artifact_kind"] == "dataset"}
    pilot = read_pilot_manifest(project_root=ROOT)
    assert len(pilot["datasets"]) == 10
    assert all(item["dataset_id"] == canonical_id(item["file"][:-4]) for item in pilot["datasets"])
    assert verify_alias(pd.read_csv(ROOT / "data/PMLB/chess.csv"), pd.read_csv(ROOT / "data/PMLB/kr_vs_kp.csv"))["verified"]
