"""Static full-pool policy and exact SDK/checkpoint evidence. No model imports."""
import hashlib
import importlib.metadata
import pickletools
from pathlib import Path
import re
import zipfile

import pandas as pd

from meta_selector.artifacts import config_hash
from meta_selector.paths import read_yaml_mapping
from .loader import check_dataset_id
from .shared_pilot import file_sha256


POLICY_VERSION = "pmlb_full_v1"
PROTOCOL = {"random_seed": 42, "validation_fraction": .2, "test_fraction": .2}
SPLIT_ID = "holdout_0"
CATEGORICAL_TYPES = {"binary", "categorical", "nominal", "ordinal"}


def canonical_id(name):
    result = "pmlb_" + re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")
    check_dataset_id(result)
    return result


def is_lfs_pointer(path):
    with Path(path).open("rb") as stream:
        return stream.read(200).startswith(b"version https://git-lfs.github.com/spec/v1")


def checkpoint_integer_metadata(path, fields):
    """Inspect pickle opcodes only. Never unpickle objects or materialize tensors."""
    with zipfile.ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if name.endswith("data.pkl"))
        if archive.getinfo(member).file_size > 2_000_000:
            raise ValueError("Checkpoint metadata exceeds inspection bound")
        operations = list(pickletools.genops(archive.read(member)))
    result = {}
    for i, (_, value, _) in enumerate(operations):
        if isinstance(value, str) and value in fields:
            following = [(op, arg) for op, arg, _ in operations[i + 1:i + 4]
                         if op.name not in {"BINPUT", "LONG_BINPUT", "MEMOIZE"}]
            if following and type(following[0][1]) is int:
                result[value] = following[0][1]
    return result


def inspect_compatibility(root, policy):
    """Check pinned source evidence and locally available exact checkpoint metadata."""
    evidence = {"scientific_limits": policy["model_limits"], "packages": {}, "checkpoints": {},
                "sdk_sources": {}, "wrappers": {}, "models_imported": False}
    for package, version in policy["package_versions"].items():
        try:
            distribution = importlib.metadata.distribution(package)
        except importlib.metadata.PackageNotFoundError:
            evidence["packages"][package] = "not_installed_metadata_only"
            continue
        if distribution.version != version:
            raise ValueError(f"Pinned SDK version mismatch: {package} {distribution.version} != {version}")
        evidence["packages"][package] = version
        for relative, expected in policy["sdk_source_sha256"].get(package, {}).items():
            path = distribution.locate_file(relative)
            if file_sha256(path) != expected:
                raise ValueError(f"Pinned SDK source mismatch: {relative}")
            evidence["sdk_sources"][relative] = expected
    for relative, expected in policy["wrapper_sha256"].items():
        path = root / relative
        if path.exists():
            if file_sha256(path) != expected:
                raise ValueError(f"Candidate wrapper/config changed: {relative}; review eligibility policy")
            evidence["wrappers"][relative] = expected
    for family, spec in policy["checkpoints"].items():
        path = root / spec["path"]
        if not path.exists():
            evidence["checkpoints"][family] = {"status": "not_local_metadata_only", "sha256": spec["sha256"]}
            continue
        if file_sha256(path) != spec["sha256"]:
            raise ValueError(f"Exact checkpoint checksum mismatch: {family}")
        actual = checkpoint_integer_metadata(path, set(spec["integer_metadata"]))
        if actual != spec["integer_metadata"]:
            raise ValueError(f"Exact checkpoint limits mismatch: {family}")
        evidence["checkpoints"][family] = {"status": "verified_local", "sha256": spec["sha256"],
                                            "integer_metadata": actual}
    return evidence


def load_policy(root):
    policy = read_yaml_mapping(root / "config/full_registry_policy.yaml")
    if policy["version"] != POLICY_VERSION or policy["split_protocol"] != PROTOCOL:
        raise ValueError("Unsupported full registry policy/protocol")
    research = read_yaml_mapping(root / "config/research.yaml")
    if research["splits"] != PROTOCOL or research["custom_landmarkers"]["n_splits"] != policy["inner_folds"]:
        raise ValueError("Existing research protocol differs from full registry policy")
    if research["custom_landmarkers"]["max_dense_cells"] != policy["max_dense_cells"]:
        raise ValueError("Existing dense representation guard differs from policy")
    return policy


def effective_types(columns, record, pilot_entry=None):
    declared = record["metadata"].get("features", [])
    pairs = [(str(feature["name"]), feature.get("type")) for feature in declared]
    if len({name for name, _ in pairs}) != len(pairs) or set(name for name, _ in pairs) != set(columns):
        raise ValueError("categorical_metadata_unresolved")
    if any(kind not in CATEGORICAL_TYPES | {"continuous"} for _, kind in pairs):
        raise ValueError("categorical_metadata_unresolved")
    cats = [name for name in columns if dict(pairs)[name] in CATEGORICAL_TYPES]
    if pilot_entry is not None:
        cats = list(pilot_entry["categorical_columns"])
        if not set(cats) <= set(columns) or len(cats) != len(set(cats)):
            raise ValueError("categorical_metadata_unresolved")
    return cats


def verify_alias(alias, canonical):
    """Exact joint (ordered features, target) row multisets, with multiplicities."""
    def normalized(frame):
        X = frame.drop(columns=["target"]).copy()
        X.columns = [f"feature_{i}" for i in range(X.shape[1])]
        X["target"] = frame["target"]
        return X
    left, right = normalized(alias), normalized(canonical)
    if left.shape != right.shape:
        raise ValueError("Declared dataset alias has different dimensions")
    a = left.sort_values(list(left)).reset_index(drop=True)
    b = right.sort_values(list(right)).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    except AssertionError as error:
        raise ValueError("Declared alias differs in feature/target contents") from error
    return {"verified": True, "comparison": "exact_joint_row_multiset_after_positional_header_mapping",
            "n_rows": len(a), "n_features": a.shape[1] - 1, "same_row_order": left.equals(right),
            "joint_values_sha256": hashlib.sha256(a.to_csv(index=False, lineterminator="\n").encode()).hexdigest(),
            "target_counts": {str(k): int(v) for k, v in a.target.value_counts().sort_index().items()}}


def registry_protocol_id(contract):
    """Hash scientific content only. Operational annotations never affect identity."""
    fields = ("dataset_id", "dataset_source", "file_name", "file_sha256", "target_column", "task_type",
              "n_rows", "n_features", "n_classes", "categorical_columns", "origin_group",
              "origin_group_basis", "is_development_pilot", "origin_group_contains_development_pilot",
              "eligibility_policy_version", "split_id", "seed", "second_stage_seed", "split_content_id")
    return config_hash({"schema_version": contract["schema_version"], "policy": contract["policy"],
                        "datasets": [{key: item[key] for key in fields}
                                     for item in sorted(contract["datasets"], key=lambda item: item["dataset_id"])]})
