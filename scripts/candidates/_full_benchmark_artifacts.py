"""Full benchmark identities and audited artifacts, reusing stage-7 success checks."""
import gc
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import shutil
import time
from types import SimpleNamespace

import pandas as pd

from _isolated_candidates import MODELS
from _full_pilot_artifacts import FullPilotArtifacts, PRIOR, provenance, finite
from meta_selector.artifacts import _atomic, atomic_json, config_hash, upsert_table
from meta_selector.candidates import CandidateResult, PilotCandidateRunner
from meta_selector.candidates.priortune import (PORTFOLIO_PIN, TRIAL_KEYS, effective_parameters,
                                               load_portfolio, selection_rule)
from meta_selector.datasets.full_registry import read_full_registry, load_full_dataset, load_full_shared_split
from meta_selector.datasets.shared_pilot import file_sha256
from meta_selector.paths import read_yaml_mapping
from _full_benchmark_execution import clean_json

REGISTRY_ID = "2330d347b8aa1b610575d3430cd5ca4d7f484d291972ff1ca342df75cbd2c2d2"
KEYS = ["dataset_id", "split_id", "seed", "model_family", "variant"]


def scope(root):
    registry = read_full_registry(project_root=root)
    entries = registry["datasets"]
    if (registry["full_registry_protocol_id"] != REGISTRY_ID or len(entries) != 119
        or sum(r["task_type"] == "binary" for r in entries) != 67
        or len({r["origin_group"] for r in entries}) != 91
        or sum(r["is_development_pilot"] for r in entries) != 10
        or sum(r["origin_group_contains_development_pilot"] for r in entries) != 13):
        raise ValueError("Frozen full benchmark scope mismatch")
    return registry


class BenchmarkArtifacts(FullPilotArtifacts):
    def __init__(self, root, output):
        self.root, self.output = root, output
        self.table = output / "candidate_results.parquet"
        self.trials_path = output / "priortune_validation_trials.parquet"
        self.policy = read_yaml_mapping(root / "config/candidates/full_benchmark.yaml")
        self.registry = scope(root)
        pre = json.loads((output / "preflight.json").read_text())
        if not pre["all_ready"] or pre["requested_device"] != "auto":
            raise ValueError("Native preflight required")
        self.python = platform.python_version()
        self.versions = {n: importlib.metadata.version(n) for n in
                        ("numpy", "pandas", "scikit-learn", "torch", "lightgbm", "tabpfn", "tabicl")}
        if pre["python"] != self.python or pre["platform"] != platform.platform():
            raise ValueError("Preflight environment mismatch")
        if any(pre["package_versions"][n] != self.versions[n] for n in ("torch", "lightgbm", "tabpfn", "tabicl")):
            raise ValueError("Preflight SDK mismatch")
        self.catalog, self.contracts, self.expected = {}, {}, {}
        runner = PilotCandidateRunner(project_root=root)
        prior = runner.candidates[PRIOR]
        self.portfolio = load_portfolio(root / prior.resources["portfolio"]["cache_path"], prior.resources["portfolio"])
        for entry in self.registry["datasets"]:
            name = entry["dataset_id"]
            dataset = load_full_dataset(name, project_root=root)
            split = load_full_shared_split(name, project_root=root, dataset=dataset)
            self.contracts[name] = (len(dataset.y), dataset.X.shape[1], dataset.y.nunique(),
                len(split.train_indices), len(split.validation_indices), len(split.test_indices))
            # Retain metadata only. The controller must not keep 119 feature tables in RAM.
            self.catalog[name] = (SimpleNamespace(categorical_columns=dataset.categorical_columns,
                y=pd.Series(sorted(dataset.y.unique().tolist()))), None)
            shared = dict(fingerprint=dataset.fingerprint, shared_manifest_sha256=entry["shared_manifest_sha256"],
                          rita_dataset_fingerprint=None, row_order="raw_csv_data_rows_zero_based")
            for model, (family, variant, _) in MODELS.items():
                device = "cpu" if family == "lightgbm" else pre["models"][family]["api"]["device"]
                if family != "lightgbm" and pre["models"][family]["api"].get("auto_fallback"):
                    raise ValueError("Preflight fallback requires explicit execution-policy review")
                exact = runner.candidates[model].expected_identity(dataset, device, self.versions[family])
                self.expected[name, model] = dict(dataset_id=name, split_id="holdout_0", seed=42, model_family=family,
                    variant=variant, model_id=model, exact_model_id=exact, device=device, shared_split=shared,
                    validation_metric=selection_rule(dataset.y.nunique())[0])
            del dataset, split
            gc.collect()
            print("Verified frozen input:", name, flush=True)
        sources = [*sorted((root / "src/meta_selector/candidates").glob("*.py"))]
        sources += [root / n for n in (
            "src/meta_selector/artifacts.py", "src/meta_selector/metrics.py", "src/meta_selector/paths.py",
            "src/meta_selector/datasets/full_registry.py", "src/meta_selector/datasets/full_policy.py",
            "src/meta_selector/datasets/shared_pilot.py", "src/meta_selector/datasets/loader.py",
            "src/meta_selector/datasets/models.py", "scripts/candidates/_isolated_candidates.py",
            "scripts/candidates/_full_pilot_artifacts.py", "scripts/candidates/_full_benchmark_execution.py",
            "scripts/candidates/_full_benchmark_artifacts.py", "scripts/candidates/run_full_benchmark.py",
            "config/candidates/full_benchmark.yaml", "config/candidates/pilot.yaml",
            "config/candidates/lightgbm_baseline.yaml", "config/candidates/preflight.yaml",
            "config/full_datasets.yaml", "config/full_registry_policy.yaml", "config/pmlb_metadata.yaml")]
        self.protocol = dict(schema_version=1, registry_protocol_id=REGISTRY_ID, python=self.python,
            platform=platform.platform(), packages=self.versions, monitor_version=importlib.metadata.version("psutil"),
            files={str(p.relative_to(root)): file_sha256(p) for p in sources},
            checkpoints=prior.resources["checkpoints"], portfolio=PORTFOLIO_PIN,
            execution_policy=self.policy, expected=list(self.expected.values()))
        self.protocol_id = config_hash(self.protocol)

    def placeholder(self, dataset, model):
        e = self.expected[dataset, model]
        family, variant, version = MODELS[model]
        return clean_json(CandidateResult(dataset, "holdout_0", model, version, e["exact_model_id"],
            e["validation_metric"], e["validation_metric"], dataset_source="pmlb", seed=42, model_family=family,
            variant=variant, device=e["device"], status="missing", error_message="Not executed",
            provenance={"shared_split": e["shared_split"], "full_benchmark": self.receipt(dataset, None)}).to_record())

    def assert_code_unchanged(self):
        for relative, expected in self.protocol["files"].items():
            if file_sha256(self.root / relative) != expected:
                raise ValueError(f"Relevant code/config changed during benchmark: {relative}")

    def receipt(self, dataset, attempt):
        entry = next(r for r in self.registry["datasets"] if r["dataset_id"] == dataset)
        return dict(protocol_id=self.protocol_id, registry_protocol_id=REGISTRY_ID, attempt=attempt,
                    origin_group=entry["origin_group"], is_development_pilot=entry["is_development_pilot"],
                    origin_group_contains_development_pilot=entry["origin_group_contains_development_pilot"])

    def prepare(self):
        path = self.output / "protocol.json"
        if path.exists() and (not self.table.exists() or not self.trials_path.exists()):
            raise ValueError("Existing benchmark artifact is missing; preserve attempts and recover explicitly")
        if path.exists() and json.loads(path.read_text()).get("protocol_id") != self.protocol_id:
            raise ValueError("Existing benchmark belongs to another code/config/protocol; preserved")
        if not path.exists():
            atomic_json(path, {**self.protocol, "protocol_id": self.protocol_id})
        if not self.table.exists():
            rows = [self.placeholder(d, m) for d, m in self.expected]
            _atomic(self.table, lambda p: pd.DataFrame(rows).to_parquet(p, index=False))
        if not self.trials_path.exists():
            rows = []
            for name in self.contracts:
                classes = self.contracts[name][2]
                for config in self.portfolio:
                    rows.append(dict(dataset_id=name, split_id="holdout_0", seed=42, model_family="lightgbm",
                        variant="priortune_t_k25", portfolio_id="lgbm/T/K25", portfolio_revision=PORTFOLIO_PIN["revision"],
                        portfolio_sha256=PORTFOLIO_PIN["sha256"], config_id=config.config_id,
                        effective_parameters=json.dumps(effective_parameters(config, 42, classes), sort_keys=True),
                        selection_metric=selection_rule(classes)[0], selection_direction=selection_rule(classes)[1],
                        status="missing", validation_score=None, error_type="", error_message="Not executed",
                        candidate_protocol_id=self.protocol_id, registry_protocol_id=REGISTRY_ID,
                        dataset_fingerprint=self.expected[name, PRIOR]["shared_split"]["fingerprint"],
                        split_manifest_sha256=self.expected[name, PRIOR]["shared_split"]["shared_manifest_sha256"],
                        exact_model_id=self.expected[name, PRIOR]["exact_model_id"]))
            _atomic(self.trials_path, lambda p: pd.DataFrame(rows).to_parquet(p, index=False))

    def _trials(self):
        return pd.read_parquet(self.trials_path)

    def _check_success(self, row, trials):
        row = dict(row)
        pv = provenance(row)
        receipt = pv.get("full_benchmark", {})
        if receipt.get("registry_protocol_id") != REGISTRY_ID or receipt.get("protocol_id") != self.protocol_id:
            raise ValueError("Full benchmark receipt mismatch")
        pv["full_pilot"] = receipt
        row["provenance"] = json.dumps(pv)
        if row["model_id"] == PRIOR:
            subset = trials[trials.dataset_id.eq(row["dataset_id"])]
            if not (subset.candidate_protocol_id.eq(self.protocol_id).all() and subset.registry_protocol_id.eq(REGISTRY_ID).all()
                    and subset.dataset_fingerprint.eq(self.expected[row["dataset_id"], PRIOR]["shared_split"]["fingerprint"]).all()
                    and subset.split_manifest_sha256.eq(self.expected[row["dataset_id"], PRIOR]["shared_split"]["shared_manifest_sha256"]).all()):
                raise ValueError("Full PriorTune trial identity mismatch")
        super()._check_success(row, trials)
        if not (0 <= row["balanced_accuracy"] <= 1 and 0 <= row["roc_auc"] <= 1 and row["log_loss"] >= 0):
            raise ValueError("Invalid metric domain")

    def stamp_and_save(self, row, attempt, diagnostic):
        name, model = row["dataset_id"], row["model_id"]
        e = self.expected[name, model]
        try:
            self.assert_code_unchanged()
        except ValueError as error:
            row.update(status="error", error_type="ProtocolIdentityError", error_message=str(error))
            diagnostic["failure_kind"] = "protocol_mismatch"
        # Failed worker receipts retain intended identity even if initialization failed.
        for key in ("exact_model_id", "validation_metric"):
            if not row.get(key):
                row[key] = e[key]
        pv = provenance(row)
        pv.setdefault("shared_split", e["shared_split"])
        pv.setdefault("error_stage", self.failure_stage(attempt, model))
        receipt = self.receipt(name, attempt.relative_to(self.root).as_posix())
        target = self._log(name, model)
        _atomic(target, lambda p: shutil.copyfile(attempt / "worker.log", p))
        receipt.update(log_sha256=file_sha256(target), resource_sha256=file_sha256(attempt / "resources.json"),
                       failure_kind=diagnostic["failure_kind"], phase=diagnostic["phase"])
        pv["full_benchmark"] = receipt
        if row["status"] == "ok" and any(row.get(k) != v for k, v in e.items() if k != "shared_split"):
            row.update(status="error", error_type="ProtocolIdentityError", error_message="Actual candidate differs from expected identity")
            receipt["failure_kind"] = "protocol_mismatch"
        row["provenance"] = json.dumps(pv, sort_keys=True)
        trials_path = attempt / "trials.json"
        if trials_path.exists():
            trials = json.loads(trials_path.read_text())
            converted = []
            for trial in trials:
                trial.update(effective_parameters=json.dumps(trial["effective_parameters"], sort_keys=True),
                    candidate_protocol_id=self.protocol_id, registry_protocol_id=REGISTRY_ID,
                    dataset_fingerprint=e["shared_split"]["fingerprint"], split_manifest_sha256=e["shared_split"]["shared_manifest_sha256"],
                    exact_model_id=e["exact_model_id"])
                converted.append(trial)
            if converted:
                upsert_table(self.trials_path, pd.DataFrame(converted), list(TRIAL_KEYS))
        if row["status"] == "ok":
            try:
                self._check_success(row, self._trials())
            except (ValueError, KeyError, TypeError, OSError, AttributeError) as error:
                row.update(status="error", error_type="ProtocolIdentityError", error_message=str(error))
                pv["full_benchmark"]["failure_kind"] = "protocol_mismatch"
                row["provenance"] = json.dumps(pv, sort_keys=True)
        upsert_table(self.table, pd.DataFrame([row]), KEYS)
        return row

    @staticmethod
    def failure_stage(attempt, model):
        log = (attempt / "worker.log").read_text(errors="replace")
        stages = re.findall(re.escape(model) + r": (input_validation|package_check|initialization|fit_train|score_validation|final_test|portfolio_check|validation_trials)\b", log)
        return stages[-1] if stages else "worker"

    def audit(self, *, wall_clock_sec=None, reused=0):
        rows, trials = pd.read_parquet(self.table), self._trials()
        problems, errors = [], []
        if len(rows) != len(self.expected) or set(zip(rows.dataset_id, rows.model_id)) != set(self.expected) or rows.duplicated(KEYS).any():
            problems.append("Expected 476 distinct candidate slots")
        expected_trials = {(d, c.config_id) for d in self.contracts for c in self.portfolio}
        if len(trials) != len(expected_trials) or set(zip(trials.dataset_id, trials.config_id)) != expected_trials or trials.duplicated(list(TRIAL_KEYS)).any():
            problems.append("Expected 2975 distinct validation trial slots")
        if any("test" in name.lower() for name in trials.columns):
            problems.append("Test data in validation trial schema")
        if not trials.candidate_protocol_id.eq(self.protocol_id).all() or not trials.registry_protocol_id.eq(REGISTRY_ID).all():
            problems.append("Trial protocol mismatch")
        for _, row in rows.iterrows():
            pv = provenance(row)
            receipt = pv.get("full_benchmark", {})
            if receipt.get("protocol_id") != self.protocol_id or receipt.get("registry_protocol_id") != REGISTRY_ID:
                problems.append(f"{row.dataset_id}/{row.model_id}: receipt mismatch")
            if row.status == "ok":
                try:
                    self._check_success(row, trials)
                except (ValueError, KeyError, TypeError, OSError, AttributeError) as error:
                    problems.append(f"{row.dataset_id}/{row.model_id}: {error}")
            elif row.status != "missing":
                errors.append(dict(dataset_id=row.dataset_id, model_id=row.model_id, error_type=row.error_type,
                    error_message=row.error_message, failure_stage=pv.get("error_stage"),
                    failure_kind=receipt.get("failure_kind"), device=row.device, attempt=receipt.get("attempt")))
                if receipt.get("failure_kind") == "protocol_mismatch":
                    problems.append(f"{row.dataset_id}/{row.model_id}: failed protocol identity")
                if row.model_id == PRIOR and not trials[trials.dataset_id.eq(row.dataset_id)].status.eq("ok").all():
                    if f"{PRIOR}: final_test" in self._log(row.dataset_id, PRIOR).read_text():
                        problems.append("Test evaluated with incomplete portfolio")
        counts = rows.status.value_counts().to_dict()
        tc = trials.status.value_counts().to_dict()
        status = "FAIL" if problems else "PASS" if counts.get("ok", 0) == 476 and tc.get("ok", 0) == 2975 else "PARTIAL"
        previous = {}
        if (self.output / "run_summary.json").exists():
            previous = json.loads((self.output / "run_summary.json").read_text())
        summary = dict(status=status, registry_protocol_id=REGISTRY_ID, candidate_protocol_id=self.protocol_id,
            expected_datasets=119, expected_candidate_runs=476, successful_candidate_runs=counts.get("ok", 0),
            missing_candidate_runs=counts.get("missing", 0), failed_candidate_runs=len(rows)-counts.get("ok", 0)-counts.get("missing", 0),
            expected_priortune_trials=2975, successful_priortune_trials=tc.get("ok", 0),
            missing_priortune_trials=tc.get("missing", 0), failed_priortune_trials=len(trials)-tc.get("ok", 0)-tc.get("missing", 0),
            wall_clock_sec=wall_clock_sec if wall_clock_sec is not None else previous.get("wall_clock_sec"),
            counts_by_device=rows[rows.status.ne("missing")].device.fillna("unknown").value_counts().to_dict(),
            reused_candidate_rows=reused, errors=errors, integrity_errors=problems)
        atomic_json(self.output / "run_summary.json", summary)
        atomic_json(self.output / "failure_summary.json", errors)
        self._diagnostics(rows)
        print(json.dumps({k:v for k,v in summary.items() if k not in ("errors",)}, indent=2), flush=True)
        return summary

    def export(self):
        folder = self.root / "results/exports/pmlb_full_candidate_results"
        folder.mkdir(parents=True, exist_ok=True)
        def sanitize(value):
            if isinstance(value, dict):
                return {k: sanitize(v) for k,v in value.items()}
            if isinstance(value, list):
                return [sanitize(v) for v in value]
            if isinstance(value, str):
                value = value.replace(str(self.root), ".")
                return re.sub(r"/(?:Users|private|var|tmp)/[^\s\"']+", "<local-path>", value)
            return value
        rows = pd.read_parquet(self.table)
        rows["provenance"] = rows.provenance.map(lambda s: json.dumps(sanitize(json.loads(s)), sort_keys=True))
        rows["error_message"] = rows.error_message.map(sanitize)
        _atomic(folder / "candidate_results.parquet", lambda p: rows.to_parquet(p, index=False))
        trials = self._trials()
        trials["error_message"] = trials.error_message.map(sanitize)
        _atomic(folder / "priortune_validation_trials.parquet", lambda p: trials.to_parquet(p, index=False))
        readme = ("# Full PMLB candidate results\n\nJoin: dataset_id + split_id + seed. Four family/variant rows per key.\n"
            f"Registry: {REGISTRY_ID}\nCandidate protocol: {self.protocol_id}\n"
            "Only status=ok rows contain completed results. Missing and failed slots are explicit.\n"
            "PriorTune selection is validation-only; require_all_25; test only for the retained winner.\n"
            "origin_group, is_development_pilot and related-development flags are in provenance.full_benchmark.\n"
            "Do not compute a four-candidate oracle from incomplete groups. No arbitrary tie winner.\n")
        (folder / "README.md").write_text(readme)
        atomic_json(folder / "manifest.json", dict(schema_version=1, registry_protocol_id=REGISTRY_ID,
            candidate_protocol_id=self.protocol_id, join_keys=["dataset_id","split_id","seed"], expected_datasets=119,
            expected_candidate_runs=476, expected_trials=2975,
            status=json.loads((self.output / "run_summary.json").read_text())["status"],
            files={p.name:file_sha256(p) for p in sorted(folder.iterdir()) if p.is_file() and p.name != "manifest.json"}))
        return folder
