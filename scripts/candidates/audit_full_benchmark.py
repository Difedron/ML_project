"""Independent stage-11 readback audit. Does not import candidate runners or fit models."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[2]
REGISTRY_ID="2330d347b8aa1b610575d3430cd5ca4d7f484d291972ff1ca342df75cbd2c2d2"
VARIANTS={"lightgbm":("lightgbm","baseline"),"lightgbm_priortune_t_k25":("lightgbm","priortune_t_k25"),
          "tabpfn_2_6":("tabpfn","v2_6"),"tabicl_v2":("tabicl","v2")}
METRICS=("balanced_accuracy", "roc_auc", "log_loss", "validation_score")
EXECUTION_DRIVER_SHA="e07664f0dcd9f315f0a2eb42b4fa6ea8874a5e5fb963cbcbe95ba7167a5fd2ac"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def audit_diagnostics(output, rows):
    """Recalculate oracle/tie/gap expectations without the benchmark's exporter."""
    best=json.loads((output/"best_by_balanced_accuracy.json").read_text())
    matrix=pd.read_parquet(output/"performance_matrix.parquet")
    datasets=rows.dataset_id.drop_duplicates().tolist()
    assert len(best)==len(matrix)==len(datasets)
    assert {r["dataset_id"] for r in best}==set(datasets)
    assert set(matrix.dataset_id)==set(datasets) and not matrix.dataset_id.duplicated().any()
    by_id={r["dataset_id"]:r for r in best}
    matrix=matrix.set_index("dataset_id")
    complete=ties=0
    for dataset_id, group in rows.groupby("dataset_id",sort=False):
        eligible=len(group)==4 and group.status.eq("ok").all()
        values={f"{r.model_family}/{r.variant}":float(r.balanced_accuracy) if r.status=="ok" else None
                for r in group.itertuples()}
        maximum=max(values.values()) if eligible else None
        winners=[v for v,score in values.items() if eligible and score==maximum]
        saved=by_id[dataset_id]
        assert saved["values"]==values and saved["best_balanced_accuracy"]==maximum
        assert saved["best_variant_by_test_balanced_accuracy"]==(winners[0] if len(winners)==1 else None)
        assert saved["tie"]==(len(winners)>1)
        assert set(saved["tied_variants"])==(set(winners) if len(winners)>1 else set())
        complete+=int(eligible)
        ties+=int(len(winners)>1)
        for r in group.itertuples():
            key=f"{r.model_family}/{r.variant}"
            assert matrix.at[dataset_id,f"status__{key}"]==r.status
            for name in METRICS:
                actual=matrix.at[dataset_id,f"{name}__{key}"]
                expected=getattr(r,name)
                assert (pd.isna(actual) and pd.isna(expected)) or actual==expected
            gap=matrix.at[dataset_id,f"gap_to_best__{key}"]
            assert gap==maximum-values[key] if eligible else pd.isna(gap)
    return dict(complete_four_variant_groups=complete,exact_tie_groups=ties)


def assert_portable(value, root):
    """Check every exported string, including nested provenance and failure text."""
    if isinstance(value,dict):
        for item in value.values():
            assert_portable(item,root)
    elif isinstance(value,list):
        for item in value:
            assert_portable(item,root)
    elif isinstance(value,str):
        assert str(root) not in value
        assert not re.search(r"/(?:Users|private|var|tmp)/",value)


def audit_execution_supervision(pv,root,protocol_id):
    receipt=pv.get("execution_supervision")
    if receipt is None:
        return
    relative=Path(receipt["driver_artifact"])
    assert not relative.is_absolute()
    path=(root/relative).resolve()
    assert path.is_relative_to((root/"data/derived/candidate_full_benchmark").resolve())
    assert receipt["frozen_worker_protocol_id"]==protocol_id
    assert receipt["sha256"]==EXECUTION_DRIVER_SHA and sha(path)==EXECUTION_DRIVER_SHA


def audit(root=ROOT):
    output=root/"data/derived/candidate_full_benchmark"
    registry=yaml.safe_load((root/"config/full_datasets.yaml").read_text())
    protocol=json.loads((output/"protocol.json").read_text())
    protocol_id=protocol.pop("protocol_id")
    assert digest(protocol)==protocol_id
    assert protocol["registry_protocol_id"]==registry["full_registry_protocol_id"]==REGISTRY_ID
    assert all(sha(root/path)==value for path,value in protocol["files"].items())
    entries={r["dataset_id"]:r for r in registry["datasets"]}
    assert len(entries)==119 and len({r["origin_group"] for r in entries.values()})==91
    assert sum(r["is_development_pilot"] for r in entries.values())==10
    assert sum(r["origin_group_contains_development_pilot"] for r in entries.values())==13
    assert sum(r["task_type"]=="binary" for r in entries.values())==67
    assert sum(r["task_type"]=="multiclass" for r in entries.values())==52
    preflight=json.loads((output/"preflight.json").read_text())
    assert preflight["all_ready"] and preflight["python"]==protocol["python"]
    for family,version in {"tabpfn":"9.2.0","tabicl":"2.2.0","lightgbm":"4.7.0"}.items():
        assert protocol["packages"][family]==preflight["package_versions"][family]==version
    for family,pin in protocol["checkpoints"].items():
        checkpoint=preflight["models"][family]["checkpoint"]
        assert checkpoint["ready"] and checkpoint["sha256"]==pin["sha256"]
        assert sha(Path(checkpoint["path"]))==pin["sha256"]
    expected={(d,m) for d in entries for m in VARIANTS}
    planned={(r["dataset_id"],r["model_id"]):r for r in protocol["expected"]}
    assert set(planned)==expected
    rows=pd.read_parquet(output/"candidate_results.parquet")
    trials=pd.read_parquet(output/"priortune_validation_trials.parquet")
    assert len(rows)==476 and set(zip(rows.dataset_id,rows.model_id))==expected
    assert rows.status.isin(["ok","error","missing"]).all()
    assert not rows.duplicated(["dataset_id","split_id","seed","model_family","variant"]).any()
    assert not any("test" in c.lower() for c in trials)
    portfolio_spec=yaml.safe_load((root/"config/candidates/preflight.yaml").read_text())["portfolio"]
    portfolio_path=root/portfolio_spec["cache_path"]
    assert sha(portfolio_path)==portfolio_spec["sha256"]
    portfolio=json.loads(portfolio_path.read_text())
    published={c["config_id"]:c for c in portfolio["configs"]}
    assert len(trials)==2975 and set(zip(trials.dataset_id,trials.config_id))=={(d,c) for d in entries for c in published}
    assert not trials.duplicated(["dataset_id","config_id"]).any()
    assert trials.candidate_protocol_id.eq(protocol_id).all() and trials.registry_protocol_id.eq(REGISTRY_ID).all()
    sizes, labels={},{}
    for d,entry in entries.items():
        assert sha(root/entry["path"])==entry["file_sha256"]
        path=root/"config/full_splits"/entry["shared_manifest"]
        assert sha(path)==entry["shared_manifest_sha256"]
        manifest=json.loads(path.read_text())
        assert manifest["dataset_id"]==d and manifest["dataset_source"]=="pmlb"
        assert manifest["split_id"]=="holdout_0" and manifest["seed"]==42
        assert manifest["second_stage_seed"]==43 and manifest["n_rows"]==entry["n_rows"]
        assert manifest["source_fingerprint"]==entry["file_sha256"]
        flat=[i for part in manifest["indices"].values() for i in part]
        assert len(flat)==len(set(flat))==entry["n_rows"] and sorted(flat)==list(range(entry["n_rows"]))
        assert all(type(i) is int for i in flat)
        y=pd.read_csv(root/entry["path"],usecols=[entry["target_column"]])[entry["target_column"]]
        columns=pd.read_csv(root/entry["path"],nrows=0).columns.tolist()
        assert len(y)==entry["n_rows"] and y.nunique()==entry["n_classes"]
        assert len(columns)-1==entry["n_features"] and columns.count(entry["target_column"])==1
        assert entry["target_column"] not in entry["categorical_columns"]
        assert set(entry["categorical_columns"]).issubset(columns)
        assert all(set(y.iloc[v])==set(y) for v in manifest["indices"].values())
        sizes[d]={part:len(v) for part,v in manifest["indices"].items()}
        labels[d]=sorted(y.iloc[manifest["indices"]["train"]].unique().tolist())
        if entry["is_development_pilot"]:
            original=json.loads((root/"config/pilot_splits"/entry["shared_manifest"]).read_text())
            assert manifest["indices"]==original["indices"]
    failures=[]
    for _,row in rows.iterrows():
        d,m=row.dataset_id,row.model_id
        e,entry=planned[d,m],entries[d]
        pv=json.loads(row.provenance)
        audit_execution_supervision(pv,root,protocol_id)
        receipt=pv["full_benchmark"]
        assert receipt["protocol_id"]==protocol_id and receipt["registry_protocol_id"]==REGISTRY_ID
        assert receipt["origin_group"]==entry["origin_group"] and receipt["is_development_pilot"]==entry["is_development_pilot"]
        assert receipt["origin_group_contains_development_pilot"]==entry["origin_group_contains_development_pilot"]
        assert row.split_id=="holdout_0" and row.seed==42 and row.dataset_source=="pmlb"
        assert (row.model_family,row.variant)==VARIANTS[m]
        assert row.exact_model_id==e["exact_model_id"] and pv["shared_split"]==e["shared_split"]
        metric="roc_auc" if entry["n_classes"]==2 else "log_loss"
        subset=trials[trials.dataset_id.eq(d)]
        assert subset.selection_metric.eq(metric).all()
        assert subset.selection_direction.eq("maximize" if metric=="roc_auc" else "minimize").all()
        assert subset.dataset_fingerprint.eq(entry["file_sha256"]).all()
        assert subset.split_manifest_sha256.eq(entry["shared_manifest_sha256"]).all()
        log_path=output/d/(m+".log")
        log=log_path.read_text(errors="replace") if log_path.exists() else ""
        if row.status=="missing":
            continue
        assert sha(log_path)==receipt["log_sha256"]
        assert sha(root/receipt["attempt"]/"resources.json")==receipt["resource_sha256"]
        if row.status!="ok":
            assert row.error_type and receipt["failure_kind"]
            assert receipt["failure_kind"]!="protocol_mismatch"
            failures.append(dict(dataset_id=d,model_id=m,failure_kind=receipt["failure_kind"]))
            if m=="lightgbm_priortune_t_k25" and not subset.status.eq("ok").all():
                assert f"{m}: final_test" not in log
            continue
        assert row.device==e["device"] and row.validation_metric==metric
        assert row.python_version==protocol["python"]
        versions=json.loads(row.package_versions)
        assert all(versions[name]==version for name,version in protocol["packages"].items())
        assert all(pv["environment"][name]==version for name,version in protocol["packages"].items())
        assert row.n_features==entry["n_features"] and row.n_classes==entry["n_classes"]
        assert [row.n_train,row.n_validation,row.n_test]==[sizes[d][p] for p in ["train","validation","test"]]
        assert pv["preprocessing_fit_on"]=="train_only" and pv["categorical_columns"]==entry["categorical_columns"]
        assert entry["target_column"] not in pv["categorical_columns"]
        assert pv["label_classes"]==labels[d] and pv["estimator_classes"]==list(range(entry["n_classes"]))
        assert all(np.isfinite(row[k]) for k in ["balanced_accuracy","roc_auc","log_loss","validation_score"])
        assert all(row[k]==pv["test_scores"][k] for k in ["balanced_accuracy","roc_auc","log_loss"])
        assert row.validation_score==pv["validation_scores"][metric]
        assert 0<=row.balanced_accuracy<=1 and 0<=row.roc_auc<=1 and row.log_loss>=0
        assert row.test_score==pv["test_scores"][row.test_metric]
        assert log.count(f"{m}: final_test")==1
        if row.model_family!="lightgbm":
            pin=protocol["checkpoints"][row.model_family]
            assert row.checkpoint_version==pin["filename"] and pv["checkpoint"]["sha256"]==pin["sha256"]
            assert all(device.split(":")[0]==e["device"] for device in pv["estimator_devices"])
        if m=="lightgbm_priortune_t_k25":
            assert len(subset)==25 and subset.status.eq("ok").all()
            winner=subset.sort_values(["validation_score","config_id"],ascending=[metric=="log_loss",True]).iloc[0]
            assert pv["priortune"]["selected_config_id"]==winner.config_id
            assert row.validation_score==winner.validation_score
            assert pv["priortune"]["failure_policy"]=="require_all_25"
            order=[int(v) for v in re.findall(r"PriorTune config (\d+): validation .*status=ok",log)]
            assert order==portfolio["add_order"]
            selected=f"{m} selected config {winner.config_id} after 25 validation trials"
            assert log.index(selected)<log.index(f"{m}: final_test")
        else:
            assert log.index(f"{m}: fit_train")<log.index(f"{m}: score_validation")<log.index(f"{m}: final_test")
    # Independently reconstruct effective portfolio parameters.
    aliases={"bagging_fraction":"subsample","bagging_freq":"subsample_freq","feature_fraction":"colsample_bytree",
             "lambda_l1":"reg_alpha","lambda_l2":"reg_lambda","min_data_in_leaf":"min_child_samples"}
    for trial in trials.itertuples():
        config=published[trial.config_id]
        entry=entries[trial.dataset_id]
        classes=entry["n_classes"]
        assert trial.model_family=="lightgbm" and trial.variant=="priortune_t_k25"
        assert trial.split_id=="holdout_0" and trial.seed==42
        assert trial.dataset_fingerprint==entry["file_sha256"]
        assert trial.split_manifest_sha256==entry["shared_manifest_sha256"]
        assert trial.exact_model_id==planned[trial.dataset_id,"lightgbm_priortune_t_k25"]["exact_model_id"]
        assert trial.status in {"ok","error","missing"}
        if trial.status=="ok":
            assert np.isfinite(trial.validation_score)
        params={aliases.get(k,k):v for k,v in config["lightgbm"].items()}
        params.update(boosting_type="gbdt",objective="binary" if classes==2 else "multiclass",
            metric="auc" if classes==2 else "multi_logloss",n_estimators=1000,random_state=config["model_seed"],
            data_random_seed=42,feature_fraction_seed=42,bagging_seed=42,extra_seed=42,device_type="cpu",n_jobs=1,
            deterministic=True,force_col_wise=True,verbosity=-1)
        if classes>2:
            params["num_class"]=classes
        assert json.loads(trial.effective_parameters)==params
        assert trial.portfolio_sha256==portfolio_spec["sha256"] and trial.portfolio_revision==portfolio_spec["revision"]
    handoff=root/"results/exports/pmlb_full_candidate_results"
    manifest=json.loads((handoff/"manifest.json").read_text())
    assert manifest["candidate_protocol_id"]==protocol_id
    assert all(sha(handoff/name)==value for name,value in manifest["files"].items())
    assert manifest["registry_protocol_id"]==REGISTRY_ID
    assert manifest["join_keys"]==["dataset_id","split_id","seed"]
    if (handoff/"protocol.json").exists():
        exported_protocol=json.loads((handoff/"protocol.json").read_text())
        assert exported_protocol==dict(protocol,protocol_id=protocol_id)
        assert_portable(exported_protocol,root)
    if (handoff/"execution_driver_20261212.py").exists():
        assert sha(handoff/"execution_driver_20261212.py")==EXECUTION_DRIVER_SHA
        assert_portable((handoff/"execution_driver_20261212.py").read_text(),root)
    exported=pd.read_parquet(handoff/"candidate_results.parquet")
    for row in exported.itertuples():
        assert_portable(json.loads(row.provenance),root)
        assert_portable(row.error_message,root)
    assert exported.drop(columns=["provenance","error_message"]).equals(rows.drop(columns=["provenance","error_message"]))
    exported_trials=pd.read_parquet(handoff/"priortune_validation_trials.parquet")
    for message in exported_trials.error_message:
        assert_portable(message,root)
    assert exported_trials.drop(columns=["error_message"]).equals(trials.drop(columns=["error_message"]))
    diagnostics=audit_diagnostics(output,rows)
    counts=rows.status.value_counts().to_dict()
    tc=trials.status.value_counts().to_dict()
    summary=json.loads((output/"run_summary.json").read_text())
    assert summary["integrity_errors"]==[]
    assert summary["successful_candidate_runs"]==counts.get("ok",0)
    assert summary["failed_candidate_runs"]==len(failures)
    assert summary["missing_candidate_runs"]==counts.get("missing",0)
    assert summary["successful_priortune_trials"]==tc.get("ok",0)
    assert summary["failed_priortune_trials"]==tc.get("error",0)
    assert summary["missing_priortune_trials"]==tc.get("missing",0)
    expected_status="PASS" if counts.get("ok",0)==476 and tc.get("ok",0)==2975 else "PARTIAL"
    assert summary["status"]==expected_status
    assert manifest["status"]==summary["status"]
    for field,value in {"successful_candidates":counts.get("ok",0),"failed_candidates":len(failures),
        "missing_candidates":counts.get("missing",0),"successful_trials":tc.get("ok",0),
        "failed_trials":tc.get("error",0),"missing_trials":tc.get("missing",0)}.items():
        if field in manifest:
            assert manifest[field]==value
    report=dict(integrity="PASS",leakage_audit="PASS",registry_protocol_id=REGISTRY_ID,
        candidate_protocol_id=protocol_id,expected_datasets=119,expected_candidates=476,expected_trials=2975,
        successful_candidates=counts.get("ok",0),failed_candidates=len(rows)-counts.get("ok",0)-counts.get("missing",0),
        missing_candidates=counts.get("missing",0),successful_trials=tc.get("ok",0),
        failed_trials=len(trials)-tc.get("ok",0)-tc.get("missing",0),missing_trials=tc.get("missing",0),failures=failures,
        diagnostics=diagnostics,
        files={p.name:sha(p) for p in output.glob("*.parquet")})
    (output/"independent_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ["failures"]},indent=2))
    return report


if __name__=="__main__":
    audit()
