"""Stage-11 orchestration tests use fake workers only."""
import copy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from meta_selector.artifacts import config_hash
from meta_selector.candidates.priortune import PortfolioConfiguration, PORTFOLIO_PIN
from meta_selector.paths import DEFAULT_PROJECT_ROOT as ROOT


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/candidates"))
    return SimpleNamespace(
        cli=importlib.import_module("run_full_benchmark"),
        artifacts=importlib.import_module("_full_benchmark_artifacts"),
        execution=importlib.import_module("_full_benchmark_execution"))


@pytest.fixture
def batch(modules, tmp_path):
    cls=modules.artifacts.BenchmarkArtifacts
    b=cls.__new__(cls)
    b.root=tmp_path
    b.output=tmp_path/"data/derived/candidate_full_benchmark"
    b.output.mkdir(parents=True)
    b.table=b.output/"candidate_results.parquet"
    b.trials_path=b.output/"priortune_validation_trials.parquet"
    b.registry=modules.artifacts.scope(ROOT)
    b.contracts={r["dataset_id"]:(120,2,r["n_classes"],72,24,24) for r in b.registry["datasets"]}
    b.catalog={d:(SimpleNamespace(categorical_columns=(),y=pd.Series(range(dims[2]))),None)
               for d,dims in b.contracts.items()}
    params=dict(bagging_freq=1,max_cat_to_onehot=4,min_data_in_leaf=10,min_data_per_group=10,
        num_leaves=8,bagging_fraction=.9,feature_fraction=.9,cat_l2=1.,cat_smooth=1.,lambda_l1=0.,
        lambda_l2=0.,extra_trees=False,learning_rate=.05)
    b.portfolio=tuple(PortfolioConfiguration(i,42,params) for i in range(25))
    b.expected={}
    for d,dims in b.contracts.items():
        for m,(family,variant,_) in modules.cli.MODELS.items():
            b.expected[d,m]=dict(dataset_id=d,split_id="holdout_0",seed=42,model_family=family,
                variant=variant,model_id=m,exact_model_id=f"exact::{m}",device="cpu" if family=="lightgbm" else "mps",
                validation_metric="roc_auc" if dims[2]==2 else "log_loss",
                shared_split=dict(fingerprint="csv",shared_manifest_sha256="split",rita_dataset_fingerprint=None,
                    row_order="raw_csv_data_rows_zero_based"))
    b.python="fake-python"
    b.versions={"lightgbm":"4.7.0"}
    pins=modules.artifacts.read_yaml_mapping(ROOT/"config/candidates/preflight.yaml")["checkpoints"]
    b.protocol=dict(checkpoints=pins,expected=list(b.expected.values()),files={},registry_protocol_id=modules.artifacts.REGISTRY_ID)
    b.protocol_id=config_hash(b.protocol)
    b.prepare()
    return b


def success(batch, modules, dataset, model, attempt):
    row=batch.placeholder(dataset,model)
    _,features,classes,train,val,test=batch.contracts[dataset]
    row.update(status="ok",error_message="",validation_score=.5,test_score=.5,balanced_accuracy=.75,
        roc_auc=.8,log_loss=.5,model_init_time_sec=.1,fit_time_sec=.1,validation_time_sec=.1,tuning_time_sec=.1,
        predict_time_sec=.1,total_time_sec=.5,n_train=train,n_validation=val,n_test=test,
        n_features=features,n_classes=classes,python_version=batch.python,package_versions=json.dumps(batch.versions))
    pv=json.loads(row["provenance"])
    pv.update(categorical_columns=[],preprocessing_fit_on="train_only",estimator_classes=list(range(classes)),
              label_classes=list(range(classes)))
    family=row["model_family"]
    if family!="lightgbm":
        pin=batch.protocol["checkpoints"][family]
        pv.update(checkpoint=pin,estimator_devices=["mps"])
        row["checkpoint_version"]=pin["filename"]
    attempt.mkdir(parents=True,exist_ok=True)
    (attempt/"worker.log").write_text(f"{model}: fit_train\n{model}: score_validation\n{model}: final_test\n")
    (attempt/"resources.json").write_text("{}")
    row["provenance"]=json.dumps(pv)
    return row


def test_scope_119_by_four_order_and_frozen_development_flags(modules):
    registry=modules.artifacts.scope(ROOT)
    entries=registry["datasets"]
    planned=[(r["dataset_id"],m) for r in entries for m in modules.cli.MODELS]
    assert len(planned)==len(set(planned))==476
    assert len(entries)*25==2975
    assert [r["dataset_id"] for r in entries]==sorted(r["dataset_id"] for r in entries)
    assert sum(r["is_development_pilot"] for r in entries)==10
    assert sum(r["origin_group_contains_development_pilot"] for r in entries)==13


def test_independent_audit_detects_false_oracle_and_corrupted_gap(batch,modules):
    audit=importlib.import_module("audit_full_benchmark")
    rows=pd.read_parquet(batch.table)
    dataset=rows.dataset_id.iloc[0]
    mask=rows.dataset_id.eq(dataset)
    rows.loc[mask,"status"]="ok"
    rows.loc[mask,"balanced_accuracy"]=[.8,.8,.7,.6]
    batch._diagnostics(rows)
    result=audit.audit_diagnostics(batch.output,rows)
    assert result==dict(complete_four_variant_groups=1,exact_tie_groups=1)
    matrix_path=batch.output/"performance_matrix.parquet"
    matrix=pd.read_parquet(matrix_path)
    matrix.loc[0,"gap_to_best__tabicl/v2"]=0.
    matrix.to_parquet(matrix_path,index=False)
    with pytest.raises(AssertionError):
        audit.audit_diagnostics(batch.output,rows)
    # Missing the fourth candidate must suppress oracle scores and all gaps.
    rows.loc[mask & rows.model_id.eq("tabicl_v2"),"status"]="missing"
    batch._diagnostics(rows)
    assert audit.audit_diagnostics(batch.output,rows)["complete_four_variant_groups"]==0
    best_path=batch.output/"best_by_balanced_accuracy.json"
    best=json.loads(best_path.read_text())
    best[0]["best_balanced_accuracy"]=.8
    best_path.write_text(json.dumps(best))
    with pytest.raises(AssertionError):
        audit.audit_diagnostics(batch.output,rows)


@pytest.mark.parametrize("value",[
    {"checkpoint":{"path":"/Users/another-person/checkpoint.ckpt"}},
    ["Worker exception at /private/tmp/worker.py"]])
def test_independent_audit_rejects_nested_local_paths(modules,value):
    audit=importlib.import_module("audit_full_benchmark")
    audit.assert_portable({"checkpoint":{"path":"checkpoints/tabpfn/model.ckpt"}},ROOT)
    with pytest.raises(AssertionError):
        audit.assert_portable(value,ROOT)


def test_execution_receipt_detects_changed_driver_and_wrong_protocol(modules,tmp_path,monkeypatch):
    audit=importlib.import_module("audit_full_benchmark")
    artifact=tmp_path/"data/derived/candidate_full_benchmark/execution.py"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("# synthetic supervisor evidence\n")
    pin=audit.sha(artifact)
    monkeypatch.setattr(audit,"EXECUTION_DRIVER_SHA",pin)
    receipt=dict(driver_artifact=str(artifact.relative_to(tmp_path)),sha256=pin,frozen_worker_protocol_id="frozen")
    audit.audit_execution_supervision({"execution_supervision":receipt},tmp_path,"frozen")
    with pytest.raises(AssertionError):
        audit.audit_execution_supervision({"execution_supervision":receipt},tmp_path,"other")
    artifact.write_text("# changed supervisor\n")
    with pytest.raises(AssertionError):
        audit.audit_execution_supervision({"execution_supervision":receipt},tmp_path,"frozen")


def test_atomic_slots_trials_and_no_duplicates(batch):
    rows=pd.read_parquet(batch.table)
    trials=pd.read_parquet(batch.trials_path)
    assert len(rows)==476 and rows.status.eq("missing").all()
    assert len(trials)==2975 and trials.status.eq("missing").all()
    assert not any("test" in c for c in trials)
    before=batch.table.read_bytes()
    batch.prepare()
    assert batch.table.read_bytes()==before
    assert not rows.duplicated(["dataset_id","split_id","seed","model_family","variant"]).any()


def test_protocol_change_preserves_existing_artifacts(batch):
    before=batch.table.read_bytes()
    batch.protocol_id="other"
    with pytest.raises(ValueError,match="another"):
        batch.prepare()
    assert batch.table.read_bytes()==before


def test_success_resume_log_integrity_and_failure_preservation(batch,modules):
    d=next(iter(batch.contracts)); model="lightgbm"
    attempt=batch.output/d/"attempts"/"first"
    row=success(batch,modules,d,model,attempt)
    diag=dict(failure_kind=None,phase="full")
    saved=batch.stamp_and_save(row,attempt,diag)
    assert saved["status"]=="ok" and batch.can_resume(d,model)
    batch._log(d,model).write_text("tampered")
    assert not batch.can_resume(d,model)
    row.update(status="error",error_type="RuntimeError",error_message="model failed")
    batch.stamp_and_save(row,attempt,dict(failure_kind="model_error",phase="full"))
    assert not batch.can_resume(d,model)
    table=pd.read_parquet(batch.table)
    assert len(table)==476 and table.loc[table.dataset_id.eq(d)&table.model_id.eq(model),"error_message"].item()=="model failed"


def test_invalid_exact_identity_and_missing_trial_winner_rejected(batch,modules):
    d=next(iter(batch.contracts)); model="lightgbm"
    attempt=batch.output/d/"attempts"/"bad"
    row=success(batch,modules,d,model,attempt); row["exact_model_id"]="wrong"
    saved=batch.stamp_and_save(row,attempt,dict(failure_kind=None,phase="full"))
    assert saved["error_type"]=="ProtocolIdentityError"
    model="lightgbm_priortune_t_k25"
    assert not batch.can_resume(d,model)


def test_partial_summary_missing_and_no_incomplete_oracle(batch,modules):
    d=next(iter(batch.contracts)); model="lightgbm"
    attempt=batch.output/d/"attempts"/"one"
    row=success(batch,modules,d,model,attempt)
    batch.stamp_and_save(row,attempt,dict(failure_kind=None,phase="full"))
    summary=batch.audit()
    assert summary["status"]=="PARTIAL" and summary["successful_candidate_runs"]==1
    assert summary["missing_candidate_runs"]==475 and summary["missing_priortune_trials"]==2975
    best=json.loads((batch.output/"best_by_balanced_accuracy.json").read_text())
    assert all(r["best_balanced_accuracy"] is None for r in best)


def test_export_integrity_and_no_absolute_paths(batch,modules):
    batch.audit()
    out=batch.export()
    manifest=json.loads((out/"manifest.json").read_text())
    for name,digest in manifest["files"].items():
        assert modules.artifacts.file_sha256(out/name)==digest
    assert manifest["join_keys"]==["dataset_id","split_id","seed"]
    frame=pd.read_parquet(out/"candidate_results.parquet")
    assert not frame.provenance.str.contains(str(batch.root),regex=False).any()


def test_trial_progress_survives_without_final_result(modules,tmp_path):
    p=tmp_path/"trials.json"
    values=modules.execution.TrialProgress(p)
    values.append(dict(config_id=1,status="ok",validation_score=.8))
    values.append(dict(config_id=2,status="error",validation_score=float("nan")))
    assert json.loads(p.read_text())==[dict(config_id=1,status="ok",validation_score=.8),
                                     dict(config_id=2,status="error",validation_score=None)]
    assert not (tmp_path/"result.json").exists()


def test_writer_lock(modules,tmp_path):
    with modules.execution.single_writer(tmp_path):
        with pytest.raises(RuntimeError,match="writer"):
            with modules.execution.single_writer(tmp_path):
                pytest.fail("Second writer acquired lock")


@pytest.mark.parametrize("kind",["timeout","resource_limit","native_crash"])
def test_monitored_worker_failure_handling(modules,batch,monkeypatch,kind):
    ex=modules.execution
    class Process:
        pid=12345
        returncode=-11 if kind=="native_crash" else None
        def poll(self): return self.returncode
    process=Process()
    monkeypatch.setattr(ex.subprocess,"Popen",lambda *a,**k:process)
    monkeypatch.setattr(ex,"terminate_worker",lambda p,grace:setattr(p,"returncode",-15))
    monkeypatch.setattr(ex.psutil,"virtual_memory",lambda:SimpleNamespace(total=100,available=90))
    monkeypatch.setattr(ex.psutil,"Process",lambda pid:SimpleNamespace(
        children=lambda **k:[],memory_info=lambda:SimpleNamespace(rss=20)))
    counter=iter(range(0,1000,10))
    monkeypatch.setattr(ex.time,"monotonic",lambda:next(counter))
    monkeypatch.setattr(ex.time,"sleep",lambda v:None)
    policy=dict(max_worker_ram_fraction=.1 if kind=="resource_limit" else .99,
        minimum_system_available_bytes=0,low_memory_consecutive_samples=3,
        candidate_timeout_seconds=1 if kind=="timeout" else 1000,terminate_grace_seconds=0,sample_interval_seconds=0)
    expected=batch.expected[next(iter(batch.contracts)),"lightgbm"]
    row,attempt,diag=ex.run_monitored(Path("fake.py"),batch.root,batch.output,expected,policy,batch.protocol_id)
    assert row["status"]=="error" and diag["failure_kind"]==kind
    assert (attempt/"resources.json").exists()


def test_cli_full_scope_fake_workers_and_resume(modules,batch,monkeypatch):
    cli=modules.cli
    events=[]
    class FakeBatch:
        protocol_id="id"
        contracts=batch.contracts
        expected=batch.expected
        def __init__(self,*args): pass
        def prepare(self): events.append("prepare")
        def assert_code_unchanged(self): pass
        def can_resume(self,d,m): return m=="lightgbm"
        def stamp_and_save(self,row,attempt,diag):
            events.append(("save",row["dataset_id"],row["model_id"]))
            return row
        def audit(self,**kwargs): return {"status":"PASS"}
        def export(self): pass
    def run(*args,**kwargs):
        e=args[3]
        if len(events)>1:
            assert events[-1][0]=="save"
        events.append(("run",e["dataset_id"],e["model_id"]))
        return dict(dataset_id=e["dataset_id"],model_id=e["model_id"],status="ok"),None,dict(
            elapsed_seconds=1,peak_worker_bytes=1,failure_kind=None)
    monkeypatch.setattr(cli,"ROOT",batch.root)
    (batch.root/"config/candidates").mkdir(parents=True)
    (batch.root/"config/candidates/full_benchmark.yaml").write_text(
        "minimum_free_disk_bytes: 0\nresource_probe_datasets: []\n")
    monkeypatch.setattr(cli,"BenchmarkArtifacts",FakeBatch)
    monkeypatch.setattr(cli,"run_monitored",run)
    assert cli.main(["--all","--resume"])==0
    runs=[e[1:] for e in events if isinstance(e,tuple) and e[0]=="run"]
    assert runs==[(d,m) for d in batch.contracts for m in cli.MODELS if m!="lightgbm"]


def test_prior_completeness_validation_ties_and_no_test_columns(batch,modules):
    d=next(iter(batch.contracts)); model="lightgbm_priortune_t_k25"
    trials=batch._trials()
    rows=trials[trials.dataset_id.eq(d)].copy()
    rows["status"]="ok"; rows["validation_score"]=.5
    parameters={c.config_id:modules.artifacts.effective_parameters(c,42,batch.contracts[d][2]) for c in batch.portfolio}
    metric,direction,_=modules.artifacts.selection_rule(batch.contracts[d][2])
    pv={"priortune":dict(selected_config_id=0,selected_validation_score=.5,selected_validation_metric=metric,
        selection_direction=direction,successful_trials=25,failed_trials=0,failure_policy="require_all_25",
        tie_break_rule="smallest_config_id",effective_parameters=parameters[0])}
    row=batch.placeholder(d,model); row["validation_score"]=.5
    assert batch._check_trials(row,pv,rows)==0
    pv["priortune"]["selected_config_id"]=1
    with pytest.raises(ValueError,match="winner"):
        batch._check_trials(row,pv,rows)
    pv["priortune"]["selected_config_id"]=0
    rows.loc[rows.index[0],"status"]="missing"
    with pytest.raises(ValueError,match="25 unique"):
        batch._check_trials(row,pv,rows)
    assert not any("test" in c for c in rows)


def test_full_adapter_defers_prior_test_until_explicit_winner_callback(modules,tmp_path):
    runner=modules.execution.FullBenchmarkRunner(project_root=ROOT,device="cpu")
    calls=[]
    class Split:
        seed=42
        split_id="holdout_0"
        fingerprint="csv"
        metadata={"shared_manifest_sha256":"split"}
        def portion(self,dataset,name):
            calls.append(name)
            return pd.DataFrame({"a":[1,2]}),pd.Series([0,1])
    dataset=SimpleNamespace(dataset_id="pmlb_fake",dataset_source="pmlb",categorical_columns=())
    def fake_run(model,*portions,**context):
        assert calls==["train","validation"]
        assert portions[-2:]==(None,None)
        assert callable(context["_load_test"])
        # The real selection engine is covered by prior tests. This boundary must
        # hand it a deferred callback and must not touch the test portion itself.
        return SimpleNamespace(provenance={})
    runner.run=fake_run
    runner.run_shared("lightgbm_priortune_t_k25",dataset,Split(),progress_path=tmp_path/"trials.json")
    assert calls==["train","validation"]


def test_relevant_code_guard(batch):
    path=batch.root/"one.py"; path.write_text("before")
    batch.protocol["files"]={"one.py":batch.__class__.__module__}
    with pytest.raises(ValueError,match="code/config changed"):
        batch.assert_code_unchanged()


@pytest.mark.parametrize("exit_race",[False,True])
def test_individual_pid_termination_and_exit_race(modules,monkeypatch,exit_race):
    ex=modules.execution
    events=[]
    class Process:
        pid=12345
        returncode=None
        def poll(self): return self.returncode
        def terminate(self): events.append("terminate_pid")
        def wait(self,timeout=None):
            if self.returncode is None:
                raise ex.subprocess.TimeoutExpired("fake",timeout)
            return self.returncode
        def kill(self):
            events.append("kill_pid")
            self.returncode=0 if exit_race else -9
            if exit_race: raise PermissionError("already exiting")
    monkeypatch.setattr(ex.psutil,"Process",lambda pid:SimpleNamespace(children=lambda **k:[]))
    monkeypatch.setattr(ex.os,"killpg",lambda *a:pytest.fail("Group signals must not be used"))
    p=Process()
    ex.terminate_worker(p,.01)
    assert p.returncode in [0,-9] and events==["terminate_pid","kill_pid"]


def test_missing_primary_artifact_is_not_recreated(batch):
    batch.table.unlink()
    with pytest.raises(ValueError,match="artifact is missing"):
        batch.prepare()
    assert not batch.table.exists()


@pytest.mark.parametrize("kind",["launch_error","invalid_record"])
def test_worker_infrastructure_and_protocol_errors_are_records(modules,batch,monkeypatch,kind):
    ex=modules.execution
    def popen(command,**kwargs):
        if kind=="launch_error":
            raise OSError("worker could not start")
        attempt=Path(command[command.index("--worker-attempt")+1])
        (attempt/"result.json").write_text('{"schema_version": 2, "dataset_id": "wrong"}')
        return SimpleNamespace(pid=12345,returncode=0,poll=lambda:0)
    monkeypatch.setattr(ex.subprocess,"Popen",popen)
    expected=batch.expected[next(iter(batch.contracts)),"lightgbm"]
    policy=dict(max_worker_ram_fraction=.55)
    row,attempt,diagnostic=ex.run_monitored(Path("fake.py"),batch.root,batch.output,expected,policy,batch.protocol_id)
    assert row["status"]=="error" and row["dataset_id"]==expected["dataset_id"]
    assert diagnostic["failure_kind"]==("unavailable_resource" if kind=="launch_error" else "protocol_mismatch")
    assert (attempt/"resources.json").exists()
