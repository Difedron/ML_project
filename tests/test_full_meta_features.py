"""Stage-10 regression tests; never execute the full scientific cohort."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from meta_selector import full_features as ff
from meta_selector.artifacts import config_hash
from meta_selector.paths import DEFAULT_PROJECT_ROOT as ROOT


def test_frozen_real_contract_and_schema():
    registry, cfg, names, protocol, protocol_id = ff.frozen_contract(ROOT, 2)
    assert registry["full_registry_protocol_id"] == ff.REGISTRY_ID
    assert len(registry["datasets"]) == 119
    assert len(names) == 217
    assert set(ff.SMOKE_IDS) <= {d["dataset_id"] for d in registry["datasets"]}
    assert config_hash(protocol) == protocol_id
    assert ff.frozen_contract(ROOT, 3)[-1] != protocol_id


def test_source_and_split_bytes(tmp_path):
    p = tmp_path / "data/PMLB/example.csv"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"code,target\r\n0,1\r\n")
    m = tmp_path / "config/full_splits/pmlb_example/holdout_0.json"
    m.parent.mkdir(parents=True)
    manifest = {"indices":{"train":[0]}}
    m.write_text(json.dumps(manifest),encoding="utf-8")
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    e = dict(dataset_id="pmlb_example",path="data/PMLB/example.csv",file_sha256=sha(p),
             shared_manifest="pmlb_example/holdout_0.json",shared_manifest_sha256=sha(m),
             split_content_id=config_hash(manifest))
    ff.verify_inputs(tmp_path,[e])
    p.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError,match="Git LFS"):
        ff.verify_inputs(tmp_path,[e])
    p.write_bytes(b"code,target\r\n0,1\r\n")
    m.write_text("{}")
    with pytest.raises(ValueError,match="Split SHA"):
        ff.verify_inputs(tmp_path,[e])


def make_data():
    raw = pd.DataFrame(dict(code=np.arange(60)%3, low_cardinality_numeric=np.arange(60)%2,
                            quantity=np.arange(60,dtype=float)))
    target = pd.Series(np.arange(60)%2,name="target")
    entry = dict(dataset_id="pmlb_example", categorical_columns=["code"],
                 file_sha256="sha",shared_manifest_sha256="splitsha",split_content_id="splitid",
                 origin_group="group",is_development_pilot=False,origin_group_contains_development_pilot=False)
    dataset = SimpleNamespace(X=raw,y=target,categorical_columns=("code",))
    split = SimpleNamespace(train_indices=tuple(range(0,36)),validation_indices=tuple(range(36,48)),
        test_indices=tuple(range(48,60)),metadata={"full_registry_protocol_id":ff.REGISTRY_ID},
        second_stage_seed=43,fingerprint="sha")
    def portion(ds, part):
        assert part == "train"
        assert ds is dataset
        return ds.X.iloc[list(split.train_indices)].copy(),ds.y.iloc[list(split.train_indices)].copy()
    split.portion=portion
    return dataset,split,entry


def test_typing_and_train_only():
    ds,split,entry=make_data()
    before=ds.X.copy()
    X,y=ff.outer_train(ds,split,entry)
    assert len(X)==36 and list(X.select_dtypes("category"))==["code"]
    assert pd.api.types.is_numeric_dtype(X["low_cardinality_numeric"])
    assert X.index.equals(y.index)
    pd.testing.assert_frame_equal(ds.X,before)
    split.validation_indices=(0,48)
    with pytest.raises(ValueError,match="leakage"):
        ff.outer_train(ds,split,entry)


def test_missing_feature_is_not_error_but_wrong_schema_is():
    frame=pd.DataFrame([dict(name="example",value=np.nan,source="paper_features",status="undefined",
                             error_message="",provenance='{"warnings":["Mean of empty slice"]}')])
    expected=["feature::paper_features::example"]
    values,missing,notes=ff.feature_result(frame,expected,"paper_features")
    assert values=={expected[0]:None} and missing==expected and notes
    with pytest.raises(ValueError,match="names mismatch"):
        ff.feature_result(frame,expected+["feature::paper_features::other"],"paper_features")
    frame.loc[0,"status"]="error"
    with pytest.raises(ValueError,match="Extractor error"):
        ff.feature_result(frame,expected,"paper_features")


def test_error_classifications_are_explicit():
    assert ff.warning_kind("Can't extract feature: zero-size array")=="mathematically_undefined"
    assert ff.warning_kind("Can't extract feature: unexpected exception")=="unresolved_extractor_warning"
    assert ff.warning_kind("MemoryError: unable to allocate")=="resource_error"
    assert ff.error_kind("timed out")=="timeout"


def test_real_small_landmarker_cv_audit():
    ds,split,entry=make_data()
    X,y=ff.outer_train(ds,split,entry)
    config=ff.research_config(ROOT)["custom_landmarkers"]
    events=[]
    with ff.audit_inner_cv(X,y,config,events):
        table=ff.batch.run_custom_landmarkers(X,y,identity={"dataset_id":entry["dataset_id"]},
                                             config=config,split_provenance={"input_role":"outer_training_only"})
    expected=["feature::custom_landmarking::"+name for name in ff.custom.CUSTOM_FEATURE_NAMES]
    vals,errors,_=ff.landmarker_result(table,expected,events)
    assert not errors and len(vals)==10 and len(events)==15
    assert all(e["fit_status"]==e["score_status"]=="ok" and e["preprocessing_fit_calls"]==1 for e in events)


def test_compute_checkpoint_schema_resume_and_failure(tmp_path,monkeypatch):
    ds,split,entry=make_data()
    _,config,names,_,pid=ff.frozen_contract(ROOT,2)
    monkeypatch.setattr(ff,"load_full_dataset",lambda *a,**k: ds)
    monkeypatch.setattr(ff,"load_full_shared_split",lambda *a,**k: split)
    def simulated_pymfe(X,y,**kwargs):
        assert len(X)==36 and tuple(X.index)==split.train_indices
        assert list(X.select_dtypes("category"))==["code"]
        ff.extraction._pymfe_input(X)
        paper=[p.split("::")[-1] for p in names if p.startswith("feature::paper_features::")]
        message = "Can't summarize feature 'can_cor' with summary 'sd'. Will set it as 'np.nan'."
        return pd.DataFrame([dict(name=n,value=len(X) if n=="nr_inst" else (np.nan if n=="can_cor.sd" else .5),
                                  source="paper_features",status="undefined" if n=="can_cor.sd" else "ok",
                                  error_message="",provenance=json.dumps({"warnings":[message]} if n=="can_cor.sd" else {}))
                             for n in paper])
    monkeypatch.setattr(ff.batch,"extract_pymfe",simulated_pymfe)
    path=tmp_path/"checkpoint.json"
    record=ff.compute_dataset(ROOT,entry,config,names,pid,path)
    assert record["status"]=="ok",record
    assert record["phases"]["paper_features"]["undefined"] == ["feature::paper_features::can_cor.sd"]
    assert record["phases"]["paper_features"]["warnings"][0]["kind"] == "mathematically_undefined"
    assert not record["phases"]["paper_features"]["errors"]
    assert ff.resumable(ff.read_json(path),ff.input_identity(entry,pid),names)
    assert sum(len(p["values"]) for p in record["phases"].values())==217
    assert len(record["fold_events"])==15
    with pytest.raises(ValueError,match="identity mismatch"):
        ff.resumable(record,ff.input_identity(entry,"newprotocol"),names)
    record["phases"]["custom_landmarking"]["values"].pop(next(iter(record["phases"]["custom_landmarking"]["values"])))
    with pytest.raises(ValueError,match="Incomplete"):
        ff.resumable(record,ff.input_identity(entry,pid),names)
    def bad(*a,**k): raise MemoryError("synthetic")
    monkeypatch.setattr(ff.batch,"extract_pymfe",bad)
    failed=ff.compute_dataset(ROOT,entry,config,names,pid,tmp_path/"failed.json")
    assert failed["status"]=="partial"
    assert failed["phases"]["paper_features"]["errors"][0]["kind"]=="resource_error"
    assert len(failed["phases"]["custom_landmarking"]["values"])==10
    assert not ff.resumable(failed,ff.input_identity(entry,pid),names)


def test_finalize_partial_never_publishes_canonical(tmp_path):
    registry,_,names,protocol,pid=ff.frozen_contract(ROOT,2)
    pilot=tmp_path/ff.PILOT
    pilot.mkdir(parents=True)
    (pilot/"pmlb_pilot_meta_features_217.csv").write_bytes(
        (ROOT/ff.PILOT/"pmlb_pilot_meta_features_217.csv").read_bytes())
    run=tmp_path/ff.DERIVED/"test"
    run.mkdir(parents=True)
    summary=ff.finalize(tmp_path,run,registry,names,protocol,pid,[],True)
    assert summary["status"]=="FAIL" and not (tmp_path/ff.OUTPUT).exists()
    partial=pd.read_csv(run/"partial_217.csv")
    assert partial.shape==(119,221) and list(partial)==ff.IDENTITY+names
    assert partial[names].isna().all().all()


def test_success_export_roundtrip_on_synthetic_records(tmp_path):
    pytest.importorskip("pyarrow")
    registry,_,names,protocol,pid=ff.frozen_contract(ROOT,2)
    pilot=tmp_path/ff.PILOT
    pilot.mkdir(parents=True)
    pilot_csv=ROOT/ff.PILOT/"pmlb_pilot_meta_features_217.csv"
    (pilot/pilot_csv.name).write_bytes(pilot_csv.read_bytes())
    old=pd.read_csv(pilot_csv,float_precision="round_trip").set_index("dataset_id")
    run=tmp_path/ff.DERIVED/"test"
    for entry in registry["datasets"]:
        did=entry["dataset_id"]
        # Fabricated test fixtures only; never used by the scientific run.
        values={p:(ff.float_or_none(old.loc[did,p]) if did in old.index else .5) for p in names}
        phases={n:dict(status="ok",errors=[],warnings=[],undefined=[],seconds=.1,
                       values={p:v for p,v in values.items() if p.startswith(f"feature::{n}::")}) for n in ff.PHASES}
        events=[dict(model_id=m,fold=f,fit_status="ok",score_status="ok")
                for m in ff.custom.CUSTOM_LANDMARKER_MODELS for f in range(3)]
        ff.atomic_json(run/"checkpoints"/did/"fixture.json",
                       dict(identity=ff.input_identity(entry,pid),status="ok",outer_train_audit=True,pymfe_audit={"rows":1},
                            phases=phases,fold_events=events))
    (tmp_path/".cache").mkdir()
    (tmp_path/".cache/stage10_tests.log").write_text("9 passed in 1.0s\n")
    result=ff.finalize(tmp_path,run,registry,names,protocol,pid,[e["dataset_id"] for e in registry["datasets"]],True)
    assert result["status"]=="PASS" and result["successful_fits"]==1785
    output=tmp_path/ff.OUTPUT
    df=pd.read_parquet(output/"pmlb_full_meta_features_217.parquet")
    assert df.shape==(119,221) and list(df)==ff.IDENTITY+names
    assert ff.read_json(output/"manifest.json")["status"]=="PASS"


def test_binary_canonical_correlation_sd_warning_is_expected_only_in_context():
    message = "Can't summarize feature 'can_cor' with summary 'sd'. Will set it as 'np.nan'."
    missing = ["feature::paper_features::can_cor.sd"]
    context = dict(namespace="paper_features", missing=missing, n_classes=2)
    assert ff.warning_kind(message, **context) == "mathematically_undefined"
    assert ff.warning_kind(message) == "unresolved_extractor_warning"
    assert ff.warning_kind(message, **dict(context, n_classes=3)) == "unresolved_extractor_warning"
    assert ff.warning_kind(message, **dict(context, missing=[])) == "unresolved_extractor_warning"
    assert ff.warning_kind(message, **dict(context, namespace="controls")) == "unresolved_extractor_warning"
    assert ff.warning_kind(message.replace("can_cor", "other"), **context) == "unresolved_extractor_warning"
    assert ff.warning_kind(message + " MemoryError", **context) == "resource_error"


@pytest.mark.parametrize("feature,raw", [
    ("g_mean", [np.nan, 2., 1.]),
    ("h_mean", [np.nan, 2., 1.]),
    ("cor", [np.nan, .5, np.nan]),
    ("kurtosis", [1., np.nan, 2.]),
    ("skewness", [1., np.nan, 2.]),
])
def test_domain_evidence_for_summary_nan(feature, raw):
    N = np.array([[-2., 2., 1.], [1., 2., 2.], [3., 2., 4.]])
    ev = ff.summary_evidence(feature, raw, N, 1)
    message = f"Can't summarize feature '{feature}' with summary 'mean'. Will set it as 'np.nan'."
    missing = [f"feature::paper_features::{feature}.mean"]
    kw = dict(namespace="paper_features", missing=missing, evidence={feature:ev})
    assert ff.warning_kind(message, **kw) == "mathematically_undefined"
    assert ff.warning_kind(message, **dict(kw, evidence={})) == "unresolved_extractor_warning"
    assert ff.warning_kind(message, **dict(kw, missing=[])) == "unresolved_extractor_warning"
    # Same count of NaNs, but in the wrong positions: must not be approved.
    bad = ff.summary_evidence(feature, np.roll(raw, 1), N, 1)
    assert ff.warning_kind(message, **dict(kw, evidence={feature:bad})) == "unresolved_extractor_warning"
    assert ff.warning_kind(message + " MemoryError", **kw) == "resource_error"


def test_recursion_budget_restored_on_exception():
    import sys
    old = sys.getrecursionlimit()
    with pytest.raises(RuntimeError, match="synthetic"):
        with ff.pymfe_recursion_budget():
            assert sys.getrecursionlimit() >= 10000
            raise RuntimeError("synthetic")
    assert sys.getrecursionlimit() == old


@pytest.mark.parametrize("correlation", [1.0, -1.0])
def test_exact_canonical_singularity_is_logged_and_preserved_as_nan(correlation):
    names = ["lh_trace", "roy_root"]
    keys = [f"feature::paper_features::{n}" for n in names]
    table = pd.DataFrame([dict(name=n,value=np.inf,source="paper_features",status="undefined",
                               error_message="",provenance="{}") for n in names])
    evidence = {"can_cor": ff.summary_evidence("can_cor", [correlation], None, 1)}
    values, missing, notes = ff.feature_result(table, keys, "paper_features", evidence=evidence)
    assert values == dict.fromkeys(keys) and missing == keys and len(notes) == 2
    for note in notes:
        assert ff.warning_kind(note, namespace="paper_features", missing=missing,
                               evidence=evidence) == "mathematically_undefined"
        assert ff.warning_kind(note, namespace="paper_features", missing=missing,
                               evidence={}) == "unresolved_extractor_warning"
    assert np.isposinf(table.value).all()  # input results remain intact


@pytest.mark.parametrize("feature,raw,correlations,status,namespace", [
    ("lh_trace", np.inf, [.9999999999999999], "undefined", "paper_features"),
    ("lh_trace", np.inf, [np.nan, 1.], "undefined", "paper_features"),
    ("lh_trace", np.inf, [1., 1.01], "undefined", "paper_features"),
    ("lh_trace", -np.inf, [1.], "undefined", "paper_features"),
    ("lh_trace", np.inf, [1.], "ok", "paper_features"),
    ("other", np.inf, [1.], "undefined", "paper_features"),
    ("lh_trace", np.inf, [1.], "undefined", "controls"),
])
def test_other_infinite_values_still_fail(feature,raw,correlations,status,namespace):
    table = pd.DataFrame([dict(name=feature,value=raw,source=namespace,status=status,
                               error_message="",provenance="{}")])
    evidence = {"can_cor": ff.summary_evidence("can_cor", correlations, None, 1)}
    with pytest.raises(ValueError,match="Infinite predictor"):
        ff.feature_result(table, [f"feature::{namespace}::{feature}"], namespace, evidence=evidence)
