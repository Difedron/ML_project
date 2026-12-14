"""One-off continuation of the Dec-12 pass; frozen worker/API sources stay unchanged.

This is an execution receipt, not a replacement model implementation. Only a
pre-recorded timeout/resource termination may be recovered after the worker exits.
Already failed attempts from this same pass remain failures, never resume successes.
"""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/candidates"))
from _full_benchmark_artifacts import BenchmarkArtifacts, provenance
from _full_benchmark_execution import single_writer, run_monitored, failed_record
from meta_selector.artifacts import atomic_json

PROTOCOL = "3a66df6137c13855409a419a8b296fba6846147836cdb1bcac1189bc19da18d1"
PASS_START = datetime.fromisoformat("2026-12-12T09:46:11.652156+03:00").timestamp()
DRIVER_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
STOP_REQUESTED = False


def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    raise KeyboardInterrupt("User requested stop")


def now():
    return datetime.now(ZoneInfo("Europe/Moscow")).isoformat()


def driver_receipt(recovery=False):
    return dict(driver_artifact=str(Path(__file__).relative_to(ROOT)), sha256=DRIVER_SHA,
                frozen_worker_protocol_id=PROTOCOL, termination_wait_recovery=recovery)


def ensure_children_exited():
    """Never overlap workers; address only this controller's own descendants."""
    children = psutil.Process(os.getpid()).children(recursive=True)
    for child in children:
        try:
            if child.uids().real != os.getuid():
                raise RuntimeError("Unexpected child owner")
            child.send_signal(signal.SIGKILL)
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(children, timeout=1)
    deadline = time.monotonic() + 60
    while alive and time.monotonic() < deadline:
        _, alive = psutil.wait_procs(alive, timeout=1)
    if alive:
        raise RuntimeError(f"Worker has not exited; refusing next model: {[c.pid for c in alive]}")


def recover_termination(batch, expected, attempt, supervisor_error):
    diagnostic = json.loads((attempt / "resources.json").read_text())
    kind = diagnostic.get("termination")
    if kind not in {"timeout", "resource_limit"} or diagnostic.get("failure_kind") != kind:
        raise RuntimeError("No recorded resource termination; do not invent an outcome")
    if kind == "timeout" and diagnostic["elapsed_seconds"] <= batch.policy["candidate_timeout_seconds"]:
        raise RuntimeError("Timeout has not been reached")
    ensure_children_exited()
    recovery = dict(recovered_at=now(), supervisor_error=str(supervisor_error),
                    worker_exit_confirmed=True, execution_supervision=driver_receipt(True),
                    original_resources_sha256=hashlib.sha256((attempt / "resources.json").read_bytes()).hexdigest(),
                    ignored_result_file=(attempt / "result.json").exists())
    atomic_json(attempt / "recovery.json", recovery)
    message = (f"Recorded {kind} at {diagnostic['elapsed_seconds']:.3f}s; supervisor wait exceeded grace; "
               "worker exit confirmed; no model scores recovered")
    row = failed_record(expected, "WorkerTimeout" if kind == "timeout" else "WorkerResourceLimit",
                        message, diagnostic["elapsed_seconds"], attempt / "worker.log")
    row["provenance"] = json.dumps({"execution_supervision": driver_receipt(True)})
    return row, diagnostic


def main():
    started = time.monotonic()
    with single_writer(OUTPUT):
        batch = BenchmarkArtifacts(ROOT, OUTPUT)
        if batch.protocol_id != PROTOCOL:
            raise RuntimeError("Frozen protocol differs")
        batch.prepare()
        frame = pd.read_parquet(batch.table)
        connect = frame[frame.dataset_id.eq("pmlb_connect_4") & frame.model_id.eq("tabpfn_2_6")].iloc[0]
        if connect.status == "missing":
            attempt = OUTPUT / "pmlb_connect_4/attempts/tabpfn_2_6_19c4045c163f4da79de659959c205b1b"
            row, diagnostic = recover_termination(batch, batch.expected["pmlb_connect_4", "tabpfn_2_6"],
                                                   attempt, "Original controller exited on subprocess.TimeoutExpired")
            batch.stamp_and_save(row, attempt, diagnostic)
            print("RECOVERED pmlb_connect_4/tabpfn_2_6: timeout (no scores)", flush=True)
        frame = pd.read_parquet(batch.table)
        prior = {(r.dataset_id, r.model_id): r for r in frame.itertuples()}
        plan = dict(started_at=now(), continuation_of_pass_started_at=PASS_START,
                    execution_supervision=driver_receipt(), expected_slots=476,
                    successful_already=int(frame.status.eq("ok").sum()),
                    failed_already=int(frame.status.eq("error").sum()),
                    remaining=int(frame.status.eq("missing").sum()))
        atomic_json(OUTPUT / "continuation_plan_20261212.json", plan)
        reused = attempted_errors = executed = 0
        for (dataset, model), expected in batch.expected.items():
            if STOP_REQUESTED:
                raise KeyboardInterrupt("User requested stop")
            batch.assert_code_unchanged()
            if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != DRIVER_SHA:
                raise RuntimeError("Execution driver changed")
            previous = prior[dataset, model]
            if previous.status == "ok":
                if not batch.can_resume(dataset, model):
                    raise RuntimeError(f"Previously successful row fails verification: {dataset}/{model}")
                reused += 1
                print(f"VERIFIED SUCCESS {dataset}/{model}", flush=True)
                continue
            if previous.status == "error":
                pv = json.loads(previous.provenance)
                attempt = ROOT / pv["full_benchmark"]["attempt"]
                if (attempt.stat().st_birthtime < PASS_START or
                    pv["full_benchmark"]["protocol_id"] != PROTOCOL or
                    previous.exact_model_id != expected["exact_model_id"] or
                    pv["shared_split"] != expected["shared_split"]):
                    raise RuntimeError("Failed row was not an already attempted slot in this pass")
                attempted_errors += 1
                print(f"ATTEMPTED ERROR IN THIS PASS {dataset}/{model}", flush=True)
                continue
            if previous.status != "missing":
                raise RuntimeError("Unknown outcome")
            ensure_children_exited()
            parent = OUTPUT / dataset / "attempts"
            before = set(parent.glob(model + "_*")) if parent.exists() else set()
            print(f"RUNNING {dataset}/{model}", flush=True)
            try:
                row, attempt, diagnostic = run_monitored(ROOT / "scripts/candidates/run_full_benchmark.py",
                    ROOT, OUTPUT, expected, batch.policy, PROTOCOL, phase="full")
                ensure_children_exited()
                pv = provenance(row)
                pv["execution_supervision"] = driver_receipt()
                row["provenance"] = json.dumps(pv, sort_keys=True)
            except subprocess.TimeoutExpired as error:
                if STOP_REQUESTED:
                    raise KeyboardInterrupt("User requested stop") from error
                fresh = set(parent.glob(model + "_*")) - before
                if len(fresh) != 1:
                    raise RuntimeError("Cannot identify failed worker attempt") from error
                attempt = fresh.pop()
                row, diagnostic = recover_termination(batch, expected, attempt, error)
            saved = batch.stamp_and_save(row, attempt, diagnostic)
            executed += 1
            print(f"SAVED {dataset}/{model}: {saved['status']}; {diagnostic['elapsed_seconds']:.1f}s; "
                  f"{diagnostic['failure_kind']}", flush=True)
            if saved.get("error_type") == "ProtocolIdentityError":
                raise RuntimeError("STOP: protocol mismatch")
        sessions_path = OUTPUT / "run_sessions.json"
        sessions = json.loads(sessions_path.read_text()) if sessions_path.exists() else []
        sessions.append(dict(phase="full_continuation", started_at=plan["started_at"], ended_at=now(),
            elapsed_seconds=time.monotonic()-started, reused=reused, already_failed_this_pass=attempted_errors,
            executed=executed, candidate_protocol_id=PROTOCOL, execution_supervision=driver_receipt()))
        atomic_json(sessions_path, sessions)
        summary = batch.audit(wall_clock_sec=sum(s["elapsed_seconds"] for s in sessions), reused=reused)
        summary["execution_state"] = "completed_all_slots"
        summary["execution_supervision"] = driver_receipt()
        atomic_json(OUTPUT / "run_summary.json", summary)
        batch.export()
        print("CONTINUATION FINISHED " + summary["status"], flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        main()
    except BaseException:
        ensure_children_exited()
        raise
