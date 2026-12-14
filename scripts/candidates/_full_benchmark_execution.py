"""Isolated full-benchmark workers and bounded resource monitoring."""
from contextlib import contextmanager
import fcntl
import json
import logging
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import uuid

import psutil

from _isolated_candidates import MODELS, ROOT, worker_environment
from meta_selector.artifacts import atomic_json
from meta_selector.candidates import CandidateResult, PilotCandidateRunner
from meta_selector.candidates.pilot import LightGBMPriorTuneCandidate
from meta_selector.datasets.full_registry import load_full_dataset, load_full_shared_split
from meta_selector.datasets.shared_pilot import file_sha256


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@contextmanager
def single_writer(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".writer.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another full-benchmark writer holds the lock") from error
        try:
            stream.seek(0)
            stream.truncate()
            stream.write(str(os.getpid()))
            stream.flush()
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


class TrialProgress(list):
    def __init__(self, path):
        super().__init__()
        self.path = path

    def append(self, value):
        super().append(value)
        atomic_json(self.path, clean_json(list(self)))


class RecordedPriorTune(LightGBMPriorTuneCandidate):
    def _run_model(self, result, *args, **kwargs):
        result.validation_trials = TrialProgress(self.progress_path)
        return super()._run_model(result, *args, **kwargs)


class FullBenchmarkRunner(PilotCandidateRunner):
    """Reuse the existing dispatcher/wrappers, with an independent trial sink."""
    def run_shared(self, model_id, dataset, split, *, progress_path):
        candidate = self.candidates[model_id]
        if model_id == "lightgbm_priortune_t_k25":
            replacement = RecordedPriorTune(project_root=candidate.root, device=candidate.requested_device)
            replacement.progress_path = progress_path
            self.candidates[model_id] = candidate = replacement
        portions = [split.portion(dataset, part) for part in ("train", "validation")]
        context = {}
        if candidate.defer_test:
            portions.append((None, None))
            context["_load_test"] = lambda: split.portion(dataset, "test")
        else:
            portions.append(split.portion(dataset, "test"))
        result = self.run(model_id, *[v for pair in portions for v in pair], dataset_id=dataset.dataset_id,
                          split_id=split.split_id, seed=split.seed, dataset_source="pmlb",
                          categorical_columns=dataset.categorical_columns, **context)
        result.provenance["shared_split"] = dict(fingerprint=split.fingerprint,
            shared_manifest_sha256=split.metadata["shared_manifest_sha256"],
            rita_dataset_fingerprint=None, row_order="raw_csv_data_rows_zero_based")
        return result


def heartbeat(path, stop):
    while not stop.wait(2):
        metrics = {}
        torch = sys.modules.get("torch")
        if torch is not None and torch.backends.mps.is_available():
            try:
                metrics = dict(mps_allocated_bytes=torch.mps.current_allocated_memory(),
                               mps_driver_bytes=torch.mps.driver_allocated_memory())
            except RuntimeError:
                pass
        atomic_json(path, metrics)


def worker(root, output, dataset_id, model_id, attempt, protocol_id):
    protocol = json.loads((output / "protocol.json").read_text())
    if protocol["protocol_id"] != protocol_id:
        raise ValueError("Worker candidate protocol mismatch")
    dataset = load_full_dataset(dataset_id, project_root=root)
    split = load_full_shared_split(dataset_id, project_root=root, dataset=dataset)
    expected = next(e for e in protocol["expected"] if e["dataset_id"] == dataset_id and e["model_id"] == model_id)
    split.metadata["shared_manifest_sha256"] = expected["shared_split"]["shared_manifest_sha256"]
    if split.fingerprint != expected["shared_split"]["fingerprint"]:
        raise ValueError("Worker source fingerprint mismatch")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    for name in ("pilot", "priortune"):
        logging.getLogger("meta_selector.candidates." + name).setLevel(logging.DEBUG)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(attempt / "heartbeat.json", stop), daemon=True)
    thread.start()
    try:
        # Resolve auto once in native preflight. Never silently fall back in a worker.
        runner = FullBenchmarkRunner(project_root=root, device=expected["device"])
        result = runner.run_shared(model_id, dataset, split, progress_path=attempt / "trials.json")
        atomic_json(attempt / "result.json", clean_json(result.to_record()))
    finally:
        stop.set()
        thread.join(timeout=3)


def terminate_worker(process, grace):
    if process.poll() is not None:
        return
    # macOS can refuse group signalling even after the worker itself exits.
    # Snapshot this worker's descendants and address only these individual PIDs.
    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except psutil.Error:
        children = []
    try:
        try:
            process.terminate()
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            if process.poll() is None:
                try:
                    process.kill()
                except (ProcessLookupError, PermissionError):
                    if process.poll() is None:
                        raise
            process.wait(timeout=grace)
        except (ProcessLookupError, PermissionError):
            if process.poll() is None:
                raise
    finally:
        for child in children:
            try:
                if child.uids().real == os.getuid():
                    child.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(children, timeout=grace)
        for child in alive:
            try:
                if child.uids().real == os.getuid():
                    child.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(alive, timeout=grace)


def classify_failure(record, returncode=None):
    if record.get("status") == "ok":
        return None
    text = (record.get("error_type", "") + " " + record.get("error_message", "")).lower()
    if "protocol" in text or "fingerprint" in text:
        return "protocol_mismatch"
    if any(fragment in text for fragment in ("outofmemory", "out of memory", "cannot allocate memory", "not enough memory")):
        return "oom"
    if record.get("status") == "unavailable_exact_version" or "deviceunavailable" in text:
        return "unavailable_resource"
    return "native_crash" if returncode is not None and returncode < 0 else "model_error"


def failed_record(expected, error_type, message, elapsed, log):
    model_id = expected["model_id"]
    family, variant, version = MODELS[model_id]
    devices = re.findall(re.escape(model_id) + r" actual device: (cpu|mps|cuda)\b",
                         log.read_text(errors="replace"))
    return clean_json(CandidateResult(expected["dataset_id"], "holdout_0", model_id, version,
        expected["exact_model_id"], expected["validation_metric"], expected["validation_metric"],
        dataset_source="pmlb", seed=42, model_family=family, variant=variant,
        device=devices[-1] if devices else None, status="error", error_type=error_type,
        error_message=message, total_time_sec=elapsed, provenance={}).to_record())


def run_monitored(entrypoint, root, output, expected, policy, protocol_id, *, phase="full"):
    dataset_id, model_id = expected["dataset_id"], expected["model_id"]
    attempt = output / dataset_id / "attempts" / (model_id + "_" + uuid.uuid4().hex)
    attempt.mkdir(parents=True)
    log = attempt / "worker.log"
    started = time.monotonic()
    limit = int(psutil.virtual_memory().total * policy["max_worker_ram_fraction"])
    samples, peak, low, termination = [], 0, 0, None
    command = [sys.executable, str(entrypoint), "--dataset", dataset_id, "--model", model_id,
               "--worker-attempt", str(attempt), "--worker-protocol", protocol_id]
    with log.open("w") as stream:
        try:
            process = subprocess.Popen(command, cwd=root, env=worker_environment(output),
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            stream.write(f"Worker launch failed: {error}\n")
            stream.flush()
            elapsed = time.monotonic() - started
            diagnostics = dict(phase=phase, elapsed_seconds=elapsed, peak_worker_bytes=0,
                worker_limit_bytes=limit, returncode=None, termination="unavailable_resource",
                failure_kind="unavailable_resource", samples=[])
            atomic_json(attempt / "resources.json", diagnostics)
            return failed_record(expected, type(error).__name__, str(error), elapsed, log), attempt, diagnostics
        try:
            while process.poll() is None:
                rss = 0
                try:
                    parent = psutil.Process(process.pid)
                    for item in [parent, *parent.children(recursive=True)]:
                        try:
                            rss += item.memory_info().rss
                        except psutil.Error:
                            pass
                except psutil.Error:
                    pass
                available = psutil.virtual_memory().available
                sample = dict(elapsed_seconds=time.monotonic() - started, rss_bytes=rss, available_bytes=available)
                heartbeat_path = attempt / "heartbeat.json"
                if heartbeat_path.exists():
                    sample.update(json.loads(heartbeat_path.read_text()))
                peak = max(peak, rss, sample.get("mps_driver_bytes", 0))
                samples.append(sample)
                low = low + 1 if available < policy["minimum_system_available_bytes"] else 0
                if sample["elapsed_seconds"] > policy["candidate_timeout_seconds"]:
                    termination = "timeout"
                elif peak > limit or low >= policy["low_memory_consecutive_samples"]:
                    termination = "resource_limit"
                if termination:
                    atomic_json(attempt / "resources.json", dict(phase=phase,
                        elapsed_seconds=time.monotonic()-started, peak_worker_bytes=peak,
                        worker_limit_bytes=limit, termination=termination, samples=samples,
                        returncode=process.returncode, failure_kind=termination))
                    terminate_worker(process, policy["terminate_grace_seconds"])
                    break
                time.sleep(policy["sample_interval_seconds"])
        except BaseException:
            terminate_worker(process, policy["terminate_grace_seconds"])
            raise
    elapsed = time.monotonic() - started
    diagnostics = dict(phase=phase, elapsed_seconds=elapsed, peak_worker_bytes=peak, worker_limit_bytes=limit,
                       returncode=process.returncode, termination=termination, samples=samples)
    atomic_json(attempt / "resources.json", diagnostics)
    result_path = attempt / "result.json"
    if not termination and process.returncode == 0 and result_path.exists():
        try:
            record = json.loads(result_path.read_text())
            if (not isinstance(record, dict) or record.get("schema_version") != 2 or any(record.get(k) != expected[k]
                    for k in ("dataset_id", "model_id", "split_id", "seed", "model_family", "variant"))):
                raise ValueError("Worker protocol identity mismatch")
        except (ValueError, KeyError) as error:
            termination = "protocol_mismatch"
            record = failed_record(expected, "ProtocolIdentityError", str(error), elapsed, log)
    else:
        lines = log.read_text(errors="replace").strip().splitlines()
        detail = lines[-1][-2048:] if lines else "No worker output"
        record = failed_record(expected, {"timeout": "WorkerTimeout", "resource_limit": "WorkerResourceLimit"}.get(
            termination, "WorkerProcessError"),
            f"Worker ended: returncode={process.returncode}, termination={termination}; {detail}", elapsed, log)
    diagnostics["failure_kind"] = termination or classify_failure(record, process.returncode)
    atomic_json(attempt / "resources.json", diagnostics)
    return record, attempt, diagnostics
