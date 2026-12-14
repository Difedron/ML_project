"""Stage 11: isolated benchmark on the frozen 119-dataset registry."""
import argparse
import json
from pathlib import Path
import shutil
import time

from _isolated_candidates import ROOT, MODELS
from _full_benchmark_execution import single_writer, run_monitored, worker
from _full_benchmark_artifacts import BenchmarkArtifacts
from meta_selector.artifacts import atomic_json
from meta_selector.paths import read_yaml_mapping


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--dataset")
    selection.add_argument("--resource-probes", action="store_true")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Verify inputs and prepare pending slots; no fits")
    parser.add_argument("--worker-attempt", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-protocol", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    output = ROOT / "data/derived/candidate_full_benchmark"
    if args.worker_attempt:
        if not args.dataset or not args.model or not args.worker_protocol:
            parser.error("Worker requires dataset, model, attempt and protocol")
        worker(ROOT, output, args.dataset, args.model, args.worker_attempt, args.worker_protocol)
        return 0
    if args.model and not args.dataset:
        parser.error("--model requires --dataset")
    if args.audit_only and (not args.all or args.resume or args.prepare_only):
        parser.error("--audit-only requires --all")
    started = time.monotonic()
    with single_writer(output):
        policy = read_yaml_mapping(ROOT / "config/candidates/full_benchmark.yaml")
        if shutil.disk_usage(ROOT).free < policy["minimum_free_disk_bytes"]:
            raise RuntimeError("Insufficient free disk for full benchmark")
        batch = BenchmarkArtifacts(ROOT, output)
        if args.dataset and args.dataset not in batch.contracts:
            parser.error("Dataset is not in the frozen full registry")
        batch.prepare()
        if args.audit_only or args.prepare_only:
            summary = batch.audit()
            if args.audit_only:
                batch.export()
            return 2 if summary["status"] == "FAIL" else 0
        datasets = policy["resource_probe_datasets"] if args.resource_probes else (
            [args.dataset] if args.dataset else list(batch.contracts))
        models = [args.model] if args.model else list(MODELS)
        reused = 0
        for dataset in datasets:
            for model in models:
                batch.assert_code_unchanged()
                if args.resume and batch.can_resume(dataset, model):
                    print(f"RESUMED {dataset}/{model}", flush=True)
                    reused += 1
                    continue
                print(f"RUNNING {dataset}/{model}", flush=True)
                row, attempt, diagnostic = run_monitored(Path(__file__).resolve(), ROOT, output,
                    batch.expected[dataset, model], policy, batch.protocol_id,
                    phase="resource_probe" if args.resource_probes else "full")
                saved = batch.stamp_and_save(row, attempt, diagnostic)
                print(f"SAVED {dataset}/{model}: {saved['status']}; {diagnostic['elapsed_seconds']:.1f}s; "
                      f"peak {diagnostic['peak_worker_bytes']/2**30:.2f} GiB; {diagnostic['failure_kind']}", flush=True)
                if saved.get("error_type") == "ProtocolIdentityError" or diagnostic["failure_kind"] == "protocol_mismatch":
                    print("STOP: implementation/protocol identity failure", flush=True)
                    summary = batch.audit(wall_clock_sec=time.monotonic()-started, reused=reused)
                    batch.export()
                    return 2
        sessions_path = output / "run_sessions.json"
        sessions = json.loads(sessions_path.read_text()) if sessions_path.exists() else []
        sessions.append(dict(phase="resource_probe" if args.resource_probes else "full",
            elapsed_seconds=time.monotonic()-started, datasets=datasets, models=models,
            reused=reused, candidate_protocol_id=batch.protocol_id))
        atomic_json(sessions_path, sessions)
        summary = batch.audit(wall_clock_sec=sum(s["elapsed_seconds"] for s in sessions), reused=reused)
        batch.export()
        return 2 if summary["status"] == "FAIL" else 0 if args.resource_probes else int(summary["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
