"""Stage 10: compute predictors on the frozen 119-dataset registry."""
import argparse
import os
from pathlib import Path
import re
import subprocess

import _bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check-only", action="store_true", help="Verify every frozen source/split, no computation")
    modes.add_argument("--smoke", action="store_true", help="Run the explicit stress cohort, save reusable checkpoints")
    modes.add_argument("--dataset-id", action="append", help="Diagnostic subset; repeat to select multiple datasets")
    modes.add_argument("--all", action="store_true", help="Full 119-dataset cohort, resume successful checkpoints")
    modes.add_argument("--_worker", help=argparse.SUPPRESS)
    parser.add_argument("--_checkpoint", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--run-id", default="stage10_v1")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int, default=0,
                        help="Optional per-dataset timeout; 0 means no timeout. No subsampling.")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9_]+",args.run_id) or args.threads < 1 or args.timeout_seconds < 0:
        parser.error("Invalid run-id, threads or timeout")
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = str(args.threads)
    from meta_selector import full_features as stage
    from meta_selector.paths import DEFAULT_PROJECT_ROOT as root
    if args._worker:
        if args._checkpoint is None:
            parser.error("Worker requires checkpoint")
        reg, config, names, protocol, feature_id = stage.frozen_contract(root,args.threads)
        entry = next(e for e in reg["datasets"] if e["dataset_id"] == args._worker)
        # Parent validates source/split; read-only loaders revalidate before extraction.
        stage.compute_dataset(root,entry,config,names,feature_id,args._checkpoint)
        return 0
    branch = subprocess.run(["git","branch","--show-current"],cwd=root,capture_output=True,text=True,check=True)
    if branch.stdout.strip() != "main":
        parser.error("Stage 10 must run in main, per the agreed contract")
    registry = stage.read_full_registry(project_root=root)
    ids = ([e["dataset_id"] for e in registry["datasets"]] if args.all or args.check_only
           else list(stage.SMOKE_IDS) if args.smoke else args.dataset_id)
    return stage.run(root,Path(__file__).resolve(),args.run_id,args.threads,ids,args.all,args.check_only,args.timeout_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
