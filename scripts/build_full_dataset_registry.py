"""Static full PMLB audit and explicit scientific-contract freeze. Never runs models."""
import argparse
import json
import sys

import _bootstrap  # noqa: F401
from meta_selector.datasets.full_registry import audit_pool, freeze_registry, write_audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true", help="Write ignored audit artifacts only")
    mode.add_argument("--freeze", action="store_true", help="Audit and explicitly freeze tracked registry/splits")
    parser.add_argument("--project-root", help="Project checkout, defaults to this repository")
    args = parser.parse_args(argv)
    try:
        audit = audit_pool(project_root=args.project_root)
        write_audit(audit, project_root=args.project_root)
        summary = audit.summary
        print(json.dumps({key: summary[key] for key in (
            "found_total", "datasets_discovered", "materialized_csv", "eligible", "eligible_with_warning",
            "rejected", "unavailable", "development_pilot_count")}, indent=2))
        print("Excluded datasets:")
        for item in summary["exclusions"]:
            print(f"  {item['dataset_id']}: {', '.join(item['reason_codes'])}")
        print("Registry protocol ID:", summary["full_registry_protocol_id"])
        if args.freeze:
            freeze_registry(audit, project_root=args.project_root)
            print("FROZEN FOR FULL EXPERIMENT")
        else:
            print("AUDIT COMPLETE; tracked registry/splits were not written")
        return 0
    except Exception as error:
        print(f"Full registry failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
