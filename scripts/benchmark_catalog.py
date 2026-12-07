"""Build the public benchmark inventory from a release checkout, independent of measured rows."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from baseline_contracts import comparison_identity


def build(checkout):
    # This command runs in the product's CPU development environment when updating the inventory.
    sys.path[:0] = [str(checkout / "src"), str(checkout)]
    from benchmarks.api import cases
    from scripts.ci.ascend_public_scope import PUBLIC_OPERATORS, UPSTREAM_REVISION
    from tileops.manifest import load_manifest

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", "src/tileops/manifest", "benchmarks/api.py"],
        cwd=checkout,
        check=True,
    )
    manifest = load_manifest()
    operators = {}
    for op in sorted(PUBLIC_OPERATORS):
        entry = manifest[op]
        workloads = {}
        for case in cases(op):
            name, case_id, params = comparison_identity(op, case.id, case.params)
            if (name, case_id) != (op, case.id) or case.id in workloads:
                raise ValueError(f"Ambiguous public workload {op}/{case.id}")
            workloads[case.id] = hashlib.sha256(params.encode()).hexdigest()
        operators[op] = {"family": entry["family"], "cases": workloads}
    return {"source_commit": commit, "upstream_revision": UPSTREAM_REVISION, "operators": operators}


def public_rows(catalog, rows):
    """Use public names only and admit older measurements only under identical contracts."""
    entries = catalog["operators"]
    matched = {}
    timings = {}
    for row in rows:
        op, case, params = comparison_identity(row["op"], row["case"], row["workload"]["params"])
        if (
            op not in entries
            or entries[op]["cases"].get(case) != hashlib.sha256(params.encode()).hexdigest()
        ):
            continue
        if row.get("tileops_latency_us") is not None:
            timing = {k: v for k, v in row.items() if k.startswith("tileops_")}
            previous = timings.get((op, case))
            if previous is None or timing.get("tileops_date", "") > previous.get(
                "tileops_date", ""
            ):
                timings[op, case] = timing
            elif (
                timing.get("tileops_date", "") == previous.get("tileops_date", "")
                and timing["tileops_latency_us"] != previous["tileops_latency_us"]
            ):
                raise ValueError(f"Conflicting device times for {op}/{case}")
        key = (op, case, row["library"])
        # The released measurement under the current public name supersedes its legacy spelling.
        rank = (row["op"] != op or row["case"] != case, bool(row.get("requested_library")))
        if key in matched:
            previous_rank, previous = matched[key]
            if rank == previous_rank and row.get("measurement_id") != previous.get(
                "measurement_id"
            ):
                raise ValueError(f"Ambiguous benchmark measurements for {key}")
            if rank >= previous_rank:
                continue
        public_params = json.loads(params)
        workload = dict(
            op=op,
            case_id=case,
            family=entries[op]["family"],
            params=public_params,
            tensors={
                k: v
                for k, v in public_params.items()
                if isinstance(v, list)
                and len(v) == 2
                and isinstance(v[0], list)
                and isinstance(v[1], str)
            },
        )
        matched[key] = rank, dict(row, op=op, case=case, workload=workload)

    paired = {(op, case) for op, case, library in matched if library is not None}
    visible = []
    for (op, case, library), (_, row) in matched.items():
        if library is None and (op, case) in paired:
            continue
        if (op, case) in timings:
            row.update(timings[op, case])
            row["ratio"] = (
                row["latency_us"] / row["tileops_latency_us"] if library is not None else None
            )
        visible.append(row)
    covered = {(r["op"], r["case"]) for r in visible}
    for op, entry in entries.items():
        for case in entry["cases"]:
            if (op, case) not in covered:
                visible.append(
                    dict(
                        op=op,
                        case=case,
                        library=None,
                        workload={"family": entry["family"]},
                        latency_us=None,
                        tileops_latency_us=None,
                        ratio=None,
                    )
                )
    return visible


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    catalog = build(args.checkout.resolve())
    args.output.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
