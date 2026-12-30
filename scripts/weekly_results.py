"""Export a FlagGems-style weekly bundle from Ascend nightly evidence, without device access."""

import argparse
import csv
import datetime as dt
import hashlib
import html
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from zoneinfo import ZoneInfo

from baseline_contracts import comparison_identity, normalize

SHANGHAI = ZoneInfo("Asia/Shanghai")
DTYPES = {
    "float16": "fp16",
    "float32": "fp32",
    "bfloat16": "bf16",
    "complex64": "cf64",
    "int16": "int16",
    "int32": "int32",
    "int8": "int8",
    "uint8": "uint8",
    "int64": "int64",
    "bool": "bool",
    "float8_e4m3fn": "f8-e4m3fn",
    "float8_e5m2": "f8-e5m2",
    "float64": "fp64",
    "complex128": "cf128",
    "float8_e8m0fnu": "f8-e8m0fnu",
}
STATUSES = ("passed", "failed", "skipped", "not_found", "error", "timeout")


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def valid_time(x):
    return isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def mean(values):
    values = [v for v in values if valid_time(v)]
    return statistics.fmean(values) if values else None


def baseline_index(snapshot):
    groups = defaultdict(lambda: {"rows": [], "historical_rows": []})
    retired = set(snapshot.get("retired_measurement_ids", []))
    for section in ("rows", "historical_rows"):
        for b in snapshot.get(section, []):
            if b["measurement_id"] not in retired:
                groups[comparison_identity(b["op"], b["case"], b["workload"]["params"])][
                    section
                ].append(b)
    return groups


def fastest(groups, op, case, params):
    group = groups.get(comparison_identity(op, case, params))
    if not group:
        return None
    from pr_performance import matching_baselines

    matches = matching_baselines(group, op, case, params)
    eligible = [r for r in matches if valid_time(r.get("latency_us"))]
    return min(eligible, key=lambda b: b["latency_us"], default=None)


def tensor_descriptor(t):
    if t is None:
        return None
    if hasattr(t, "items") and not isinstance(t, dict):  # typed manifest Elements
        return [tensor_descriptor(item) for item in t.items]
    shape, dtype = t
    return {"shape": list(shape), "dtype": dtype}


def descriptor(case):
    call = case._call
    inputs = {k: tensor_descriptor(call.tensors.get(k)) for k in call.signature.inputs}
    dtypes = []
    shapes = []
    for name, v in inputs.items():
        if name in getattr(call, "scalars", {}):
            inputs[name] = call.scalars[name]
            shapes.append(call.scalars[name])
            continue
        tensors = v if isinstance(v, list) else [v]
        dtypes.extend(t["dtype"] for t in tensors if t)
        shapes.append([t["shape"] for t in v] if isinstance(v, list) else v["shape"] if v else None)
    params = normalize(case.params)
    shapes.extend(params[k] for k in call.signature.params if k in params)
    # Factory operators such as Alibi have scalar arguments and only an output tensor.
    if not dtypes:
        for name in call.signature.outputs:
            value = tensor_descriptor(call.tensors.get(name))
            tensors = value if isinstance(value, list) else [value]
            dtypes.extend(t["dtype"] for t in tensors if t)
    # Index tensors often precede the data tensor (e.g. embedding). Preserve all operand dtypes too.
    dtype = next(
        (d for d in dtypes if d.startswith(("float", "bfloat", "complex"))),
        next(iter(dtypes), "unspecified"),
    )
    return dtype, inputs, shapes, params


def summarize(groups):
    data = {}
    for dtype, details in groups.items():
        measured = [r for r in details if valid_time(r["latency"])]
        paired = [r for r in measured if valid_time(r["speedup"])]
        data[DTYPES.get(dtype, dtype)] = {
            "result": "OK" if paired else "N/A",
            "speedup": mean(r["speedup"] for r in paired),
            "base": mean(r["latency_base"] for r in paired),
            "gems": mean(r["latency"] for r in measured),
            "shape_count": len(measured),
            "paired_shape_count": len(paired),
        }
    return data, mean(v["speedup"] for v in data.values())


def report_status(counts):
    for key in ("error", "failed", "timeout", "not_found", "skipped", "passed"):
        if counts[key]:
            return "NotFound" if key == "not_found" else key.title()
    return "Skipped"


def valid_receipt(r, op=None):
    from guard_policy import valid_guard, valid_segment

    g = r.get("guard_metadata") or {}
    if "observation_schema" in g:
        return (r.get("result") or {}).get("source_changed") is False and (
            (r.get("guard_exit_code") == 0 and valid_guard(g))
            or (r.get("guard_exit_code") == 78 and op and valid_segment(g, op))
        )
    return (
        r.get("guard_exit_code") == 0
        and g.get("exit_code") == 0
        and g.get("phase") == "finished"
        and g.get("performance_valid") is True
        and g.get("workload_completed") is True
        and g.get("workload_exit_code") == 0
        and g.get("visibility_lost") is False
        and g.get("conflict_detected") is False
        and (r.get("result") or {}).get("source_changed") is False
    )


def op_results(folder, op, family, descriptors, measurements, receipt, groups, logs):
    acc, perf = {}, defaultdict(list)
    acc_counts, perf_counts = Counter(), Counter()
    acc_log, perf_log, errors = [], [], []
    guarded = valid_receipt(receipt, op)
    for cid, (dtype, inputs, shapes, params) in descriptors.items():
        row = measurements.get(cid, {})
        if row and (row["op"] != op or normalize(row["params"]) != params):
            raise ValueError(f"{op}/{cid}: observed and declared workloads differ")
        check = row.get("correctness") or {}
        accurate = (
            row.get("status") == "passed"
            and row.get("input_preserved") is True
            and check.get("checked_outputs", 0) > 0
            and check["checked_outputs"] == check.get("total_outputs")
            and not check.get("unchecked_reason")
            and (receipt.get("result") or {}).get("source_changed") is False
        )
        # Failed combined measurements can fail before output comparison; retain the actual reason.
        status = "passed" if accurate else "error" if row else "not_found"
        reason = (
            None
            if accurate
            else (
                row.get("error")
                or check.get("unchecked_reason")
                or ("No completed verified result" if row else "Case did not produce a result")
            )
        )
        node = f"manifest/{op}::{cid}"
        acc[node] = dict(
            params=params, result=status, opname=[op], reason=reason, correctness=check
        )
        acc_counts[status] += 1
        m = row.get("measurement") or {}
        ok = (
            accurate
            and guarded
            and row.get("raw_replayed") is True
            and valid_time(m.get("latency_ms"))
        )
        ms = m["latency_ms"] if ok else None
        b = fastest(groups, op, cid, params)
        base_ms = b["latency_us"] / 1000 if b else None
        ratio = base_ms / ms if ok and b else None
        missing = None if b else "No eligible matching released baseline"
        err = None if ok else reason or "Performance receipt or raw profile replay incomplete"
        perf_status = "passed" if ratio else "skipped" if ok else "error" if row else "not_found"
        perf_counts[perf_status] += 1
        work = row.get("weekly_work") or {}
        moved, flops = work.get("bytes"), work.get("flops")
        perf[dtype].append(
            dict(
                legacy_shape=None,
                shape_detail=shapes,
                latency_base=base_ms,
                latency=ms,
                gbps_base=moved / base_ms / 1e6 if moved is not None and base_ms else None,
                gbps=moved / ms / 1e6 if moved is not None and ms else None,
                speedup=ratio,
                accuracy=None,
                candidate_accuracy=check,
                tflops=flops / ms / 1e9 if flops is not None and ms else None,
                roofline=work,
                utilization=None,
                compared_speedup=None,
                base_miss_reason=missing,
                time_share=None,
                error_msg=err,
                case_id=cid,
                inputs=inputs,
                workload_config=params,
                selected_source=b.get("actual_library", b["library"]) if b else None,
                baseline_library=b["library"] if b else None,
                baseline_measurement_id=b["measurement_id"] if b else None,
                baseline_protocol=b.get("protocol") if b else None,
                timing_protocol=m.get("measurement_protocol"),
                candidate_samples_ms=m.get("latency_samples_ms") if ok else None,
                candidate_warmups=m.get("warmup"),
                repeats=m.get("repeats"),
                flush_bytes=m.get("flush_bytes"),
                measurement_run_id=receipt.get("measurement_run_id"),
                seed=row.get("seed"),
            )
        )
        acc_log.append(f"{cid} {status}")
        perf_log.append(f"{cid} {perf_status} device_ms={ms} baseline_ms={base_ms}")
        if err or missing:
            errors.append(f"{cid} {err or missing}")
    dst = folder / op
    dst.mkdir()
    astatus, pstatus = report_status(acc_counts), report_status(perf_counts)
    write(dst / "accuracy_result.json", acc)
    write(
        dst / "performance_result.json",
        {
            op: dict(
                details=[
                    dict(
                        op_name=op, dtype="torch." + dtype, mode="kernel", level="core", result=rows
                    )
                    for dtype, rows in perf.items()
                ],
                result=pstatus.lower(),
                test_case=f"manifest/{op}",
                reason="; ".join(errors) or None,
            )
        },
    )
    # These are logs of exported checks; the nightly raw artifact holds the combined runner log.
    for name, lines in (
        ("accuracy_stdout", acc_log),
        ("accuracy_stderr", [f"{k}: {v['reason']}" for k, v in acc.items() if v["reason"]]),
        ("performance_stdout", perf_log),
        ("performance_stderr", errors),
    ):
        (dst / (name + ".log")).write_text("".join(line + "\n" for line in lines))
    data, avg = summarize(perf)
    return dict(
        customized=False,
        labels=[family],
        accuracy=dict(
            total=len(acc),
            skipped=acc_counts["skipped"],
            failed=acc_counts["failed"],
            passed=acc_counts["passed"],
            errors=acc_counts["error"] + acc_counts["not_found"],
            status=astatus,
            exit_code=0 if astatus == "Passed" else 1,
            duration=None,
            data_file=f"{op}/accuracy_result.json",
            details_mode="external",
        ),
        performance=dict(
            duration=None,
            exit_code=0 if pstatus == "Passed" else 1,
            data_file=f"{op}/performance_result.json",
            data=data,
            status=pstatus,
            test_case=f"manifest/{op}",
            speedup_source="origin",
            details_mode="external",
            perf_avg=avg,
            note="; ".join(errors) or None,
        ),
        combined_duration=(receipt.get("result") or {}).get("seconds"),
        runner_batch=logs,
    )


def version(path, key="version"):
    if path.is_file():
        for line in path.read_text(errors="replace").splitlines():
            k, sep, value = line.partition("=")
            if sep and k.lower() == key:
                return value.strip()
    return None


def environment(check, hw, commit):
    if check.get("status") != "passed" or check.get("errors"):
        raise ValueError("A verified benchmark toolchain report is required")
    packages = check["packages"]
    root = Path(os.environ.get("ASCEND_RUNTIME_ROOT", "/usr/local/Ascend/cann-9.1.0"))
    runtime = version(root / (check["machine"] + "-linux") / "ascend_toolkit_install.info")
    os_info = platform.freedesktop_os_release()
    return dict(
        architecture=check["machine"],
        os_name=os_info["ID"],
        os_release=os_info["VERSION_ID"],
        python=check["python"],
        torch=dict(version=packages["torch"], device_name=hw.get("device")),
        torch_npu=dict(version=packages["torch-npu"]),
        tilelang=dict(version=packages["tilelang"]),
        tileops=dict(library_name="TileOPs", commit=commit, vendor="Huawei", device="npu"),
        triton=dict(version=check.get("reference_runtime", {}).get("packages", {}).get("triton")),
        vendor="Huawei",
        device=hw.get("device"),
        device_type="npu",
        driver=version(Path("/usr/local/Ascend/driver/version.info")),
        runtime="CANN",
        runtime_version=runtime,
        hardware=hw,
        toolchain_profile=check["profile"],
    )


def tables(folder, summary):
    results = summary["result"]
    columns = list(DTYPES.values())
    columns += sorted(
        {dtype for v in results.values() for dtype in v["performance"]["data"]} - set(columns)
    )
    header = [
        "No.",
        "ID",
        "AccRes",
        "AccStat(pass/fail/skip)",
        "PerfRes",
        *columns,
        "PerfAvg",
        "Note",
    ]
    rows = [header]

    def fmt(v):
        return "" if v is None else f"{v:.3f}"

    for i, (name, v) in enumerate(sorted(results.items()), 1):
        a, p = v["accuracy"], v["performance"]
        rows.append(
            [
                i,
                name,
                a["status"],
                f"{a['passed']}/{a['failed'] + a['errors']}/{a['skipped']}",
                p["status"],
                *(fmt(p["data"].get(c, {}).get("speedup")) for c in columns),
                fmt(p["perf_avg"]),
                p["note"] or "",
            ]
        )
    with (folder / "result.csv").open("w", newline="") as f:
        csv.writer(f).writerows(rows)

    def table(rows):
        parts = ["<table>"]
        for i, row in enumerate(rows):
            tag = "th" if i == 0 else "td"
            parts.append(
                "<tr>" + "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in row) + "</tr>"
            )
        return "".join(parts) + "</table>"

    (folder / "result.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Ascend 950 weekly results</title>'
        "<style>body{font:16px system-ui}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:.3em}th{background:#eee}</style>"
        "<h1>TileOPs on Ascend 950</h1><h2>Test environment</h2>"
        + table(
            [
                ["Setting", "Value"],
                *[
                    [k, json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v]
                    for k, v in summary["env"].items()
                ],
            ]
        )
        + "<h2>Results</h2><p>Device latency in ms. PerfAvg gives each available dtype equal weight.</p>"
        + table(rows)
        + "</html>"
    )


def archive_report(evidence, source, baseline, toolchain, destination, run_id, attempt):
    from benchmarks.api import cases
    from tileops.manifest import load_manifest

    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    selection = read(evidence / "selection.json")
    actual_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True
    ).strip()
    identity = read(evidence / "identity.json")
    if identity["commit"] != actual_commit:
        raise ValueError("Report checkout differs from the measured source")
    receipts = read(evidence / "receipts.json") if (evidence / "receipts.json").is_file() else {}
    snapshot = evidence / "snapshot"
    complete = (snapshot / "sha256.json").is_file()
    rows = defaultdict(dict)
    if complete:
        from ascend950_snapshot import validate

        validate(snapshot)
        meta = read(snapshot / "meta.json")
        if (
            meta["selection_scope"] != "all"
            or meta["commit"] != actual_commit
            or str(meta["run_id"]) != run_id
            or str(meta["run_attempt"]) != attempt
        ):
            raise ValueError("Snapshot identity or scope mismatch")
        baseline_data = read(snapshot / "baseline-before.json")
        receipts = read(snapshot / "receipts.json")
        for v in read(snapshot / "measurements.json"):
            rows[v["op"]][v["case_id"]] = v
    else:
        # Incomplete batches do not establish valid timing for the weekly summary.
        from complete_profile import replay_coverage
        from nightly_snapshot import receipt_directory

        release = read(baseline / "latest-release.json")
        raw = (baseline / "snapshot.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != release["snapshot_sha256"]:
            raise ValueError("Frozen baseline digest mismatch")
        baseline_data = json.loads(raw)
        for op in selection["operators"]:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", op):
                raise ValueError("Invalid operator identifier")
            file = receipt_directory(evidence, op, receipts.get(op, {})) / "results.jsonl"
            if file.is_file():
                for line in file.read_text().splitlines():
                    v = json.loads(line)
                    if valid_receipt(receipts.get(op, {}), op) and v.get("status") == "passed":
                        v["raw_replayed"] = len(replay_coverage(v["measurement"])) == 15
                    rows[op][v["case_id"]] = v
    timing = read(evidence / "timing.json")
    when = dt.datetime.fromisoformat(timing["started_at"]).astimezone(SHANGHAI)
    ts = when.strftime("%Y-%m-%d_%H%M%S")
    idx = baseline_index(baseline_data)
    manifest = load_manifest()
    ops = selection["operators"]
    if len(set(ops)) != len(ops) or (complete and set(ops) != set(rows)):
        raise ValueError("Report operator scope mismatch")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp) / ("logs_results_" + ts)
        folder.mkdir()
        result = {}
        for op in sorted(ops):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", op):
                raise ValueError("Invalid manifest identifier")
            specs = {case.id: descriptor(case) for case in cases(op)}
            expected = set(selection["cases"][op])
            if (
                set(specs) != expected
                or (complete and set(rows[op]) != expected)
                or not set(rows[op]) <= expected
            ):
                raise ValueError(f"{op}: incomplete or unexpected case set")
            receipt = receipts.get(op, {})
            result[op] = op_results(
                folder,
                op,
                manifest[op]["family"],
                specs,
                rows[op],
                receipt,
                idx,
                receipt.get("batch"),
            )

        def counts(kind):
            c = Counter(
                v[kind]["status"].lower().replace("notfound", "not_found") for v in result.values()
            )
            return {k: c[k] for k in STATUSES}

        summary = dict(
            timestamp=when.strftime("%Y-%m-%d %H:%M:%S"),
            total_duration=str(dt.timedelta(seconds=int(timing["elapsed_seconds"]))),
            total_ops=len(ops),
            accuracy_counts=counts("accuracy"),
            performance_counts=counts("performance"),
            env=environment(read(toolchain), selection["hardware"], actual_commit),
            result=result,
            nightly=dict(
                run_id=run_id,
                attempt=attempt,
                commit=actual_commit,
                timezone="Asia/Shanghai",
                complete=complete,
                baseline_release=baseline_data.get("baseline_release"),
                policy="fastest eligible baseline per case; mean of case speedups per dtype; unweighted mean of available dtype means",
            ),
        )
        write(folder / "summary.json", summary)
        tables(folder, summary)
        name = f"TileOPs-Ascend950-{ts}_{actual_commit[:8]}.tar.gz"
        temp = Path(tmp) / name
        with tarfile.open(temp, "w:gz") as tar:
            tar.add(folder, arcname=folder.name)
        temp.replace(dest / name)
    return dest / name


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("evidence", "source", "baseline", "toolchain", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--attempt", required=True)
    args = p.parse_args()
    source = args.source.resolve()
    sys.path[:0] = [
        str(source / "src"),
        str(source),
        str(Path(__file__).resolve().parent / "nightly_support"),
    ]
    # Load the PR matcher from the same checkout as the measured operators. Its
    # module prepends its own helpers; retain the website snapshot validator's path.
    sys.path.append(str(source / "scripts" / "ci"))
    paths = sys.path.copy()
    import pr_performance  # noqa: F401

    sys.path[:] = paths
    print(
        archive_report(
            args.evidence.resolve(),
            source,
            args.baseline,
            args.toolchain,
            args.output,
            args.run_id,
            args.attempt,
        )
    )
