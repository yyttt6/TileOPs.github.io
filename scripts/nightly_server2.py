"""Run frozen main-source operators sequentially, with one guard reservation per operator."""

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ascend950_snapshot import seal
from nightly_snapshot import build_cache, receipt_directory, validate

HERE = Path(__file__).resolve().parent


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temp.replace(path)


def identity(commit):
    files = [
        HERE / "device_batch.py",
        HERE / "nightly_support/session_profile.py",
        HERE / "precompile.py",
        HERE / "nightly_device.py",
        HERE / "measured_correctness.py",
        HERE / "golden_cache.py",
        HERE / "reference_cache_compat.py",
        HERE / "golden_cache_policy.json",
        *sorted((HERE / "nightly_support").rglob("*.py")),
    ]
    return dict(
        commit=commit,
        measurement_files={
            str(f.relative_to(HERE)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files
        },
        toolchain=hashlib.sha256(
            Path("/opt/tileops-ci/server2-20261030/config/toolchain-v1.lock.json").read_bytes()
        ).hexdigest(),
    )


def select_operators(selection, requested):
    stale = selection.get("unmapped_registrations", [])
    if stale:
        raise ValueError(f"Ascend registrations absent from the current manifest: {stale}")
    ops = selection["operators"] if requested == "all" else requested.split(",")
    missing = sorted(set(ops) - set(selection["operators"]))
    if missing:
        raise ValueError(f"Requested operators have no discovered Ascend implementation: {missing}")
    if not ops or len(ops) != len(set(ops)):
        raise ValueError("Operator selection must be nonempty and contain no duplicates")
    return ops


def fd_visibility_failure(code, guard):
    """Only a completed workload with a pure transient visibility gap can retry."""
    failure = guard.get("failure_snapshot", {})
    sample = failure.get("sample", {})
    if not (
        code == guard.get("exit_code") == 78
        and guard.get("phase") == "finished"
        and guard.get("visibility_lost") is True
        and guard.get("conflict_detected") is False
        and guard.get("performance_valid") is False
        and guard.get("workload_completed") is True
        and guard.get("workload_exit_code") == 0
        and failure.get("kind") == "device_visibility_lost"
    ):
        return False
    errors = sample.get("proc_fd_errors", [])
    proc_fd_gap = (
        sample.get("health") == {"rc": 0, "value": 0}
        and sample.get("pid_query_rc") == 0
        and sample.get("errors") == []
        and bool(errors)
        and all(e.get("errno") in (1, 13) for e in errors)
        and {e.get("pid") for e in errors} == set(sample.get("unreadable_proc_pids", []))
    )
    probe_error = sample.get("probe_error")
    probe_timeout_gap = (
        sample.get("state") == "unknown"
        and isinstance(probe_error, dict)
        and probe_error.get("type") == "TimeoutExpired"
        and not sample.get("errors")
        and sample.get("health") is None
        and sample.get("pid_query_rc") is None
        and not sample.get("external_pids")
        and not sample.get("external_fd_pids")
    )
    return proc_fd_gap or probe_timeout_gap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--operators", default="all")
    p.add_argument("--resume", type=Path)
    p.add_argument("--previous-snapshot", type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    a = p.parse_args()
    a.source = a.source.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    assert os.environ["GITHUB_REPOSITORY"] == "yyttt6/TileOPs.github.io"
    assert os.environ["GITHUB_REF"] == "refs/heads/main"
    commit = subprocess.check_output(
        ["git", "-C", str(a.source), "rev-parse", "HEAD"], text=True
    ).strip()
    assert not subprocess.check_output(
        ["git", "-C", str(a.source), "status", "--porcelain"], text=True
    ).strip()
    from device_batch import groups
    from device_batch import run as run_batch

    groups([], a.batch_size)
    current_identity = dict(
        identity(commit),
        batch_size=a.batch_size,
        timer=os.environ.get("ASCEND950_TIMER_MODE", "auto"),
    )
    write(out / "identity.json", current_identity)
    prior = {}
    if a.resume:
        a.resume = a.resume.resolve()
        assert json.loads((a.resume / "identity.json").read_text()) == current_identity, (
            "Checkpoint environment mismatch"
        )
        prior = json.loads((a.resume / "receipts.json").read_text())
    start = time.monotonic()
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    timings = []

    def run(op, target, attempt=0):
        command = [
            "npu-guard",
            "run",
            "--owner",
            f"nightly/{os.environ['GITHUB_RUN_ID']}/{op}/{attempt}",
            "--wait",
            "14400",  # Keep the FIFO ticket while a preceding 4h reservation completes.
            "--timeout",
            "14400",
            "--receipt",
            str(out / f"{op}-attempt{attempt}.guard.json"),
            "--",
            sys.executable,
            str(HERE / "nightly_device.py"),
            "--source",
            str(a.source),
            "--output",
            str(target),
            "--op",
            op,
            "--verify-measured-output",
        ]
        t = time.monotonic()
        with (out / f"{op}-attempt{attempt}.log").open("x") as log:
            r = subprocess.run(command, cwd=a.source, stdout=log, stderr=subprocess.STDOUT)
        timings.append(
            dict(
                op=op,
                attempt=attempt,
                guard_exit_code=r.returncode,
                elapsed_seconds=time.monotonic() - t,
            )
        )
        write(
            out / "timing.json",
            dict(started_at=started, elapsed_seconds=time.monotonic() - start, stages=timings),
        )
        return r.returncode

    listing = out / "__list__-attempt0.json"
    code = run("__list__", listing)
    listing_guard = out / "__list__-attempt0.guard.json"
    if (
        code
        and listing_guard.is_file()
        and fd_visibility_failure(code, json.loads(listing_guard.read_bytes()))
    ):
        listing = out / "__list__-attempt1.json"
        code = run("__list__", listing, attempt=1)
    assert code == 0, f"Nightly registration failed (guard {code})"
    listing.replace(out / "selection.json")
    selection = json.loads((out / "selection.json").read_text())
    ops = select_operators(selection, a.operators)
    write(out / "plan.json", dict(commit=commit, operators=ops, started_at=started))
    sys.path.insert(0, str(HERE / "nightly_support"))

    receipts = {}
    measured = []
    failures = []
    frozen_sources = None
    live = {}
    batch_number = 0

    def measure_batch(names, label, *, retry=False):
        outputs = {name: out / (f"{name}-retry1" if retry else name) for name in names}
        owner = f"nightly/{os.environ['GITHUB_RUN_ID']}/{label}"
        report = run_batch(
            a.source,
            [dict(op=name, output=str(path)) for name, path in outputs.items()],
            out,
            label,
            owner,
            timer=current_identity["timer"],
        )
        timings.append(
            dict(
                batch=names,
                label=label,
                guard_exit_code=report["code"],
                elapsed_seconds=report["seconds"],
            )
        )
        write(
            out / "timing.json",
            dict(started_at=started, elapsed_seconds=time.monotonic() - start, stages=timings),
        )
        records = {v["op"]: v for v in report["worker"].get("records", [])}
        for name, target in outputs.items():
            if name not in records and report["code"] == 0:
                continue  # The worker stopped early; untouched operators start in a fresh process.
            result = (
                json.loads((target / "result.json").read_bytes())
                if (target / "result.json").is_file()
                else {}
            )
            hardware = (
                json.loads((target / "hardware.json").read_bytes())
                if (target / "hardware.json").is_file()
                else {}
            )
            attempts = list(live[name]["attempts"]) if retry else []
            attempt = len(attempts)
            attempts.append(
                dict(
                    attempt=attempt,
                    directory=target.name,
                    batch=label,
                    guard_exit_code=report["code"],
                    guard_receipt=report["guard_receipt"],
                    guard_sha256=report["guard_sha256"],
                )
            )
            receipt = dict(
                guard_exit_code=report["code"],
                result=result,
                hardware=hardware,
                measurement_run_id=os.environ["GITHUB_RUN_ID"],
                batch=label,
                guard_metadata=report["guard"],
                guard_receipt=report["guard_receipt"],
                guard_sha256=report["guard_sha256"],
                attempts=attempts,
                selected_attempt=attempt,
            )
            live[name] = receipts[name] = receipt
        write(out / "receipts.json", receipts)

    for op_index, op in enumerate(ops):
        saved = prior.get(op, {})
        if saved.get("guard_exit_code") == 0 and saved.get("result", {}).get("status") == "passed":
            assert saved["hardware"] == selection["hardware"], "Checkpoint hardware mismatch"
            assert not saved["result"]["failed"] and not saved["result"]["source_changed"]
            origin = receipt_directory(a.resume, op, saved)
            target = out / op
            shutil.copytree(origin, target)
            code, result = 0, saved["result"]
            receipts[op] = dict(
                saved,
                resumed_from=str(a.resume),
                attempts=[dict(attempt=0, directory=op)],
                selected_attempt=0,
            )
            print("RESUME", op, "CPU replay of retained raw profiles", flush=True)
        else:
            if op not in live:
                available = [
                    name
                    for name in ops[op_index:]
                    if name not in live
                    and not (
                        prior.get(name, {}).get("guard_exit_code") == 0
                        and prior.get(name, {}).get("result", {}).get("status") == "passed"
                    )
                ]
                batch = groups(available, a.batch_size)[0]
                label = f"batch-{batch_number:04d}"
                batch_number += 1
                # Isolate operators previously invalidated by an observation gap on explicit resume.
                if fd_visibility_failure(
                    saved.get("guard_exit_code"), saved.get("guard_metadata", {})
                ):
                    batch = [op]
                else:
                    for index, name in enumerate(batch[1:], 1):
                        prev = prior.get(name, {})
                        if fd_visibility_failure(
                            prev.get("guard_exit_code"), prev.get("guard_metadata", {})
                        ):
                            batch = batch[:index]
                            break
                measure_batch(batch, label)
            receipt = live[op]
            result = receipt["result"]
            if (
                result.get("status") == "passed"
                and result.get("failed") == 0
                and result.get("source_changed") is False
                and fd_visibility_failure(receipt["guard_exit_code"], receipt["guard_metadata"])
            ):
                # Never accept the invalid samples. Rerun this operator once, under a new guard.
                measure_batch([op], f"{receipt['batch']}-retry-{op}", retry=True)
                receipt = live[op]
            target = receipt_directory(out, op, receipt)
            code, result = receipt["guard_exit_code"], receipt["result"]
            receipts[op] = receipt

        if code or result.get("status") != "passed":
            failures.append(op)
        else:
            sources = json.loads((target / "sources.json").read_text())
            if frozen_sources is None:
                frozen_sources = sources
            assert sources == frozen_sources
            case_rows = [
                json.loads(line) for line in (target / "results.jsonl").read_text().splitlines()
            ]
            assert {r["case_id"] for r in case_rows} == set(selection["cases"][op])
            assert len(case_rows) == len(selection["cases"][op])
            for line in (target / "results.jsonl").read_text().splitlines():
                row = json.loads(line)
                from complete_profile import replay_coverage

                assert result.get("selection_scope", "all-cases") == "all-cases"
                coverage = replay_coverage(row["measurement"])
                row["raw_replayed"] = True
                row["measurement"] = {
                    k: v
                    for k, v in row["measurement"].items()
                    if k
                    not in (
                        "profile_coverage_adapter",
                        "profile_coverage_evidence",
                        "retained_profiles",
                    )
                }
                row["coverage"] = [
                    {"complete_sha256": c["complete_sha256"], "result": c["result"]}
                    for c in coverage
                ]
                row["workload"] = dict(
                    op=op,
                    case_id=row["case_id"],
                    family=row["family"],
                    params=row["params"],
                    tensors={
                        k: v
                        for k, v in row["params"].items()
                        if isinstance(v, list) and len(v) == 2 and isinstance(v[0], list)
                    },
                )
                measured.append(row)
        write(out / "receipts.json", receipts)
        print(op, result.get("passed"), result.get("failed"), "guard", code, flush=True)
    assert not failures, f"Failed operators; no publication: {failures}"
    snapshot = out / "snapshot"
    snapshot.mkdir()
    base = json.loads((HERE.parent / "data/baseline-cache/snapshot.json").read_text())
    inherited = None
    if a.previous_snapshot and (a.previous_snapshot / "meta.json").exists():
        from ascend950_snapshot import validate as validate_prior
        from baseline_release import merge_latest_release

        inherited, _ = validate_prior(a.previous_snapshot)
        previous = json.loads((a.previous_snapshot / "baseline-cache.json").read_text())
        release = json.loads((HERE.parent / "data/baseline-cache/latest-release.json").read_text())
        base = merge_latest_release(previous, base, release)
    # Bind unpaired workloads to their family from the frozen source manifest.
    for row in measured:
        row["workload"]["family"] = row["family"]
    date = datetime.datetime.now(datetime.timezone.utc).isoformat()
    meta = dict(
        schema_version=2,
        publisher="server2-physical32",
        publisher_repository="https://github.com/yyttt6/TileOPs.github.io",
        status="passed",
        measurement_protocol="ascend950-adaptive-ffts-v4",
        commit=commit,
        date=date,
        operators=ops,
        case_ids={op: selection["cases"][op] for op in ops},
        fresh_cases=len(measured),
        run_id=os.environ["GITHUB_RUN_ID"],
        run_attempt=os.environ["GITHUB_RUN_ATTEMPT"],
        elapsed_seconds=time.monotonic() - start,
        source_branch="ascend950-v0.1.0",
        contract_identity_version="ascend-public-212-v5",
        selection_scope=a.operators,
        registered_operators=len(selection["operators"]),
        inherited_snapshot=None
        if inherited is None
        else {k: inherited[k] for k in ("run_id", "commit", "date", "fresh_cases")},
    )
    for name, value in [
        ("meta", meta),
        ("sources", frozen_sources),
        ("measurements", measured),
        ("receipts", receipts),
        ("baseline-before", base),
        (
            "baseline-cache",
            build_cache(
                base,
                measured,
                commit,
                date,
                use_v010_aliases=True,
                fresh_protocol=meta["measurement_protocol"],
            ),
        ),
    ]:
        write(snapshot / f"{name}.json", value)
    seal(snapshot)
    validate(snapshot)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
