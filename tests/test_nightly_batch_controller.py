"""Checkpoint reuse is gated by completed reservations, not by kernel result files alone."""

import json
import sys
from types import SimpleNamespace

import device_batch
import nightly_server2 as controller
import pytest


def fd_gap():
    return dict(
        phase="finished",
        exit_code=78,
        performance_valid=False,
        visibility_lost=True,
        conflict_detected=False,
        workload_completed=True,
        workload_exit_code=0,
        failure_snapshot=dict(
            kind="device_visibility_lost",
            sample=dict(
                health={"rc": 0, "value": 0},
                pid_query_rc=0,
                errors=[],
                unreadable_proc_pids=[42],
                proc_fd_errors=[{"pid": 42, "errno": 13}],
            ),
        ),
    )


def probe_timeout_gap():
    return dict(
        phase="finished",
        exit_code=78,
        performance_valid=False,
        visibility_lost=True,
        conflict_detected=False,
        workload_completed=True,
        workload_exit_code=0,
        failure_snapshot=dict(
            kind="device_visibility_lost",
            sample=dict(
                time="2026-12-15T22:05:39.750538+00:00",
                state="unknown",
                reasons=[
                    "probe failed: Command '['/usr/bin/python3', '-I', '-S', '-B', "
                    "'/usr/local/libexec/ascend-npu/npu_guard.py', '_probe']' "
                    "timed out after 10 seconds"
                ],
                probe_error=dict(
                    type="TimeoutExpired",
                    message=(
                        "Command '['/usr/bin/python3', '-I', '-S', '-B', "
                        "'/usr/local/libexec/ascend-npu/npu_guard.py', '_probe']' "
                        "timed out after 10 seconds"
                    ),
                ),
            ),
        ),
    )


def test_probe_timeout_visibility_gap_is_retryable():
    guard = probe_timeout_gap()
    assert controller.fd_visibility_failure(guard["exit_code"], guard)


@pytest.mark.parametrize(
    "changes",
    [
        {"exit_code": 76},
        {"conflict_detected": True},
        {"workload_completed": False},
        {"workload_exit_code": 1},
        {"failure_snapshot": {"kind": "device_unhealthy"}},
        {
            "failure_snapshot": {
                "kind": "device_visibility_lost",
                "sample": {
                    "state": "unknown",
                    "probe_error": {"type": "CalledProcessError", "message": "rc=1"},
                },
            }
        },
        {
            "failure_snapshot": {
                "kind": "device_visibility_lost",
                "sample": {
                    "state": "unknown",
                    "probe_error": {"type": "TimeoutExpired", "message": "timeout"},
                    "external_pids": [1234],
                },
            }
        },
    ],
)
def test_other_guard_failures_stay_invalid(changes):
    guard = {**fd_gap(), **changes}
    assert not controller.fd_visibility_failure(guard["exit_code"], guard)


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "guard",
        "numeric",
        "transient",
        "transient-timeout",
        "persistent",
        "segment",
        "list-gap",
        "list-timeout",
        "list-persistent",
    ],
)
def test_batches_checkpoint_complete_guards_and_restart_untouched_work(
    monkeypatch, tmp_path, fault
):
    here = tmp_path / "site/scripts"
    here.mkdir(parents=True)
    (here.parent / "data/baseline-cache").mkdir(parents=True)
    (here.parent / "data/baseline-cache/snapshot.json").write_text('{"rows": []}')
    source = tmp_path / "source"
    source.mkdir()
    out = tmp_path / "out"
    ops = [f"Test{i}Op" for i in range(9)]
    hardware = dict(cube=32, vector=64, clock_policy="platform-default")
    selection = dict(
        operators=ops, unmapped_registrations=[], hardware=hardware, cases={op: ["x"] for op in ops}
    )
    monkeypatch.setattr(controller, "HERE", here)
    monkeypatch.setattr(controller, "identity", lambda _: dict(commit="a" * 40))
    monkeypatch.setattr(
        controller.subprocess,
        "check_output",
        lambda cmd, **kw: "a" * 40 if "rev-parse" in cmd else "",
    )

    list_calls = []

    def listing(cmd, **kw):
        assert cmd[cmd.index("--op") + 1] == "__list__"
        from pathlib import Path

        list_calls.append(cmd)
        Path(cmd[cmd.index("--output") + 1]).write_text(json.dumps(selection))
        if fault == "list-persistent" or (
            fault in {"list-gap", "list-timeout"} and len(list_calls) == 1
        ):
            receipt = probe_timeout_gap() if fault == "list-timeout" else fd_gap()
            Path(cmd[cmd.index("--receipt") + 1]).write_text(json.dumps(receipt))
            return SimpleNamespace(returncode=78)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(controller, "guarded", listing)
    monkeypatch.setattr(controller, "verify_environment", lambda: None)
    calls = []

    def batch(src, jobs, root, label, owner, **kwargs):
        calls.append([j["op"] for j in jobs])
        records = []
        for job in jobs:
            from pathlib import Path

            p = Path(job["output"])
            p.mkdir()
            failed = fault == "numeric" and job["op"] == ops[0]
            result = dict(
                status="failed" if failed else "passed",
                passed=0 if failed else 1,
                failed=int(failed),
                source_changed=False,
                selection_scope="all-cases",
            )
            row = dict(
                op=job["op"],
                case_id="x",
                family="elementwise",
                params={},
                measurement={"attempt": label},
                status="passed",
            )
            for name, value in [("result", result), ("sources", {}), ("hardware", hardware)]:
                (p / f"{name}.json").write_text(json.dumps(value))
            (p / "results.jsonl").write_text(json.dumps(row) + "\n")
            records.append(dict(op=job["op"]))
            if failed:
                break
        code = 78 if fault == "guard" else 0
        guard = dict(
            owner=owner, exit_code=code, performance_valid=not code, workload_completed=True
        )
        if fault == "persistent" or (
            fault in {"transient", "transient-timeout"} and len(calls) == 1
        ):
            code = 78
            gap = probe_timeout_gap() if fault == "transient-timeout" else fd_gap()
            guard = dict(gap, owner=owner)
        guard.update(
            observation_schema=2,
            reserved_logical_devices=[5],
            observed_workload_cards=[5],
            visible_logical_devices=[5],
        )
        if code == 0:
            guard.update(
                phase="finished",
                workload_exit_code=0,
                visibility_lost=False,
                conflict_detected=False,
            )
        if fault == "segment" and len(calls) == 1:
            import hashlib

            code = 78
            summary = root / f"{label}.summary.json"
            summary.write_bytes(b"{}")
            guard.update(fd_gap())
            guard.update(
                segments={
                    o: dict(begin_ns=i * 10 + 2, end_ns=i * 10 + 8, valid=i != 3)
                    for i, o in enumerate(ops[:8])
                },
                observation_gaps_ns=[[31, 39]],
                summary_sha256=hashlib.sha256(b"{}").hexdigest(),
            )
        return dict(
            code=code,
            seconds=1,
            worker=dict(records=records),
            guard_receipt="guard.json",
            guard_sha256="a" * 64,
            guard=guard,
        )

    monkeypatch.setattr(device_batch, "run", batch)
    monkeypatch.setitem(
        sys.modules, "complete_profile", SimpleNamespace(replay_coverage=lambda _: [])
    )
    monkeypatch.setattr(controller, "build_cache", lambda *a, **kw: {})
    monkeypatch.setattr(controller, "seal", lambda _: None)
    monkeypatch.setattr(controller, "validate", lambda _: None)
    for name, value in [
        ("GITHUB_REPOSITORY", "yyttt6/TileOPs.github.io"),
        ("GITHUB_REF", "refs/heads/main"),
        ("GITHUB_RUN_ID", "1"),
        ("GITHUB_RUN_ATTEMPT", "1"),
    ]:
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", ["nightly", "--source", str(source), "--output", str(out)])
    success = fault in {
        "segment",
        "none",
        "transient",
        "transient-timeout",
        "list-gap",
        "list-timeout",
    }
    if success:
        controller.main()
    else:
        with pytest.raises((AssertionError, ValueError)):
            controller.main()
    assert len(list_calls) == (2 if fault.startswith("list-") else 1)
    if fault == "list-persistent":
        assert not calls and not (out / "snapshot").exists()
        return
    receipts = json.loads((out / "receipts.json").read_text())
    if not success:
        assert not (out / "snapshot").exists()
        assert not any(ops[8] in batch_ops for batch_ops in calls)
        assert len(calls) == (2 if fault == "persistent" else 1)
        assert "failed" in (out / "guard-events.jsonl").read_text()
        if fault == "persistent":
            assert len(receipts[ops[0]]["attempts"]) == 2
        if fault == "guard":
            assert all(v["guard_exit_code"] == 78 for v in receipts.values())
        if fault == "numeric":
            assert receipts[ops[0]]["result"]["failed"] == 1
        return
    assert set(receipts) == set(ops)
    if fault == "segment":
        assert calls == [ops[:8], [ops[3]], ops[8:]]
        assert receipts[ops[3]]["selected_attempt"] == 1
        assert receipts[ops[2]]["guard_exit_code"] == 78
        assert (out / "snapshot").exists()
        return
    assert (out / "snapshot").exists() == success
    if fault in {"transient", "transient-timeout", "persistent"}:
        retried = ops[:8] if fault in {"transient", "transient-timeout"} else ops
        assert len(calls) == 2 + len(retried)
        for name in retried:
            receipt = receipts[name]
            assert receipt["selected_attempt"] == 1
            first, second = receipt["attempts"]
            assert first["guard_exit_code"] == 78 and first["directory"] == name
            assert second["guard_exit_code"] == (0 if success else 78)
            assert controller.receipt_directory(out, name, receipt) == out / second["directory"]
            assert (out / name / "results.jsonl").is_file()
        if success:
            rows = json.loads((out / "snapshot/measurements.json").read_text())
            assert all(
                "retry-" in row["measurement"]["attempt"] for row in rows if row["op"] in retried
            )
    else:
        assert len(calls) == 2


def test_mixed_fd_gap():
    g = fd_gap()
    sample = g["failure_snapshot"]["sample"]
    sample["proc_fd_errors"] += [
        dict(pid=p, errno=13, decision="ssh_transport_verified_by_lineage_and_dsmi")
        for p in (11, 12, 13, 14)
    ]
    assert controller.fd_visibility_failure(78, g)
    sample["proc_fd_errors"].append(dict(pid=71, errno=13))
    assert not controller.fd_visibility_failure(78, g)
