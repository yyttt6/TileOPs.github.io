"""Release safety: scope isolation, honest API attribution and contract versions."""
import hashlib
import json
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def snapshot():
    return json.loads((Path(__file__).parents[1] / "data/baseline-cache/snapshot.json").read_text())


def test_over3_exact_release_scope_and_unchanged_measurements(snapshot):
    assert len(snapshot["rows"]) == 8893
    # The separate 100-case release is appended by compose_baselines; 12 defective
    # MoEPermuteAlignFwdOp torch-eager rows (PadV3-only) were retired from original.
    original = snapshot["rows"][:7723]
    extra = snapshot["rows"][7723:7823]
    new_ids = {r["measurement_id"] for r in extra}
    assert len(new_ids) == len(extra) == 100
    assert new_ids.isdisjoint(r["measurement_id"] for r in original)
    assert len({r["op"] for r in extra}) == 12
    assert all(r["samples"] == 15 and r["library"] == "torch-eager" for r in extra)
    changed = [row for row in original if row.get("baseline_evidence", {}).get("campaign") == "over3-refresh-20261116"]
    assert len(changed) == 2118
    unchanged = [row for row in original if row not in changed]
    assert len(unchanged) == 5605
    assert hashlib.sha256(json.dumps(unchanged, sort_keys=True).encode()).hexdigest() == "3780906be973258c98c82ad662dded54bb8a83fb3c59c5bbd73017b679947612"
    assert all(row["samples"] == 15 for row in changed)


def test_cross_library_reuse_is_labelled_and_retired_native_ids_are_not_current(snapshot):
    alternative = [row for row in snapshot["rows"] if row.get("requested_library")]
    assert len(alternative) == 34
    assert all(row["library"] == f"{row['requested_library']} (via {row['actual_library']})" for row in alternative)
    assert all(row["baseline_evidence"]["alternative_api_not_target_native"] for row in alternative)
    retired = set(snapshot["retired_measurement_ids"])
    assert len(retired) == 46
    assert not retired.intersection(row["measurement_id"] for row in snapshot["rows"])
    assert retired.issubset(row["measurement_id"] for row in snapshot["historical_rows"])
    moe_rows = [row for row in snapshot["rows"] if row["op"] == "MoEPermuteAlignFwdOp"]
    assert len(moe_rows) == 12
    assert {row["library"] for row in moe_rows} == {"torch.compile"}


def test_changed_causal_state_contract_does_not_borrow_old_tileops_output(snapshot):
    incoming = [row for row in snapshot["historical_rows"] if row.get("baseline_evidence", {}).get("ordinal") == 1296]
    assert len(incoming) == 1
    row = incoming[0]
    assert row["workload"]["params"]["conv_state"][0][-1] == 4
    assert "bias" not in row["workload"]["params"]
    assert row["tileops_latency_us"] is None and row["ratio"] is None
    previous = next(x for x in snapshot["rows"] if x["library"] == "torch-eager" and x["op"] == row["op"] and x["case"] == row["case"])
    assert previous["workload"]["params"]["conv_state"][0][-1] == 3
    assert "bias" in previous["workload"]["params"]


def test_real_measurement_protocols_and_input_identity_are_retained(snapshot):
    rows = snapshot["rows"] + snapshot["historical_rows"]
    incoming = [x for x in rows if x.get("baseline_evidence", {}).get("campaign") == "over3-refresh-20261116"]
    assert len(incoming) == 2119
    assert sum(x["protocol"] == "experimental-baseline-full32-marker-session-v1" for x in incoming) == 921
    assert sum(x["protocol"] == "ascend950-isolated-ffts-v3" for x in incoming) == 1198
    assert all(len(x["baseline_evidence"]["input_payload_sha256"]) == 64 for x in incoming)
    assert all(x["baseline_evidence"]["qualified_coverage_not_final_ratio"] for x in incoming)


def test_renderer_normalizes_parameter_infinity_but_rejects_bad_latency(tmp_path, monkeypatch):
    import render_baseline_cache as renderer

    monkeypatch.setattr(renderer, "ROOT", tmp_path)
    monkeypatch.delenv("ASCEND950_OFFICIAL_SNAPSHOT", raising=False)
    folder = tmp_path / "data/baseline-cache"
    folder.mkdir(parents=True)
    row = dict(library="provider", op="ExampleOp", case="case", latency_us=10,
               samples=15, ratio=None, tileops_latency_us=None,
               workload=dict(family="mamba", params={"dt_max": float("inf")}))
    saved = dict(frozen_at="2026-11-16", manifest_cases=1, rows=[row])
    source = folder / "snapshot.json"
    source.write_text(json.dumps(saved))
    renderer.render()
    output = tmp_path / "docs/benchmarks/baseline-cache.json"
    text = output.read_text()
    assert "Infinity" in text
    assert json.loads(text, parse_constant=lambda value: pytest.fail(value))["rows"][0]["workload"]["params"]["dt_max"] == "Infinity"
    saved["rows"][0]["latency_us"] = float("inf")
    source.write_text(json.dumps(saved))
    with pytest.raises(AssertionError):
        renderer.render()


def test_published_download_is_strict_json():
    path = Path(__file__).parents[1] / "data/baseline-cache/snapshot.json"

    def reject_non_json_constant(value):
        raise ValueError(f"Non-JSON constant: {value}")

    data = json.loads(path.read_text(), parse_constant=reject_non_json_constant)
    assert data["baseline_release"] == "over3-refresh-20261116+upstream12-20261125+torch-compile-20261204+public-overloads-20261207+retire-moe-permute-align-eager-20261215"

def test_compile_release_has_unique_contracts_receipts_and_windows(snapshot):
    rows = snapshot["rows"][7823:8875]
    assert len(rows) == len({row["measurement_id"] for row in rows}) == 1052
    assert all(row["library"] == "torch.compile" and row["samples"] == 15 for row in rows)
    evidence = [row["baseline_evidence"] for row in rows]
    assert len({e["contract_sha256"] for e in evidence}) == 1052
    assert all(len(e["window_sha256"]) == 15 for e in evidence)
    assert len({w for e in evidence for w in e["window_sha256"]}) == 15780

def test_public_overload_rows_have_distinct_guarded_windows(snapshot):
    rows = snapshot["rows"][8875:]
    assert len(rows) == len({r["measurement_id"] for r in rows}) == 18
    assert {r["op"] for r in rows} == {"ClampFwdOp", "LerpFwdOp", "MaskedFillFwdOp"}
    assert all(r["samples"] == 15 and len(r["profile_sha256"]) == 15 and len(r["guard_sha256"]) == 64 for r in rows)
    assert len({w for r in rows for w in r["profile_sha256"]}) == 270
