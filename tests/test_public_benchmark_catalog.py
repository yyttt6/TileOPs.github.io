import hashlib
import json
from pathlib import Path

import pytest
from baseline_contracts import comparison_identity
from benchmark_catalog import public_rows


def contract(op, case, params):
    return hashlib.sha256(comparison_identity(op, case, params)[2].encode()).hexdigest()


def row(op, case, params, provider, measurement):
    return dict(
        op=op,
        case=case,
        library=provider,
        measurement_id=measurement,
        workload={"params": params, "family": "old"},
    )


def test_only_current_contracts_are_listed_and_exact_provider_row_wins():
    current = "GELUAndMulFwdOp"
    case = "llama-8b-prefill-tanh-float16"
    old = "GeluTanhAndMulFwdOp"
    old_case = "llama-8b-ffn-prefill-float16"
    params = {"input": [[1, 4], "float16"], "approximate": "tanh"}
    catalog = {
        "operators": {
            current: {"family": "elementwise", "cases": {case: contract(current, case, params)}},
            "GQADenseBwdOp": {
                "family": "attention",
                "cases": {"missing": contract("GQADenseBwdOp", "missing", {})},
            },
        }
    }
    exact = row(current, case, params, "torch-eager", "current")
    legacy = row(old, old_case, {"x": params["input"]}, "torch-eager", "older")
    alternative = dict(legacy, library="other", measurement_id="alternate")
    removed = row("GQABwdOp", "missing", {}, "torch-eager", "obsolete")
    changed = row(current, case, dict(params, input=[[2, 4], "float16"]), "bad", "shape")
    for rows in ([legacy, exact], [exact, legacy]):
        result = public_rows(catalog, [*rows, alternative, removed, changed])
        assert {(r["op"], r["case"], r.get("measurement_id")) for r in result} == {
            (current, case, "current"),
            (current, case, "alternate"),
            ("GQADenseBwdOp", "missing", None),
        }
        assert (
            next(r for r in result if r["library"] == "other")["workload"]["family"]
            == "elementwise"
        )
        assert next(r for r in result if r["op"] == "GQADenseBwdOp")["tileops_latency_us"] is None
        assert legacy["op"] == old and alternative["workload"]["family"] == "old"
    with pytest.raises(ValueError, match="Ambiguous"):
        public_rows(catalog, [exact, dict(exact, measurement_id="conflict")])


def test_published_inventory_and_release_have_the_same_complete_workload_coverage():
    data = Path(__file__).parents[1] / "data"
    cat = json.loads((data / "benchmark-catalog.json").read_text())
    inventory = cat["operators"]
    snapshot = json.loads((data / "baseline-cache/snapshot.json").read_text())
    rows = public_rows(cat, snapshot["rows"])
    assert {r["op"] for r in rows} == set(inventory)
    assert {(r["op"], r["case"]) for r in rows if r["library"]} == {
        (op, case) for op, entry in inventory.items() for case in entry["cases"]
    }
    assert (
        len(inventory) == 212
        and cat["upstream_revision"] == "2aa61fbff7bb7bcc778c8554d720543df293ab66"
    )
    assert {"ClampFwdOp", "LerpFwdOp", "MaskedFillFwdOp"} <= inventory.keys()
    assert (
        not {
            "MHCPreFwdOp",
            "MHCPostFwdOp",
            "RoPENeoxPositionIdsFwdOp",
            "ClampScalarFwdOp",
            "ClampTensorFwdOp",
            "LerpScalarFwdOp",
            "LerpTensorFwdOp",
            "MaskedFillScalarFwdOp",
            "MaskedFillTensorFwdOp",
        }
        & inventory.keys()
    )
    assert "GQABwdOp" not in inventory and len(inventory["GQADenseBwdOp"]["cases"]) == 16


def test_api_family_pages_cover_the_catalog_once():
    import re
    from collections import Counter

    repo = Path(__file__).parents[1]
    catalog = json.loads((repo / "data/benchmark-catalog.json").read_text())["operators"]
    families = []
    for page in (repo / "docs/api").glob("*.md"):
        body = page.read_text()
        assert "::: tileops.ops." not in body
        families.extend(re.findall(r"<!-- public-operators: (\w+) -->", body))
    assert Counter(families) == {family: 1 for family in {op["family"] for op in catalog.values()}}


def test_tile_only_alias_supplies_timing_without_a_second_alternative():
    params = {"input": [[1, 8], "float16"]}
    catalog = {
        "operators": {
            "ReLUFwdOp": {
                "family": "elementwise",
                "cases": {"case": contract("ReLUFwdOp", "case", params)},
            }
        }
    }
    measured = dict(row("ReLUFwdOp", "case", params, None, None), tileops_latency_us=10)
    base = dict(row("ReluFwdOp", "case", params, "torch-eager", "id"), latency_us=15)
    visible = public_rows(catalog, [measured, base])
    assert len(visible) == 1 and visible[0]["ratio"] == 1.5
    assert base.get("tileops_latency_us") is None
