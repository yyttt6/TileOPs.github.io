from datetime import datetime, timedelta, timezone

from dispatch_nightly import dispatch_payload, eligible
from nightly_device import weekly_work
from weekly_results import op_results, read, summarize


def test_weekly_only_on_thursday_night_shanghai():
    start = datetime(2026, 12, 1, 18, tzinfo=timezone.utc)
    for offset in range(14):
        now = start + timedelta(days=offset)
        assert eligible(now)
        expected = {"ref": "main"}
        if offset in (2, 9):
            expected["inputs"] = {"weekly_report": "true"}
        assert dispatch_payload(now) == expected


def test_dtype_means_have_equal_weight_and_missing_pairs_are_counted():
    def row(ms, speedup):
        return {
            "latency": ms,
            "latency_base": ms * speedup if speedup else None,
            "speedup": speedup,
        }

    groups = {"float16": [row(1, 2), row(2, 4), row(5, None)], "bfloat16": [row(1, 1)]}
    data, avg = summarize(groups)
    assert avg == 2
    assert data["fp16"]["shape_count"] == 3
    assert data["fp16"]["paired_shape_count"] == 2
    assert data["fp16"]["speedup"] == 3


def test_missing_measurement_and_invalid_guard_do_not_get_ratios(tmp_path):
    cases = {c: ("float16", {}, [], {}) for c in ("completed", "missing")}
    measured = {
        "completed": dict(
            op="Example",
            params={},
            status="passed",
            correctness={"checked_outputs": 1, "total_outputs": 1},
            input_preserved=True,
            raw_replayed=True,
            measurement={"latency_ms": 1.0},
        )
    }
    summary = op_results(
        tmp_path,
        "Example",
        "test",
        cases,
        measured,
        {"result": {"source_changed": False}},
        {},
        None,
    )
    assert summary["performance"]["perf_avg"] is None
    assert summary["accuracy"]["passed"] == 1
    assert summary["performance"]["status"] == "Error"
    details = read(tmp_path / "Example" / "performance_result.json")["Example"]["details"][0][
        "result"
    ]
    assert all(x["latency"] is None and x["speedup"] is None for x in details)


def test_work_counts_use_bound_op():
    class Op:
        def eval_roofline(self):
            return 32000, 1600

    assert weekly_work(Op()) == {"flops": 32000, "bytes": 1600}
    assert weekly_work(object())["flops"] is None


def test_no_tensor_input_uses_the_declared_output_dtype():
    from types import SimpleNamespace

    from weekly_results import descriptor

    signature = SimpleNamespace(inputs=[], outputs=["output"], params=["out_dtype"])
    call = SimpleNamespace(signature=signature, tensors={"output": ([32, 16], "bfloat16")})
    dtype, inputs, _, _ = descriptor(SimpleNamespace(_call=call, params={"out_dtype": "bfloat16"}))
    assert dtype == "bfloat16" and inputs == {}


def test_call_time_scalar_value_survives_in_weekly_descriptor():
    from types import SimpleNamespace

    from weekly_results import descriptor

    call = SimpleNamespace(
        signature=SimpleNamespace(inputs=["input", "weight"], outputs=["output"], params=[]),
        tensors={"input": ([2, 3], "float16")},
        scalars={"weight": 0.0},
    )
    dtype, inputs, shapes, _ = descriptor(SimpleNamespace(_call=call, params={"weight": 0.0}))
    assert dtype == "float16" and inputs["weight"] == 0.0 and shapes == [[2, 3], 0.0]
