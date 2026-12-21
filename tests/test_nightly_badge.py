import json

import pytest
from nightly_badge import main, update


def row(case, tile, base, library="torch-eager"):
    return dict(op="Op", case=case, library=library, tileops_latency_us=tile, latency_us=base)


def table(run, *rows):
    count = len({(r["op"], r["case"]) for r in rows})
    return dict(
        full_nightly=dict(run_id=str(run), date=f"2026-12-{run:02d}", fresh_cases=count),
        manifest_cases=count,
        rows=rows,
        baseline_release="test",
    )


def test_fastest_comparator_and_each_case_counted_once():
    data = table(
        1,
        row("a", 100, 130),
        row("a", 100, 98, "native"),
        row("b", 100, 99),
        row("c", 100, None, None),
        row("d", None, 50),
    )
    badge, state = update(data, {})
    assert (state["rated"], state["behind"]) == (2, 1)
    assert badge == dict(schemaVersion=1, label="vs best", message="50% ahead", color="yellow")
    with pytest.raises(ValueError, match="Inconsistent"):
        update(table(2, row("a", 10, 15), row("a", 20, 5, "other")), {})


def test_sub_10us_requires_two_distinct_nights(tmp_path):
    path = tmp_path / "table.json"

    def publish(run, base):
        path.write_text(json.dumps(table(run, row("a", 11, base))))
        main(path, tmp_path)
        return json.loads((tmp_path / "nightly-vs-baseline.json").read_text())["message"]

    assert publish(1, 9) == publish(1, 9) == "100% ahead"
    assert publish(2, 9) == publish(2, 9) == "0% ahead"
    assert publish(1, 11) == "0% ahead"
    assert publish(3, 11) == publish(4, 9) == "100% ahead"
    assert update(table(1, row("a", 11, 10)), {})[1]["behind"] == 1


def test_full_rated_night_only_and_floor_percentage():
    data = table(1, *(row(i, 20, 20) for i in range(2000)), row(2000, 20, 19))
    badge, _ = update(data, {})
    assert badge["message"] == "99.9% ahead" and badge["color"] == "green"
    data["full_nightly"]["fresh_cases"] -= 1
    assert update(data, {}) is None
    assert update({}, {}) is None
    assert update(table(2, row("a", None, 20)), {}) is None
