"""Build the Ascend README badge from the deployed public benchmark table."""

import json
import math
import sys
from pathlib import Path

# Match TileOPs' scripts/nightly/badge.py. Times in current-results.json are in µs.
LEVEL = 0.99
NOISE_US = 10


def readings(rows):
    """One comparison per public workload, including eager and all other listed providers."""
    best = {}
    for row in rows:
        tile, base = row.get("tileops_latency_us"), row.get("latency_us")
        if row.get("library") is None or tile is None or base is None:
            continue
        if not (math.isfinite(tile) and math.isfinite(base) and tile > 0 and base > 0):
            raise ValueError("Invalid device time")
        key = (row["op"], row["case"])
        if key in best and tile != best[key][0]:
            raise ValueError(f"Inconsistent TileOPs times for {key}")
        if key not in best or base < best[key][1]:
            best[key] = (tile, base)
    return best


def update(results, state):
    full = results.get("full_nightly")
    if not full or full["fresh_cases"] != results["manifest_cases"]:
        return None
    current = readings(results["rows"])
    if not current:
        return None

    # A docs or baseline refresh can publish the same TileOPs run several times.
    # Compare to the previous distinct run's raw misses, never its filtered verdict.
    if state and full["date"] < state["date"]:
        return None
    previous = state.get("previous") if full["run_id"] == state.get("run_id") else state
    previous = previous or {}
    earlier = {tuple(pair) for pair in previous.get("below", [])}
    below = {key for key, (tile, base) in current.items() if base / tile < LEVEL}
    behind = sum(current[key][1] >= NOISE_US or key in earlier for key in below)
    total = len(current)
    ahead = total - behind
    percent = (ahead * 1000 // total) / 10
    badge = {
        "schemaVersion": 1,
        "label": "vs best",
        "message": f"{percent:g}% ahead",
        "color": "brightgreen" if not behind else "green" if ahead / total >= 0.95 else "yellow",
    }
    summary = {
        "run_id": full["run_id"],
        "date": full["date"],
        "baseline_release": results["baseline_release"],
        "rated": total,
        "ahead_or_level": ahead,
        "behind": behind,
        "below": [list(key) for key in sorted(below)],
        "previous": {k: previous[k] for k in ("run_id", "date", "below") if k in previous},
    }
    return badge, summary


def main(source, output):
    history = output / "standing.json"
    result = update(
        json.loads(source.read_text()), json.loads(history.read_text()) if history.exists() else {}
    )
    if not result:
        print("No new rated full nightly. Keeping the published badge.")
        return
    badge, summary = result
    print(
        f"Run {summary['run_id']} · {summary['ahead_or_level']}/{summary['rated']} · {badge['message']}"
    )
    for path, data in ((history, summary), (output / "nightly-vs-baseline.json", badge)):
        path.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
