"""How the pro pool scores against its own stats, as fractions at the score cuts.

The app's rules are fixed numbers on a score (STATUS_CUTS, praise levels, ...).  They keep their meaning
("this share of items gets this verdict") only while a reference scores at about the same fractions.  Rebuilding
the reference with another pose model must not move them, so the fractions are recorded and tested:

  python -m pipeline.score_baseline            # print the fractions of both references
  python -m pipeline.score_baseline --write    # record them in data/score_baseline.json

Only angle features and swing dynamics are measured here: their raw per-video values are in the pro CSVs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

from pipeline.app_feedback import STATUS_CUTS, item_score
from pipeline.run_analysis import CIRCULAR_FEATURES, circular_delta
from pipeline.user_feedback import RELIABLE

FEATURES = ("trail_elbow_angle", "lead_elbow_angle", "shoulder_tilt", "hip_tilt", "spine_tilt")
FIXTURE = Path("data/score_baseline.json")
REFERENCES = {
    "tracked": ("data/tracked/pro_feature_raw.csv", "data/tracked/pro_feature_stats_reliability.json",
                "data/tracked/pro_dynamics_stats.json"),
    "refined": ("data/refined/pro_feature_raw.csv", "data/refined/pro_feature_stats_reliability.json",
                "data/refined/pro_dynamics_stats.json"),
}


def fractions(penalties: Sequence[float]) -> dict[str, Any]:
    """Share of items at each cut; `penalties` are |z| values (the item score is item_score(|z|))."""
    n = len(penalties)
    if not n:
        return {"n": 0}
    priority, adjust = STATUS_CUTS
    scores = [item_score(p) for p in penalties]
    return {
        "n": n,
        "within_1": sum(p <= 1.0 for p in penalties) / n,
        "over_2": sum(p > 2.0 for p in penalties) / n,
        "below_priority": sum(s < priority for s in scores) / n,
        "below_adjust": sum(s < adjust for s in scores) / n,
        "at_least_90": sum(s >= 90 for s in scores) / n,
    }


def _value(row: dict[str, str], feature: str) -> float | None:
    text = row.get(feature)
    return None if text in (None, "") else float(text)


def angle_penalties(raw_csv: Path | str, stats_json: Path | str) -> list[float]:
    """|z| of every reliable (event, feature) value of the pro videos against the stats' mean and std."""
    stats = json.loads(Path(stats_json).read_text(encoding="utf-8"))
    out: list[float] = []
    with Path(raw_csv).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            for feature in FEATURES:
                stat = (stats.get(row["event_index"]) or {}).get(feature)
                value = _value(row, feature)
                if not stat or value is None or stat.get("reliability") not in RELIABLE:
                    continue
                std = stat.get("std")
                if not std or std <= 0:
                    continue
                circular = stat.get("stat_type") == "circular_degrees" or feature in CIRCULAR_FEATURES
                diff = circular_delta(value, stat["mean"]) if circular else value - stat["mean"]
                out.append(abs(diff / std))
    return out


def dynamics_penalties(raw_csv: Path | str, stats_json: Path | str) -> list[float]:
    """|robust z| of the change between two consecutive events, reliable items only."""
    pairs = json.loads(Path(stats_json).read_text(encoding="utf-8"))["pairs"]
    by_video: dict[str, dict[int, dict[str, str]]] = {}
    with Path(raw_csv).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            by_video.setdefault(row["video_id"], {})[int(row["event_index"])] = row
    out: list[float] = []
    for pair in pairs.values():
        start, end = pair["start_event_index"], pair["end_event_index"]
        for feature, stat in pair["features"].items():
            mad = stat.get("scaled_mad")
            if not mad or mad <= 0 or stat.get("median") is None or stat.get("reliability") not in RELIABLE:
                continue
            for events in by_video.values():
                a = _value(events.get(start, {}), feature)
                b = _value(events.get(end, {}), feature)
                if a is None or b is None:
                    continue
                if feature in CIRCULAR_FEATURES:
                    out.append(abs(circular_delta(circular_delta(b, a), stat["median"]) / mad))
                else:
                    out.append(abs(((b - a) - stat["median"]) / mad))
    return out


def measure(raw_csv: Path | str, angle_stats: Path | str, dynamics_stats: Path | str) -> dict[str, dict[str, Any]]:
    return {"angle": fractions(angle_penalties(raw_csv, angle_stats)),
            "dynamics": fractions(dynamics_penalties(raw_csv, dynamics_stats))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help=f"record the fractions in {FIXTURE}")
    args = parser.parse_args()
    result = {name: measure(*paths) for name, paths in REFERENCES.items()}
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.write:
        FIXTURE.write_text(text + "\n", encoding="utf-8")
        print(f"written: {FIXTURE}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
