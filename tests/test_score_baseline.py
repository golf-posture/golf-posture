from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from pipeline.score_baseline import (
    angle_penalties,
    dynamics_penalties,
    fractions,
    measure,
)

FIXTURE = Path("data/score_baseline.json")
TOLERANCE = 0.02   # absolute, on fractions of the pro pool


def _write_csv(path: Path, rows: list[dict]) -> Path:
    fields = ["video_id", "event_index", "event_name", "trail_elbow_angle", "lead_elbow_angle",
              "shoulder_tilt", "hip_tilt", "spine_tilt"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    return path


class TestFractions:
    def test_fractions_at_each_score_cut(self):
        # |z| 0.5 -> 100 (full marks inside the pro range), 1.5 -> 75, 2.5 -> 32.5, 4.0 -> 0
        result = fractions([0.5, 1.5, 2.5, 4.0])

        assert result["n"] == 4
        assert result["within_1"] == pytest.approx(0.25)
        assert result["over_2"] == pytest.approx(0.5)
        assert result["below_priority"] == pytest.approx(0.5)
        assert result["below_adjust"] == pytest.approx(0.5)
        assert result["at_least_90"] == pytest.approx(0.25)

    def test_empty_pool_gives_no_fractions(self):
        assert fractions([]) == {"n": 0}


class TestPenalties:
    STATS = {"0": {
        "trail_elbow_angle": {"mean": 100.0, "std": 10.0, "stat_type": "linear_degrees", "reliability": "high"},
        "lead_elbow_angle": {"mean": 100.0, "std": 10.0, "stat_type": "linear_degrees", "reliability": "low"},
        "hip_tilt": {"mean": 175.0, "std": 5.0, "stat_type": "circular_degrees", "reliability": "high"},
    }}

    def test_angle_penalty_is_the_absolute_z_of_reliable_items_only(self, tmp_path):
        raw = _write_csv(tmp_path / "raw.csv", [
            {"video_id": 1, "event_index": 0, "event_name": "Address",
             "trail_elbow_angle": 115, "lead_elbow_angle": 140},
        ])
        stats = tmp_path / "stats.json"
        stats.write_text(json.dumps(self.STATS), encoding="utf-8")

        assert angle_penalties(raw, stats) == [pytest.approx(1.5)]

    def test_circular_features_wrap_around_180(self, tmp_path):
        raw = _write_csv(tmp_path / "raw.csv", [
            {"video_id": 1, "event_index": 0, "event_name": "Address", "hip_tilt": -175},
        ])
        stats = tmp_path / "stats.json"
        stats.write_text(json.dumps(self.STATS), encoding="utf-8")

        assert angle_penalties(raw, stats) == [pytest.approx(2.0)]   # -175 is 10 degrees past 175

    def test_missing_values_are_skipped(self, tmp_path):
        raw = _write_csv(tmp_path / "raw.csv", [{"video_id": 1, "event_index": 0, "event_name": "Address"}])
        stats = tmp_path / "stats.json"
        stats.write_text(json.dumps(self.STATS), encoding="utf-8")

        assert angle_penalties(raw, stats) == []

    def test_dynamics_penalty_is_the_robust_z_of_the_change_between_events(self, tmp_path):
        raw = _write_csv(tmp_path / "raw.csv", [
            {"video_id": 1, "event_index": 0, "event_name": "Address", "trail_elbow_angle": 100},
            {"video_id": 1, "event_index": 1, "event_name": "Toe-up", "trail_elbow_angle": 130},
        ])
        stats = tmp_path / "dyn.json"
        stats.write_text(json.dumps({"pairs": {"Address->Toe-up": {
            "start_event_index": 0, "end_event_index": 1,
            "features": {"trail_elbow_angle": {"median": 10.0, "scaled_mad": 10.0, "reliability": "high"}},
        }}}), encoding="utf-8")

        assert dynamics_penalties(raw, stats) == [pytest.approx(2.0)]


REFERENCES = {
    "tracked": ("data/tracked/pro_feature_raw.csv", "data/tracked/pro_feature_stats_reliability.json",
                "data/tracked/pro_dynamics_stats.json"),
    "refined": ("data/refined/pro_feature_raw.csv", "data/refined/pro_feature_stats_reliability.json",
                "data/refined/pro_dynamics_stats.json"),
}


class TestProPoolKeepsItsFractions:
    """Scoring the pro pool against its own stats must keep giving the same share of items at each cut.

    This is what keeps "the best N% get the top verdict" true when the reference is rebuilt with another model.
    The pro raw CSVs are not in git, so these checks run only where they exist.
    """

    @pytest.mark.parametrize("reference", sorted(REFERENCES))
    @pytest.mark.parametrize("kind", ["angle", "dynamics"])
    def test_fractions_match_the_recorded_baseline(self, reference, kind):
        raw, angle_stats, dynamics_stats = REFERENCES[reference]
        if not Path(raw).exists():
            pytest.skip(f"{raw} is not available")
        expected = json.loads(FIXTURE.read_text(encoding="utf-8"))[reference][kind]

        actual = measure(raw, angle_stats, dynamics_stats)[kind]

        for key, value in expected.items():
            if key == "n":
                continue
            assert actual[key] == pytest.approx(value, abs=TOLERANCE), f"{reference} {kind} {key}"

    def test_old_and_new_reference_agree_with_each_other(self):
        if not all(Path(p).exists() for ref in REFERENCES.values() for p in ref):
            pytest.skip("pro raw CSVs are not available")
        old = measure(*REFERENCES["tracked"])
        new = measure(*REFERENCES["refined"])

        for kind in ("angle", "dynamics"):
            for key in ("within_1", "below_priority", "below_adjust", "at_least_90"):
                assert new[kind][key] == pytest.approx(old[kind][key], abs=TOLERANCE), f"{kind} {key}"
