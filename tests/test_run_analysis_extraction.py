from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.run_analysis import effective_extraction, resolve_motion_stats_path, resolve_stats_path


class TestEffectiveExtraction:
    def test_tracked_is_used_with_mediapipe(self):
        assert effective_extraction("tracked", "mediapipe") == ("tracked", None)

    @pytest.mark.parametrize("backend", ["yolopose", "auto", "hybrid"])
    def test_tracked_falls_back_to_static_for_other_backends_with_a_note(self, backend):
        mode, note = effective_extraction("tracked", backend)

        assert mode == "static"
        assert backend in note

    @pytest.mark.parametrize("backend", ["mediapipe", "yolopose", "auto", "hybrid"])
    def test_static_is_always_static(self, backend):
        assert effective_extraction("static", backend) == ("static", None)


class TestResolveMotionStatsPath:
    """Motion stats exist for the legacy set and the refined set; tracked has none and keeps using the legacy file."""

    def test_explicit_value_always_wins(self):
        assert resolve_motion_stats_path("custom/m.json", "refined") == Path("custom/m.json")

    @pytest.mark.parametrize("reference", ["legacy", "tracked"])
    def test_legacy_and_tracked_read_the_legacy_file(self, reference):
        assert resolve_motion_stats_path(None, reference) == Path("data/pro_motion_stats.json")

    def test_refined_reads_the_refined_file(self):
        assert resolve_motion_stats_path(None, "refined") == Path("data/refined/pro_motion_stats.json")


class TestResolveStatsPath:
    def test_explicit_value_always_wins(self):
        assert resolve_stats_path("custom/x.json", "tracked", "pro_dynamics_stats.json") == Path("custom/x.json")

    def test_legacy_reference_lives_in_data_directory(self):
        assert resolve_stats_path(None, "legacy", "pro_dynamics_stats.json") == Path("data/pro_dynamics_stats.json")

    def test_refined_reference_lives_in_refined_directory(self):
        assert resolve_stats_path(None, "refined", "pro_dynamics_stats.json") == Path(
            "data/refined/pro_dynamics_stats.json"
        )

    def test_tracked_reference_lives_in_tracked_directory(self):
        assert resolve_stats_path(None, "tracked", "pro_dynamics_stats.json") == Path(
            "data/tracked/pro_dynamics_stats.json"
        )
