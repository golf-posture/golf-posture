from __future__ import annotations

import pytest

from pipeline.extract_pro_landmarks_tracked import (
    FIELDNAMES,
    LANDMARK_COLUMNS,
    landmark_rows,
    process_video_landmarks,
)

EVENTS = [10, 20, 30, 40, 50, 60, 70, 80]


def _joint(x, y, vis=0.9):
    return (x, y, vis, 0.0, 0.0, 0.0)


def _frame(vis=0.9):
    return {"NOSE": _joint(50, 10, vis), "LEFT_SHOULDER": _joint(60, 30, vis), "RIGHT_SHOULDER": _joint(40, 30, vis)}


class TestLandmarkRows:
    def test_writes_one_row_per_event_with_ids_and_coordinates(self):
        frames = [_frame() for _ in range(100)]

        rows = landmark_rows(7, frames, EVENTS)

        assert len(rows) == 8
        assert rows[0]["video_id"] == 7 and rows[0]["event_index"] == 0 and rows[0]["frame_index"] == 10
        assert rows[3]["event_name"] == "Top"
        assert rows[0]["lm_NOSE_x"] == 50 and rows[0]["lm_LEFT_SHOULDER_y"] == 30
        assert rows[0]["pose_detected"] is True

    def test_blanks_landmarks_below_the_analysis_visibility_threshold(self):
        frames = [_frame(vis=0.2) for _ in range(100)]

        row = landmark_rows(1, frames, EVENTS)[0]

        assert row["lm_NOSE_x"] == "" and row["lm_NOSE_y"] == ""

    def test_missing_frame_gives_an_empty_row(self):
        frames = [None] * 100

        row = landmark_rows(1, frames, EVENTS)[0]

        assert row["pose_detected"] is False
        assert all(row[column] == "" for column in LANDMARK_COLUMNS)

    def test_rows_only_use_declared_columns(self):
        row = landmark_rows(1, [_frame()] * 100, EVENTS)[0]

        assert set(row) <= set(FIELDNAMES)

    def test_columns_match_the_ones_compute_motion_stats_reads(self):
        for name in ("NOSE", "LEFT_SHOULDER", "RIGHT_HIP", "LEFT_ANKLE"):
            assert f"lm_{name}_x" in LANDMARK_COLUMNS and f"lm_{name}_y" in LANDMARK_COLUMNS


class TestProcessVideoLandmarks:
    @pytest.fixture(autouse=True)
    def fake_tracking(self, monkeypatch):
        from pipeline import extract_pro_landmarks_tracked as module

        self.module = module
        self.refine_calls = []
        monkeypatch.setattr(module, "video_frame_count", lambda path: 100)
        monkeypatch.setattr(module, "extract_tracked_frames", lambda path, last: [_frame() for _ in range(last + 1)])

    def test_without_a_source_frames_are_not_refined(self, monkeypatch):
        monkeypatch.setattr(self.module, "refine_frames", lambda *a, **k: self.refine_calls.append(a))

        rows = process_video_landmarks("v.mp4", 3, EVENTS)

        assert len(rows) == 8 and not self.refine_calls

    def test_with_a_source_the_refined_frames_are_used(self, monkeypatch):
        from pipeline.pose_refiner import RefineResult

        replaced = {**_frame(), "LEFT_SHOULDER": _joint(99, 99)}

        def fake_refine(frames, start, path, events, source):
            merged = list(frames)
            merged[20] = replaced
            return RefineResult(merged, "ok", 1, frozenset({20}))

        monkeypatch.setattr(self.module, "refine_frames", fake_refine)

        rows = process_video_landmarks("v.mp4", 3, EVENTS, source=object())

        assert rows[1]["lm_LEFT_SHOULDER_x"] == 99
        assert rows[0]["lm_LEFT_SHOULDER_x"] == 60

    def test_a_failed_refiner_raises_instead_of_writing_unrefined_rows(self, monkeypatch):
        from pipeline.pose_refiner import RefineResult

        monkeypatch.setattr(self.module, "refine_frames", lambda *a, **k: RefineResult(a[0], "model_missing", 0))

        with pytest.raises(RuntimeError):
            process_video_landmarks("v.mp4", 3, EVENTS, source=object())
