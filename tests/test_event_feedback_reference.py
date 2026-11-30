from __future__ import annotations

from pathlib import Path

import pytest

from pipeline import event_feedback
from pipeline.run_analysis import EVENT_NAMES

FRAMES = list(range(10, 10 + len(EVENT_NAMES)))


def _pose(refined: bool) -> dict:
    return {"features": {}, "landmarks": {}, "pose_detected": True,
            "qc": {"refined_frames": 3 if refined else 0, "refined_event": refined}}


@pytest.fixture
def loaded(monkeypatch):
    """Paths of every stats file feedback_for_frames reads, with the heavy steps replaced."""
    paths: list[Path] = []
    monkeypatch.setattr(event_feedback, "load_stats", lambda path: paths.append(Path(path)) or {})
    monkeypatch.setattr(event_feedback, "add_derived_features", lambda features: features)
    monkeypatch.setattr(event_feedback, "feedback_for_event", lambda *a, **k: {})
    monkeypatch.setattr(event_feedback, "mahalanobis_combined_score", lambda *a, **k: None)
    monkeypatch.setattr(event_feedback, "evaluate_sequence_features", lambda *a, **k: {})
    monkeypatch.setattr(event_feedback, "evaluate_swing_motion", lambda *a, **k: None)
    monkeypatch.setattr(event_feedback, "build_app_payload", lambda analysis: {"meta": {}})
    return paths


def _run(monkeypatch, refined: bool):
    monkeypatch.setattr(event_feedback, "analyze_user_video",
                        lambda *a, **k: [_pose(refined) for _ in EVENT_NAMES])
    return event_feedback.feedback_for_frames(Path("v.mp4"), FRAMES, lambda: None)


class TestReferenceSetFollowsTheModel:
    """Values measured with the new model are compared with stats measured with it, motion stats included."""

    def test_refined_frames_use_the_refined_motion_stats(self, monkeypatch, loaded):
        _run(monkeypatch, refined=True)

        assert any(p.parts[-2:] == ("refined", "pro_motion_stats.json") for p in loaded)
        assert not any(p.parts[-2:] == ("data", "pro_motion_stats.json") for p in loaded)

    def test_unrefined_frames_keep_the_legacy_motion_stats(self, monkeypatch, loaded):
        _run(monkeypatch, refined=False)

        assert any(p.parts[-2:] == ("data", "pro_motion_stats.json") for p in loaded)
        assert not any("refined" in p.parts for p in loaded)
