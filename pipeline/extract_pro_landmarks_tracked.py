"""Per-event landmark coordinates of the pro videos, measured the way the analysis measures a user video.

The motion metrics (shoulder/hip turn, X-factor, head movement, ...) are computed from these coordinates.
`pipeline.extract_pro_landmarks` measures them one frame at a time without tracking and without the pose
refiner, while the analysis tracks the golfer and, with `--pose-refiner`, replaces the arm joints (shoulders
included) around each event. This script reproduces the analysis path so the reference stats match it.

The CSV has the columns `pipeline.compute_motion_stats` reads, so its output feeds that script unchanged:

  python -m pipeline.extract_pro_landmarks_tracked --events-table <pro_feature_raw_tracked.csv> \\
      --refiner-cache <refiner_cache.json> --output data/refined/pro_landmarks_raw.csv
  python -m pipeline.compute_motion_stats --landmarks-csv data/refined/pro_landmarks_raw.csv \\
      --output-json data/refined/pro_motion_stats.json
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Sequence

from pipeline.extract_pro_features import read_labels
from pipeline.extract_pro_features_tracked import table_events
from pipeline.pose_refiner import PoseSource, refine_frames
from pipeline.pose_tracking import (
    HALF_WINDOW,
    MAX_GAP,
    FrameJoints,
    apply_visibility,
    event_frames,
    extract_tracked_frames,
    resolve_path,
)
from pipeline.refiner_cache import CachedSource
from pipeline.run_analysis import EVENT_NAMES, LANDMARK_NAMES, video_frame_count
from pipeline.user_tracking import LANDMARK_MIN_VISIBILITY

LANDMARK_COLUMNS = [f"lm_{name}_{axis}" for name in LANDMARK_NAMES for axis in ("x", "y")]
FIELDNAMES = ["video_id", "event_index", "event_name", "frame_index", "pose_detected", *LANDMARK_COLUMNS]


def _cells(frame: FrameJoints | None) -> dict[str, float | str]:
    """Coordinates of every motion landmark; joints the analysis would drop (low visibility) are blank."""
    points = {} if frame is None else apply_visibility(
        {name: (joint[0], joint[1], joint[2]) for name, joint in frame.items()}, LANDMARK_MIN_VISIBILITY
    )
    cells: dict[str, float | str] = {}
    for name in LANDMARK_NAMES:
        point = points.get(name)
        cells[f"lm_{name}_x"] = "" if point is None else point[0]
        cells[f"lm_{name}_y"] = "" if point is None else point[1]
    return cells


def landmark_rows(video_id: int, frames: Sequence[FrameJoints | None], frame_indices: Sequence[int]) -> list[dict[str, Any]]:
    """One row per event."""
    rows = []
    for event_index, frame_index in enumerate(frame_indices):
        frame = frames[frame_index] if 0 <= frame_index < len(frames) else None
        rows.append({
            "video_id": video_id,
            "event_index": event_index,
            "event_name": EVENT_NAMES[event_index],
            "frame_index": frame_index,
            "pose_detected": frame is not None,
            **_cells(frame),
        })
    return rows


def process_video_landmarks(
    video_path: Path | str, video_id: int, indices: list[int], source: PoseSource | None = None
) -> list[dict[str, Any]]:
    """Rows of one video; with a `source`, arm joints around the events are refined as in the analysis."""
    last = min(max(indices) + HALF_WINDOW + MAX_GAP, max(0, video_frame_count(video_path) - 1))
    frames = extract_tracked_frames(video_path, last)
    if source is not None:
        result = refine_frames(frames, 0, video_path, dict(enumerate(indices)), source)
        if result.status != "ok":
            raise RuntimeError(f"pose refiner {result.status}")
        frames = result.frames
    return landmark_rows(video_id, frames, indices)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos-dir", default="learning_video/golfdb_720p_slice")
    parser.add_argument("--labels", default="event_detection/data/golfDB_labels.csv")
    parser.add_argument("--output", default="data/pro_landmarks_raw.csv")
    parser.add_argument("--limit", type=int, help="Only process the first N videos (smoke test).")
    parser.add_argument("--events-table", help="Take event frames from this table (video_id, event_index, "
                        "frame_index) instead of --labels.")
    parser.add_argument("--refiner-cache", help="Replace arm joints around the events with the answers in this "
                        "pipeline.refiner_cache file (needs --events-table).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.refiner_cache and not args.events_table:
        raise SystemExit("--refiner-cache needs --events-table (the cache holds answers for those event frames)")
    videos_dir = resolve_path(args.videos_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    source = CachedSource.load(Path(args.refiner_cache)) if args.refiner_cache else None

    if args.events_table:
        events = table_events(Path(args.events_table))
    else:
        labels = read_labels(resolve_path(args.labels))
        events = {video: event_frames(raw)[: len(EVENT_NAMES)] for video, raw in labels.items()}
    video_ids = sorted(video for video in events if (videos_dir / f"{video}.mp4").exists())
    if args.limit is not None:
        video_ids = video_ids[: args.limit]

    failures: list[int] = []
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for done, video_id in enumerate(video_ids, start=1):
            try:
                rows = process_video_landmarks(videos_dir / f"{video_id}.mp4", video_id, events[video_id], source)
            except Exception as exc:  # keep going; failed videos are reported, not silently dropped
                print(f"video {video_id} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                failures.append(video_id)
                continue
            writer.writerows(rows)
            f.flush()
            if done % 20 == 0 or done == len(video_ids):
                print(f"[{done}/{len(video_ids)}] failed so far: {len(failures)}", flush=True)
    print(f"written: {output}  videos ok: {len(video_ids) - len(failures)}  failed: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
