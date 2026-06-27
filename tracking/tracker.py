"""
Trajectory manager for multi-object tracking.

Design decision: Ultralytics' built-in ByteTrack handles the core
tracking (Kalman prediction, Hungarian matching, ID assignment), but
it does NOT store historical positions.  This module fills that gap
with a lightweight per-ID deque of centre-points, capped at N frames.

Stale tracks (IDs not seen for ``track_buffer`` consecutive frames)
are pruned automatically to prevent unbounded memory growth.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, Tuple

import numpy as np


class TrackManager:
    """
    Stores the trajectory (last N centre-points) for every active track.

    Interaction with the rest of the system:
        - ``main.py`` calls ``update()`` after each detection frame.
        - ``Visualizer`` reads ``get_trajectories()`` to draw trails.
    """

    def __init__(self, max_length: int = 30, stale_threshold: int = 60):
        """
        Args:
            max_length:      Number of past centre-points to retain per track.
            stale_threshold: Remove a track after this many consecutive frames
                             without an update (prevents memory leaks on
                             long-running sessions).
        """
        self._max_length = max_length
        self._stale_threshold = stale_threshold

        # {track_id: deque([(cx, cy), ...], maxlen=max_length)}
        self._trajectories: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=self._max_length)
        )
        # Counts how many consecutive frames each ID has been absent
        self._missed_counts: Dict[int, int] = defaultdict(int)

    # ── Public API ────────────────────────────────────────────

    def update(
        self,
        track_ids: np.ndarray,
        boxes: np.ndarray,
    ) -> Dict[int, list[Tuple[int, int]]]:
        """
        Append new centre-points and prune stale tracks.

        Args:
            track_ids: (N,) int array of active track IDs this frame.
            boxes:     (N, 4) float array of bounding boxes [x1, y1, x2, y2].

        Returns:
            Dictionary mapping each active track ID to its trajectory
            as a list of (cx, cy) integer tuples (oldest → newest).
        """
        active_ids = set()

        for tid, box in zip(track_ids, boxes):
            tid = int(tid)
            active_ids.add(tid)

            # Centre-point of the bounding box
            cx = int((box[0] + box[2]) / 2)
            cy = int((box[1] + box[3]) / 2)
            self._trajectories[tid].append((cx, cy))

            # Reset missed counter — this track is alive
            self._missed_counts[tid] = 0

        # Increment missed counter for tracks not seen this frame
        disappeared = set(self._trajectories.keys()) - active_ids
        for tid in disappeared:
            self._missed_counts[tid] += 1

        # Prune tracks that have been absent too long
        self._prune_stale()

        return self.get_trajectories()

    def get_trajectories(self) -> Dict[int, list[Tuple[int, int]]]:
        """Return a snapshot of all tracked trajectories."""
        return {tid: list(pts) for tid, pts in self._trajectories.items()}

    # ── Internal ──────────────────────────────────────────────

    def _prune_stale(self) -> None:
        """Remove tracks that have exceeded the stale threshold."""
        to_delete = [
            tid for tid, count in self._missed_counts.items()
            if count > self._stale_threshold
        ]
        for tid in to_delete:
            del self._trajectories[tid]
            del self._missed_counts[tid]
