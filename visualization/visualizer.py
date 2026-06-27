"""
Visualization module — all OpenCV drawing logic lives here.

Design decision: We draw with raw ``cv2`` primitives instead of using
a library like ``supervision``.  This gives us:
  • Full control over layout, colour palette, and label formatting.
  • Zero additional dependency for rendering.
  • Easy customisation without learning a third-party annotation API.

The Visualizer is a pure function module — it receives a frame and
data, draws on it, and returns the annotated frame.  It never calls
the detector or tracker.

Interaction with the system:
    - ``main.py`` passes the frame, DetectionResult, trajectories,
      and HUD metrics to the three ``draw_*`` functions.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

from config.settings import VisualizationConfig


# ── Colour palette ────────────────────────────────────────────
# 20 visually distinct, saturated colours (BGR for OpenCV).
# Track IDs are mapped via modulo so every ID gets a stable colour.

_PALETTE = [
    (72, 61, 255),     # red
    (196, 205, 78),    # teal
    (0, 195, 255),     # amber
    (180, 105, 255),   # pink
    (71, 200, 62),     # green
    (255, 165, 0),     # blue
    (50, 205, 154),    # lime
    (255, 128, 0),     # deep blue
    (128, 0, 255),     # magenta
    (0, 215, 255),     # yellow
    (235, 206, 135),   # sky blue
    (42, 42, 165),     # brown
    (0, 140, 255),     # orange
    (219, 112, 147),   # pale violet
    (255, 191, 0),     # deep sky blue
    (47, 255, 173),    # spring green
    (238, 130, 238),   # violet
    (0, 252, 124),     # chartreuse
    (211, 0, 148),     # purple
    (180, 180, 180),   # grey (fallback)
]


def _color_for_id(track_id: int) -> Tuple[int, int, int]:
    """Deterministic colour for a track ID."""
    return _PALETTE[track_id % len(_PALETTE)]


# ── Public drawing functions ──────────────────────────────────

def draw_detections(
    frame: np.ndarray,
    boxes: np.ndarray,
    class_ids: np.ndarray,
    confidences: np.ndarray,
    track_ids: np.ndarray,
    class_names: Dict[int, str],
    vis_cfg: VisualizationConfig,
) -> np.ndarray:
    """
    Draw bounding boxes with class labels, confidence, and track IDs.

    Each box gets a coloured rectangle and a label pill above it
    containing: ``ID:<track_id> <class> <conf%>``.
    """
    has_tracks = len(track_ids) == len(boxes)
    thickness = vis_cfg.bbox_thickness
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = vis_cfg.font_scale

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)

        # Pick colour by track ID (or class ID if tracking not ready)
        tid = int(track_ids[i]) if has_tracks else int(class_ids[i])
        color = _color_for_id(tid)

        # ── Bounding box ──────────────────────────────────────
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # ── Label text ────────────────────────────────────────
        cls_name = class_names.get(int(class_ids[i]), "?")
        conf = confidences[i]

        if has_tracks:
            label = f"ID:{tid} {cls_name} {conf:.0%}"
        else:
            label = f"{cls_name} {conf:.0%}"

        # Measure text for background pill
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)
        pill_y1 = max(y1 - th - 10, 0)
        pill_y2 = y1

        cv2.rectangle(frame, (x1, pill_y1), (x1 + tw + 8, pill_y2), color, -1)
        cv2.putText(
            frame, label,
            (x1 + 4, pill_y2 - 4),
            font, font_scale, (255, 255, 255), 1, cv2.LINE_AA,
        )

    return frame


def draw_trajectories(
    frame: np.ndarray,
    trajectories: Dict[int, List[Tuple[int, int]]],
    active_track_ids: np.ndarray,
    vis_cfg: VisualizationConfig,
) -> np.ndarray:
    """
    Draw trajectory trails (polylines) for each tracked object.

    The trail fades from dim (oldest point) to bright (newest point)
    by linearly interpolating the colour intensity.  This makes
    the direction of motion visually obvious.
    """
    active_set = set(int(t) for t in active_track_ids) if len(active_track_ids) > 0 else set()
    thickness = vis_cfg.trajectory_thickness

    for tid, points in trajectories.items():
        if tid not in active_set or len(points) < 2:
            continue

        base_color = _color_for_id(tid)
        n = len(points)

        # Draw segment-by-segment with fading intensity
        for j in range(1, n):
            # alpha ramps from 0.3 (oldest) to 1.0 (newest)
            alpha = 0.3 + 0.7 * (j / n)
            seg_color = tuple(int(c * alpha) for c in base_color)
            cv2.line(
                frame,
                points[j - 1], points[j],
                seg_color, thickness, cv2.LINE_AA,
            )

    return frame


def draw_hud(
    frame: np.ndarray,
    fps: float,
    object_count: int,
    vis_cfg: VisualizationConfig,
) -> np.ndarray:
    """
    Draw a heads-up display with FPS and active object count.

    A semi-transparent dark panel in the top-left keeps the text
    readable regardless of the background scene.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.7
    color_text = (255, 255, 255)
    lines = []

    if vis_cfg.show_fps:
        lines.append(f"FPS: {fps:.1f}")
    if vis_cfg.show_count:
        lines.append(f"Objects: {object_count}")

    if not lines:
        return frame

    # Calculate panel dimensions
    padding = 12
    line_height = 30
    panel_h = padding * 2 + line_height * len(lines)
    panel_w = 200

    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Draw text lines
    for idx, text in enumerate(lines):
        y = 10 + padding + line_height * (idx + 1) - 6
        cv2.putText(frame, text, (20, y), font, scale, color_text, 2, cv2.LINE_AA)

    return frame
