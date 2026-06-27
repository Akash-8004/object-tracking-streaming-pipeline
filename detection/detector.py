"""
YOLOv8 detection wrapper with integrated ByteTrack tracking.

Design decision: We use ``model.track(persist=True)`` instead of
running detection and tracking as separate steps.  Ultralytics'
native tracking keeps ByteTrack inside its optimised C++/CUDA path,
which is measurably faster than calling a Python-side tracker on
every frame.

The Detector generates a temporary ``bytetrack.yaml`` from the
application config so all tracker parameters are centralised in
one place (config.yaml) and the user never has to touch the
Ultralytics internal YAML format.

Interaction with the system:
    - ``main.py`` creates one ``Detector`` at startup.
    - Each frame goes through ``detect_and_track()`` → returns a
      ``DetectionResult`` dataclass consumed by the visualizer
      and track manager.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from config.settings import AppConfig


# ── Data container returned to the pipeline ───────────────────

@dataclass
class DetectionResult:
    """
    Parsed output of a single frame's detection + tracking pass.

    All arrays share the same first dimension (N detected objects).
    ``track_ids`` may be empty if tracking hasn't initialised yet.
    """
    boxes: np.ndarray            # (N, 4)  x1 y1 x2 y2
    confidences: np.ndarray      # (N,)
    class_ids: np.ndarray        # (N,)    integer class indices
    track_ids: np.ndarray        # (N,)    integer track IDs (may be empty)
    class_names: Dict[int, str] = field(default_factory=dict)  # {0: "person", ...}


# ── Detector class ────────────────────────────────────────────

class Detector:
    """
    Thin wrapper around ``ultralytics.YOLO`` that owns model loading,
    device selection, and tracker configuration.
    """

    def __init__(self, config: AppConfig):
        self._conf = config.confidence_threshold
        self._iou = config.iou_threshold

        # Resolve device: "auto" → CUDA if available, else CPU
        self._device = self._resolve_device(config.device)
        print(f"[detector] Using device: {self._device}")

        # Load YOLOv8 model (auto-downloads weights on first run)
        self._model = YOLO(config.model_path)

        # Generate the tracker YAML that Ultralytics expects
        self._tracker_config = self._build_tracker_yaml(config)

        # Cache class-name mapping (constant across frames)
        self.class_names: Dict[int, str] = self._model.names

    # ── Public API ────────────────────────────────────────────

    def detect_and_track(self, frame: np.ndarray) -> DetectionResult:
        """
        Run detection + ByteTrack tracking on a single BGR frame.

        Returns:
            DetectionResult with all per-object arrays aligned.
        """
        results = self._model.track(
            source=frame,
            persist=True,           # keep Kalman state across frames
            conf=self._conf,
            iou=self._iou,
            tracker=self._tracker_config,
            device=self._device,
            verbose=False,          # suppress per-frame logging
        )
        return self._parse(results[0])

    # ── Internal helpers ──────────────────────────────────────

    @staticmethod
    def _resolve_device(device_str: str) -> str:
        """Map 'auto' to the best available device."""
        if device_str == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device_str

    @staticmethod
    def _build_tracker_yaml(config: AppConfig) -> str:
        """
        Write a temporary bytetrack.yaml that Ultralytics consumes.

        We generate this dynamically so the user only needs to
        edit config.yaml — no need to find and modify the
        Ultralytics internal YAML.
        """
        tracker_dict = {
            "tracker_type": "bytetrack",
            "track_high_thresh": config.tracker.track_high_thresh,
            "track_low_thresh": config.tracker.track_low_thresh,
            "new_track_thresh": config.tracker.new_track_thresh,
            "track_buffer": config.tracker.track_buffer,
            "match_thresh": config.tracker.match_thresh,
            "fuse_score": True,
        }
        # NamedTemporaryFile with delete=False keeps the file alive for
        # the lifetime of the process.  Ultralytics reads it once per
        # model.track() call.
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", prefix="bytetrack_",
            delete=False,
        )
        yaml.dump(tracker_dict, tmp, default_flow_style=False)
        tmp.close()
        return tmp.name

    def _parse(self, result) -> DetectionResult:
        """Extract numpy arrays from an Ultralytics Results object."""
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)

        # Track IDs can be None if the tracker hasn't assigned IDs yet
        raw_ids = result.boxes.id
        if raw_ids is not None:
            track_ids = raw_ids.cpu().numpy().astype(int)
        else:
            track_ids = np.array([], dtype=int)

        return DetectionResult(
            boxes=boxes,
            confidences=confs,
            class_ids=cls_ids,
            track_ids=track_ids,
            class_names=self.class_names,
        )
