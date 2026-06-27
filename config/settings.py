"""
Configuration loader — reads config.yaml into validated Pydantic models.

Design decision: Pydantic gives us type coercion, default values, and
validation errors at startup (fail-fast) with zero boilerplate. A flat
YAML file keeps configuration human-readable and version-controllable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import yaml
from pydantic import BaseModel, Field


# ── Nested config sections ───────────────────────────────────

class TrackerConfig(BaseModel):
    """ByteTrack hyper-parameters passed to the Ultralytics tracker."""
    track_high_thresh: float = Field(0.25, description="High-confidence detection threshold")
    track_low_thresh: float = Field(0.1, description="Low-confidence threshold (second association)")
    new_track_thresh: float = Field(0.25, description="Minimum confidence to start a new track")
    track_buffer: int = Field(30, description="Frames to keep a lost track alive")
    match_thresh: float = Field(0.8, description="IoU matching threshold")


class VisualizationConfig(BaseModel):
    """Controls what gets drawn on each frame."""
    trajectory_length: int = Field(30, description="Past positions per track")
    show_fps: bool = True
    show_count: bool = True
    bbox_thickness: int = 2
    font_scale: float = 0.6
    trajectory_thickness: int = 2


class StreamingConfig(BaseModel):
    """UDP streaming parameters for Phase 2."""
    enabled: bool = Field(False, description="Enable UDP frame streaming")
    host: str = Field("127.0.0.1", description="Target IP for streaming")
    port: int = Field(9999, description="Target UDP port")
    jpeg_quality: int = Field(80, description="JPEG encoding quality (1-100)")
    chunk_size: int = Field(1400, description="Max payload bytes per UDP packet")


# ── Top-level application config ─────────────────────────────

class AppConfig(BaseModel):
    """
    Root configuration model.

    Every field has a sensible default so the app runs out-of-the-box
    with ``python main.py`` (webcam, yolov8n auto-download).
    """
    model_path: str = "yolov8n.pt"
    device: str = "auto"
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    video_source: Union[int, str] = 0
    output_dir: str = "outputs"
    tracker: TrackerConfig = TrackerConfig()
    visualization: VisualizationConfig = VisualizationConfig()
    streaming: StreamingConfig = StreamingConfig()


def load_config(path: Union[str, Path] = "config.yaml") -> AppConfig:
    """
    Load and validate application configuration.

    Falls back to built-in defaults if the file is missing, so the
    application always starts — useful for first-run / CI.
    """
    config_path = Path(path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return AppConfig(**raw)

    print(f"[config] {config_path} not found — using defaults.")
    return AppConfig()
