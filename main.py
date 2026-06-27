"""
Pipeline orchestrator — wires configuration, detection, tracking,
visualization, and optional UDP streaming into a real-time frame loop.

This file contains NO business logic — only orchestration:
  1. Parse CLI arguments
  2. Load config
  3. Initialise modules
  4. Run the frame loop
  5. Save output and clean up

Press 'q' to quit.  Ctrl+C is also handled gracefully.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from config.settings import load_config
from detection.detector import Detector
from tracking.tracker import TrackManager
from utils.fps import FPSCounter
from visualization.visualizer import draw_detections, draw_hud, draw_trajectories
from networking.stream_server import FrameStreamer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-time object detection and multi-object tracking (Phase 1)",
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml)",
    )
    parser.add_argument(
        "--source", type=str, default=None,
        help="Override video source (webcam index or file path)",
    )
    return parser.parse_args()


def open_video_source(source) -> cv2.VideoCapture:
    """
    Open a video capture from webcam index or file path.

    Raises:
        SystemExit: if the source cannot be opened.
    """
    # Try to interpret as integer (webcam index)
    if isinstance(source, int):
        cap = cv2.VideoCapture(source)
    elif isinstance(source, str) and source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        path = Path(source)
        if not path.exists():
            print(f"[error] Video file not found: {path}")
            sys.exit(1)
        cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        print(f"[error] Cannot open video source: {source}")
        sys.exit(1)

    return cap


def create_video_writer(
    cap: cv2.VideoCapture,
    output_dir: str,
    source,
) -> cv2.VideoWriter:
    """
    Create a VideoWriter for saving the annotated output.

    The output filename is timestamped to avoid overwriting previous
    runs.  Uses the same resolution and FPS as the input source.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Build a descriptive filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        tag = f"webcam_{source}"
    else:
        tag = Path(str(source)).stem
    filename = output_path / f"{tag}_{timestamp}.mp4"

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0  # fallback for webcam

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(filename), fourcc, fps, (w, h))

    if not writer.isOpened():
        print(f"[warning] Could not create video writer for {filename}")
        return None

    print(f"[output] Saving to: {filename}")
    return writer


def run() -> None:
    """Main pipeline loop."""
    args = parse_args()

    # ── 1. Configuration ──────────────────────────────────────
    config = load_config(args.config)
    video_source = args.source if args.source is not None else config.video_source
    print(f"[pipeline] Video source : {video_source}")
    print(f"[pipeline] Model        : {config.model_path}")
    print(f"[pipeline] Confidence   : {config.confidence_threshold}")
    print(f"[pipeline] IoU          : {config.iou_threshold}")

    # ── 2. Initialise modules ─────────────────────────────────
    detector = Detector(config)
    track_manager = TrackManager(
        max_length=config.visualization.trajectory_length,
        stale_threshold=config.tracker.track_buffer * 2,
    )
    fps_counter = FPSCounter()

    # ── Streaming (optional) ─────────────────────────────────
    streamer = None
    if config.streaming.enabled:
        streamer = FrameStreamer(
            host=config.streaming.host,
            port=config.streaming.port,
            jpeg_quality=config.streaming.jpeg_quality,
            chunk_size=config.streaming.chunk_size,
        )

    # ── 3. Open video source ──────────────────────────────────
    cap = open_video_source(video_source)
    writer = create_video_writer(cap, config.output_dir, video_source)

    print("[pipeline] Running — press 'q' to quit.\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[pipeline] End of video stream.")
                break

            fps_counter.tick()

            # ── Detection + Tracking ─────────────────────────
            result = detector.detect_and_track(frame)

            # ── Trajectory management ────────────────────────
            trajectories = track_manager.update(
                result.track_ids, result.boxes,
            )

            # ── Visualization ────────────────────────────────
            vis = config.visualization

            frame = draw_detections(
                frame,
                result.boxes,
                result.class_ids,
                result.confidences,
                result.track_ids,
                result.class_names,
                vis,
            )
            frame = draw_trajectories(
                frame, trajectories, result.track_ids, vis,
            )

            object_count = len(result.track_ids)
            frame = draw_hud(frame, fps_counter.get_fps(), object_count, vis)

            # ── Display + Save + Stream ──────────────────────
            cv2.imshow("Vyorius — Object Detection & Tracking", frame)
            if writer is not None:
                writer.write(frame)
            if streamer is not None:
                streamer.send_frame(frame, object_count)

            # 'q' or ESC to quit
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("[pipeline] Quit requested.")
                break

    except KeyboardInterrupt:
        print("\n[pipeline] Interrupted by user.")

    finally:
        # ── 4. Cleanup ───────────────────────────────────────
        cap.release()
        if writer is not None:
            writer.release()
            print("[pipeline] Output video saved.")
        if streamer is not None:
            streamer.close()
        cv2.destroyAllWindows()
        print("[pipeline] Resources released. Done.")


if __name__ == "__main__":
    run()
