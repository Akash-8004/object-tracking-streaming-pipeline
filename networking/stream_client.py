"""
UDP stream client — receives, reassembles, and displays streamed frames.

Design decision: This is a fully standalone script that runs
independently of the CV pipeline.  It only imports
``networking.packet`` for protocol compatibility — no detection,
tracking, or Ultralytics dependencies.  This means it can run on
a completely different machine with just Python + OpenCV + numpy.

Reassembly strategy:
    - Incoming packets are grouped by ``frame_id``.
    - Once all ``total_chunks`` for a frame arrive, the payloads
      are concatenated in chunk-index order and JPEG-decoded.
    - Stale frames (older than the latest completed frame) are
      discarded to prevent memory leaks.
    - A per-frame timeout ensures that partially-received frames
      don't accumulate forever.

Usage:
    python -m networking.stream_client
    python -m networking.stream_client --host 0.0.0.0 --port 9999
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
from collections import defaultdict
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from networking.packet import HEADER_SIZE, DEFAULT_CHUNK_SIZE, PacketHeader, unpack_header


# ── Frame buffer for reassembly ───────────────────────────────

class _FrameBuffer:
    """
    Collects chunks for a single frame and tracks completion.

    Not meant to be used directly — ``FrameReceiver`` manages
    a dict of these internally.
    """

    def __init__(self, total_chunks: int, total_size: int,
                 timestamp: float, object_count: int):
        self.total_chunks = total_chunks
        self.total_size = total_size
        self.timestamp = timestamp
        self.object_count = object_count
        self.chunks: Dict[int, bytes] = {}
        self.created_at: float = time.time()

    def add_chunk(self, idx: int, payload: bytes) -> None:
        """Store a chunk payload by its index."""
        self.chunks[idx] = payload

    @property
    def is_complete(self) -> bool:
        """True when every chunk has been received."""
        return len(self.chunks) == self.total_chunks

    def assemble(self) -> bytes:
        """Concatenate chunks in order to reconstruct the full JPEG."""
        return b"".join(
            self.chunks[i] for i in range(self.total_chunks)
        )


# ── Frame receiver ────────────────────────────────────────────

class FrameReceiver:
    """
    Binds a UDP socket, receives fragmented packets, reassembles
    frames, and returns decoded BGR images.

    Usage::

        receiver = FrameReceiver(host="0.0.0.0", port=9999)
        frame, meta = receiver.receive_frame()
        if frame is not None:
            cv2.imshow("stream", frame)
        receiver.close()
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 9999,
        timeout: float = 2.0,
        frame_timeout: float = 0.5,
    ):
        """
        Args:
            host:          Address to bind (0.0.0.0 = all interfaces).
            port:          UDP port to listen on.
            timeout:       Socket recv timeout in seconds.
            frame_timeout: Max seconds to wait for all chunks of a frame
                           before dropping it (packet loss handling).
        """
        self._frame_timeout = frame_timeout
        self._buffers: Dict[int, _FrameBuffer] = {}
        self._last_completed_id: int = -1

        # Create and bind UDP socket
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setsockopt(
            socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024,  # 4 MB
        )
        self._socket.settimeout(timeout)
        self._socket.bind((host, port))

        print(f"[client] Listening on {host}:{port}")

    # ── Public API ────────────────────────────────────────────

    def receive_frame(self) -> Tuple[Optional[np.ndarray], Optional[PacketHeader]]:
        """
        Block until a complete frame is reassembled, or return
        (None, None) on timeout.

        Returns:
            (frame, header) — BGR numpy array and the header from
            the first chunk (contains timestamp, object_count, etc).
            Returns (None, None) if no complete frame is available.
        """
        while True:
            try:
                # Max packet size: header + chunk payload
                data, addr = self._socket.recvfrom(HEADER_SIZE + DEFAULT_CHUNK_SIZE + 1024)
            except socket.timeout:
                return None, None

            if len(data) < HEADER_SIZE:
                continue  # Runt packet — discard

            header = unpack_header(data)
            payload = data[HEADER_SIZE:]
            frame_id = header.frame_id

            # Skip frames older than the last completed one
            if frame_id <= self._last_completed_id:
                continue

            # Create buffer if this is the first chunk of a new frame
            if frame_id not in self._buffers:
                self._buffers[frame_id] = _FrameBuffer(
                    total_chunks=header.total_chunks,
                    total_size=header.total_size,
                    timestamp=header.timestamp,
                    object_count=header.object_count,
                )

            buf = self._buffers[frame_id]
            buf.add_chunk(header.chunk_idx, payload)

            # Check completion
            if buf.is_complete:
                jpeg_data = buf.assemble()
                self._last_completed_id = frame_id
                self._cleanup_stale()

                # Decode JPEG → BGR numpy array
                frame = cv2.imdecode(
                    np.frombuffer(jpeg_data, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
                if frame is not None:
                    return frame, header
                # Decode failed — corrupted data, drop it
                continue

            # Prune timed-out partial frames
            self._cleanup_stale()

    def close(self) -> None:
        """Release the UDP socket."""
        self._socket.close()
        print("[client] Socket closed.")

    # ── Internal ──────────────────────────────────────────────

    def _cleanup_stale(self) -> None:
        """
        Remove frame buffers that are:
          - Older than the last completed frame (no longer needed)
          - Older than the frame_timeout (packet loss — give up)
        """
        now = time.time()
        stale_ids = [
            fid for fid, buf in self._buffers.items()
            if fid <= self._last_completed_id
            or (now - buf.created_at) > self._frame_timeout
        ]
        for fid in stale_ids:
            del self._buffers[fid]


# ── Client HUD drawing ───────────────────────────────────────

def _draw_client_hud(
    frame: np.ndarray,
    fps: float,
    latency_ms: float,
    object_count: int,
) -> np.ndarray:
    """
    Draw a client-side heads-up display with receive FPS,
    network latency, and object count from server metadata.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.7
    color = (255, 255, 255)

    lines = [
        f"FPS: {fps:.1f}",
        f"Latency: {latency_ms:.1f} ms",
        f"Objects: {object_count}",
    ]

    # Semi-transparent panel
    padding = 12
    line_height = 30
    panel_h = padding * 2 + line_height * len(lines)
    panel_w = 240

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    for idx, text in enumerate(lines):
        y = 10 + padding + line_height * (idx + 1) - 6
        cv2.putText(frame, text, (20, y), font, scale, color, 2, cv2.LINE_AA)

    return frame


# ── Standalone entry point ────────────────────────────────────

def main() -> None:
    """Run the stream client as a standalone application."""
    parser = argparse.ArgumentParser(
        description="UDP stream client — receives and displays streamed video",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0",
                        help="Address to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=9999,
                        help="UDP port to listen on (default: 9999)")
    args = parser.parse_args()

    receiver = FrameReceiver(host=args.host, port=args.port)

    # EMA FPS counter for client-side receive rate
    fps = 0.0
    alpha = 0.1
    last_time = time.time()

    print("[client] Waiting for stream... (press 'q' to quit)\n")

    try:
        while True:
            frame, header = receiver.receive_frame()

            if frame is None:
                # Timeout — no data received, keep waiting
                continue

            # Calculate receive FPS
            now = time.time()
            dt = now - last_time
            if dt > 0:
                instant_fps = 1.0 / dt
                fps = (1 - alpha) * fps + alpha * instant_fps if fps > 0 else instant_fps
            last_time = now

            # Calculate network latency
            latency_ms = (now - header.timestamp) * 1000.0

            # Draw client HUD
            frame = _draw_client_hud(frame, fps, latency_ms, header.object_count)

            # Display
            cv2.imshow("Vyorius — Stream Client", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("[client] Quit requested.")
                break

    except KeyboardInterrupt:
        print("\n[client] Interrupted by user.")

    finally:
        receiver.close()
        cv2.destroyAllWindows()
        print("[client] Done.")


if __name__ == "__main__":
    main()
