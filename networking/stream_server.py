"""
UDP frame streamer (server side).

Design decision: FrameStreamer is a lightweight class with a single
public method ``send_frame()``.  It does NOT own the CV pipeline —
``main.py`` calls it at the end of each frame loop after all
visualization is done.  This keeps the existing pipeline completely
untouched.

The streamer:
  1. JPEG-encodes the annotated frame
  2. Fragments it into MTU-safe chunks via ``packet.fragment_frame()``
  3. Fires each chunk over UDP (non-blocking, fire-and-forget)

If the client isn't running, ``sendto()`` silently drops packets —
no exceptions, no stalls.

Interaction with the system:
    - ``main.py`` creates one ``FrameStreamer`` at startup (if streaming
      is enabled in config).
    - Each processed frame is passed to ``send_frame()``.
    - ``close()`` is called in the ``finally`` block.
"""

from __future__ import annotations

import socket
import time

import cv2
import numpy as np

from networking.packet import DEFAULT_CHUNK_SIZE, fragment_frame


class FrameStreamer:
    """
    Encodes and streams annotated frames over UDP.

    Usage::

        streamer = FrameStreamer(host="127.0.0.1", port=9999)
        streamer.send_frame(frame, object_count=5)
        streamer.close()
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9999,
        jpeg_quality: int = 80,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ):
        """
        Args:
            host:         Target IP address (client must listen here).
            port:         Target UDP port.
            jpeg_quality: JPEG encoding quality (1–100). Lower = smaller
                          packets = faster, but more compression artefacts.
            chunk_size:   Max payload bytes per UDP packet.
        """
        self._host = host
        self._port = port
        self._jpeg_quality = jpeg_quality
        self._chunk_size = chunk_size
        self._frame_id: int = 0

        # Create a UDP socket (SOCK_DGRAM = UDP)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        # Set send buffer size to handle bursts
        try:
            self._socket.setsockopt(
                socket.SOL_SOCKET, socket.SO_SNDBUF, 2 * 1024 * 1024,  # 2 MB
            )
        except OSError:
            pass  # Non-critical — use OS default

        print(f"[streamer] Streaming to {host}:{port}  "
              f"(JPEG q={jpeg_quality}, chunk={chunk_size}B)")

    # ── Public API ────────────────────────────────────────────

    def send_frame(self, frame: np.ndarray, object_count: int = 0) -> None:
        """
        JPEG-encode and send a single annotated frame.

        This method is non-blocking: if the client isn't listening,
        packets are silently dropped (standard UDP behaviour).

        Args:
            frame:        BGR numpy array (the annotated frame).
            object_count: Number of tracked objects (sent as metadata).
        """
        # JPEG encode
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality]
        success, jpeg_buf = cv2.imencode(".jpg", frame, encode_params)
        if not success:
            return  # Skip this frame silently

        jpeg_data = jpeg_buf.tobytes()
        timestamp = time.time()

        # Fragment into MTU-safe packets
        packets = fragment_frame(
            jpeg_data=jpeg_data,
            frame_id=self._frame_id,
            timestamp=timestamp,
            object_count=object_count,
            chunk_size=self._chunk_size,
        )

        # Fire each chunk (UDP is fire-and-forget)
        for pkt in packets:
            try:
                self._socket.sendto(pkt, (self._host, self._port))
            except OSError:
                # Network unreachable, buffer full, etc. — skip silently
                break

        self._frame_id += 1

    def close(self) -> None:
        """Release the UDP socket."""
        self._socket.close()
        print("[streamer] Socket closed.")
