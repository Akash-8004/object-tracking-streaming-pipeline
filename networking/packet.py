"""
UDP packet protocol — shared between server and client.

Design decision: Both server and client import this module for
header packing/unpacking and frame fragmentation.  This ensures
the binary protocol is defined in exactly one place — if the
header format changes, both sides update automatically, eliminating
protocol-mismatch bugs.

Packet layout (24-byte fixed header + variable payload):

    ┌────────────────────────────────────────────────────────────┐
    │ frame_id    (4B, uint32)  — monotonic frame counter       │
    │ timestamp   (8B, float64) — server-side time.time()       │
    │ total_chunks(2B, uint16)  — how many chunks in this frame │
    │ chunk_idx   (2B, uint16)  — zero-based index of this chunk│
    │ total_size  (4B, uint32)  — full JPEG payload byte count  │
    │ object_count(2B, uint16)  — tracked objects (for HUD)     │
    │ reserved    (2B, uint16)  — future use (e.g. stream ID)   │
    ├────────────────────────────────────────────────────────────┤
    │ payload     (up to CHUNK_SIZE bytes of JPEG data)         │
    └────────────────────────────────────────────────────────────┘

Why application-level fragmentation?
    UDP's theoretical max datagram is ~65 KB, but routers fragment
    anything above ~1400 bytes (MTU).  Network-level fragmentation
    is unreliable: if ANY fragment is lost, the entire datagram is
    silently dropped.  By fragmenting ourselves at 1400 bytes, each
    chunk is a self-contained UDP datagram that either arrives
    whole or not at all — giving us fine-grained loss control.
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from typing import List

# ── Protocol constants ────────────────────────────────────────

# struct format: network byte order (!)
#   I  = frame_id      (uint32, 4B)
#   d  = timestamp      (float64, 8B)
#   H  = total_chunks   (uint16, 2B)
#   H  = chunk_idx      (uint16, 2B)
#   I  = total_size     (uint32, 4B)
#   H  = object_count   (uint16, 2B)
#   H  = reserved       (uint16, 2B)
# Total = 4 + 8 + 2 + 2 + 4 + 2 + 2 = 24 bytes
HEADER_FORMAT = "!IdHHIHH"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 24

# Default payload size per chunk — fits within typical Ethernet MTU
# (1500 bytes MTU − 20 IP header − 8 UDP header − 24 our header = 1448)
DEFAULT_CHUNK_SIZE = 1400


# ── Data structures ───────────────────────────────────────────

@dataclass
class PacketHeader:
    """Parsed representation of a 24-byte packet header."""
    frame_id: int
    timestamp: float
    total_chunks: int
    chunk_idx: int
    total_size: int
    object_count: int
    reserved: int = 0


# ── Pack / Unpack ─────────────────────────────────────────────

def pack_header(header: PacketHeader) -> bytes:
    """Serialize a PacketHeader into 24 bytes (network byte order)."""
    return struct.pack(
        HEADER_FORMAT,
        header.frame_id,
        header.timestamp,
        header.total_chunks,
        header.chunk_idx,
        header.total_size,
        header.object_count,
        header.reserved,
    )


def unpack_header(data: bytes) -> PacketHeader:
    """
    Deserialize the first 24 bytes into a PacketHeader.

    Raises:
        struct.error: if data is shorter than HEADER_SIZE.
    """
    fields = struct.unpack(HEADER_FORMAT, data[:HEADER_SIZE])
    return PacketHeader(
        frame_id=fields[0],
        timestamp=fields[1],
        total_chunks=fields[2],
        chunk_idx=fields[3],
        total_size=fields[4],
        object_count=fields[5],
        reserved=fields[6],
    )


# ── Fragmentation ─────────────────────────────────────────────

def fragment_frame(
    jpeg_data: bytes,
    frame_id: int,
    timestamp: float,
    object_count: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> List[bytes]:
    """
    Split a JPEG-encoded frame into MTU-safe UDP packets.

    Each returned bytes object is a complete packet:
    24-byte header + up to ``chunk_size`` bytes of JPEG payload.

    Args:
        jpeg_data:    Raw JPEG bytes from cv2.imencode.
        frame_id:     Monotonic frame counter.
        timestamp:    Server-side capture time (time.time()).
        object_count: Number of tracked objects (metadata for client).
        chunk_size:   Max payload bytes per packet.

    Returns:
        List of ready-to-send byte strings.
    """
    total_size = len(jpeg_data)
    # Calculate number of chunks (ceiling division)
    total_chunks = (total_size + chunk_size - 1) // chunk_size

    packets: List[bytes] = []
    for idx in range(total_chunks):
        start = idx * chunk_size
        end = min(start + chunk_size, total_size)
        payload = jpeg_data[start:end]

        header = PacketHeader(
            frame_id=frame_id,
            timestamp=timestamp,
            total_chunks=total_chunks,
            chunk_idx=idx,
            total_size=total_size,
            object_count=object_count,
        )
        packets.append(pack_header(header) + payload)

    return packets
