"""
Smoothed FPS counter using exponential moving average.

Design decision: Raw 1/Δt is noisy — a single slow frame makes the
counter jump around.  EMA with α = 0.1 gives a stable readout that
converges in ~10 frames while still reacting to sustained changes.
"""

import time


class FPSCounter:
    """Exponential-moving-average FPS counter."""

    def __init__(self, smoothing: float = 0.1):
        """
        Args:
            smoothing: EMA weight for new samples (lower = smoother).
        """
        self._alpha = smoothing
        self._last_time: float | None = None
        self._fps: float = 0.0

    def tick(self) -> None:
        """Call once at the **start** of every frame."""
        now = time.perf_counter()
        if self._last_time is not None:
            dt = now - self._last_time
            instantaneous = 1.0 / max(dt, 1e-9)
            # First sample bootstraps the average
            if self._fps == 0.0:
                self._fps = instantaneous
            else:
                self._fps = (1 - self._alpha) * self._fps + self._alpha * instantaneous
        self._last_time = now

    def get_fps(self) -> float:
        """Return the current smoothed FPS value."""
        return self._fps
