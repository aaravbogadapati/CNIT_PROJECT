"""
Camera capture and motion detection.

Uses OpenCV's MOG2 background subtractor to detect motion while
ignoring gradual lighting changes and shadows.  Keeps a rolling
pre-buffer so recordings include the seconds just before motion started.
"""


from __future__ import annotations
import time
from collections import deque
import cv2
import numpy as np
import config


class MotionDetector:
    """Background-subtraction motion detector with shadow rejection."""

    def __init__(self):
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=config.MOTION_THRESHOLD,
            detectShadows=True,
        )
        # Morphological kernel to remove noise
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, frame: np.ndarray) -> tuple[bool, np.ndarray]:
        """
        Returns (motion_detected, debug_mask).
        Shadows are marked as 127 by MOG2 — we threshold them out.
        """
        # Work on a downscaled copy: 4x fewer pixels, same decision.
        scale = config.MOTION_DOWNSCALE
        if scale != 1.0:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        min_area = config.MOTION_MIN_AREA * scale * scale  # area is set in full-size pixels
        mask = self.bg_sub.apply(frame)

        # Ignore shadows (value 127): keep only definite foreground (255)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)

        # Clean up noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel, iterations=2)
        mask = cv2.dilate(mask, self._kernel, iterations=2)

        # Find contours and check area
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) >= min_area:
                return True, mask

        return False, mask


class CameraCapture:
    """
    Opens a USB webcam and reads frames in a loop.
    Provides a rolling pre-buffer of recent frames.
    """

    def __init__(self, device: int = config.CAMERA_INDEX):
        self.cap = cv2.VideoCapture(device)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera at index {device}")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.FPS)

        self.actual_fps = self.cap.get(cv2.CAP_PROP_FPS) or config.FPS
        buffer_size = int(config.PRE_BUFFER_SEC * self.actual_fps)
        self.pre_buffer: deque[np.ndarray] = deque(maxlen=max(buffer_size, 1))

    @property
    def frame_size(self) -> tuple[int, int]:
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    def read(self) -> np.ndarray | None:
        """Read one frame; returns None on failure."""
        ok, frame = self.cap.read()
        return frame if ok else None

    def push_to_buffer(self, frame: np.ndarray):
        """Add a frame to the rolling pre-motion buffer."""
        self.pre_buffer.append(frame)  # cap.read() gives a new array each time

    def drain_buffer(self) -> list[np.ndarray]:
        """Pop all buffered frames (call when recording starts)."""
        frames = list(self.pre_buffer)
        self.pre_buffer.clear()
        return frames

    def release(self):
        self.cap.release()
