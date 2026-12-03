"""
Person tracking with a per-person orange-wristband verdict.

Proposal rule: the camera stops recording ONLY when every person in view
wears a band.  A person with a band next to a person without one is
still recorded, and so is a person without a band on their own.

How it works
------------
1. Every PERSON_CHECK_EVERY_N frames, an on-device EfficientDet-Lite model
   finds every person (box per person).
2. Boxes are matched to the people seen last time by overlap (IoU), so
   each person keeps an ID while they move — this is the "tracking".
3. Each person's crop is checked for a band (wristband_detector.py). The
   last BAND_HISTORY answers are kept per person, and a person only
   counts as "has band" after BAND_CONFIRM positive checks. One lucky
   orange pixel can't exempt anyone, and a new person starts as
   "no band" until proven otherwise.

Nothing here is saved to disk.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np

import config
from clip_analyzer import _ensure_model
from wristband_detector import WristbandChecker


@dataclass
class Track:
    id: int
    box: tuple[int, int, int, int]
    misses: int = 0
    since_band_check: int = 0
    band_checks: deque = field(default_factory=lambda: deque(maxlen=config.BAND_HISTORY))

    @property
    def has_band(self) -> bool:
        return sum(self.band_checks) >= config.BAND_CONFIRM

    @property
    def decided(self) -> bool:
        """Enough checks to trust has_band either way."""
        return self.has_band or len(self.band_checks) >= config.BAND_CONFIRM


def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0


class PersonTracker:
    def __init__(self, check_bands: bool = True):
        options = mp.tasks.vision.ObjectDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=_ensure_model()),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            score_threshold=config.PERSON_SCORE_THRESHOLD,
            category_allowlist=["person"],
            max_results=10,
        )
        self._detector = mp.tasks.vision.ObjectDetector.create_from_options(options)
        self._bands = WristbandChecker() if check_bands else None
        self._tracks: list[Track] = []
        self._next_id = 1
        self._frame_count = 0

    # ------------------------------------------------------------------
    @property
    def active(self) -> bool:
        """Anyone being tracked right now?"""
        return bool(self._tracks)

    def update(self, frame: np.ndarray) -> None:
        """Call every frame; the models only run every PERSON_CHECK_EVERY_N."""
        self._frame_count += 1
        if self._frame_count % config.PERSON_CHECK_EVERY_N != 0:
            return
        boxes = self._detect(frame)
        self._match(boxes)
        if self._bands:
            hsv = None  # converted only if someone actually needs a check
            for t in self.visible:
                # Settled people are re-checked every BAND_RECHECK_EVERY
                # updates instead of every update (pose per person is the
                # costliest step).  Unsettled people are checked every time.
                t.since_band_check += 1
                if t.decided and t.since_band_check < config.BAND_RECHECK_EVERY:
                    continue
                t.since_band_check = 0
                if hsv is None:
                    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                t.band_checks.append(self._bands.has_band(frame, hsv, t.box))

    def reset(self) -> None:
        """Forget everyone (e.g. after privacy mode, when we weren't looking)."""
        self._tracks = []

    # ------------------------------------------------------------------
    @property
    def visible(self) -> list[Track]:
        return [t for t in self._tracks if t.misses == 0]

    @property
    def count(self) -> int:
        return len(self.visible)

    @property
    def with_band(self) -> int:
        return sum(1 for t in self.visible if t.has_band)

    @property
    def all_banded(self) -> bool:
        """True only if at least one person is in view and EVERY one has a band."""
        people = self.visible
        return bool(people) and all(t.has_band for t in people)

    @property
    def undecided(self) -> bool:
        """Someone in view hasn't been checked enough times yet."""
        return self._bands is not None and any(not t.decided for t in self.visible)

    # ------------------------------------------------------------------
    def _detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        boxes = []
        for det in result.detections:
            b = det.bounding_box
            # pad 10% so wrists at the edge of the box are inside the crop
            px, py = int(b.width * 0.1), int(b.height * 0.1)
            boxes.append((max(0, b.origin_x - px), max(0, b.origin_y - py),
                          min(w, b.origin_x + b.width + px), min(h, b.origin_y + b.height + py)))
        return boxes

    def _match(self, boxes: list[tuple[int, int, int, int]]) -> None:
        """Greedy IoU matching of new boxes to existing tracks."""
        unmatched = list(range(len(boxes)))
        for t in self._tracks:
            best, best_iou = None, config.TRACK_MIN_IOU
            for i in unmatched:
                score = _iou(t.box, boxes[i])
                if score > best_iou:
                    best, best_iou = i, score
            if best is None:
                t.misses += 1
            else:
                t.box, t.misses = boxes[best], 0
                unmatched.remove(best)
        for i in unmatched:
            self._tracks.append(Track(id=self._next_id, box=boxes[i]))
            self._next_id += 1
        self._tracks = [t for t in self._tracks if t.misses <= config.TRACK_MAX_MISSES]

    def close(self):
        self._detector.close()
        if self._bands:
            self._bands.close()
