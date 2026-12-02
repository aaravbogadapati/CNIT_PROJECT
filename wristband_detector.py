"""
Orange wristband check for ONE person.

The person tracker (person_detector.py) finds every person in the frame
and calls this once per person, with that person's box.  We run
MediaPipe Pose on just that person's crop to find their wrists, then
look for orange (HSV) in a small square around each wrist.

Only a yes/no answer leaves this module.  Wrist / body landmark points
are never stored (proposal, section 2).
"""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np

import config


class WristbandChecker:
    def __init__(self):
        self._mp_pose = mp.solutions.pose
        # static_image_mode: each crop is a different person, so don't let
        # the model "track" from one crop into the next.
        self._pose = self._mp_pose.Pose(
            static_image_mode=True,
            model_complexity=0,  # lightest model (CPU budget, proposal §3)
            min_detection_confidence=0.5,
        )
        self._low = np.array(config.ORANGE_HSV_LOW, dtype=np.uint8)
        self._high = np.array(config.ORANGE_HSV_HIGH, dtype=np.uint8)

    def _orange_near(self, hsv: np.ndarray, x: int, y: int, size: int) -> bool:
        h, w = hsv.shape[:2]
        roi = hsv[max(0, y - size):min(h, y + size), max(0, x - size):min(w, x + size)]
        if roi.size == 0:
            return False
        mask = cv2.inRange(roi, self._low, self._high)
        return int(cv2.countNonZero(mask)) >= config.ORANGE_MIN_AREA

    def has_band(self, frame: np.ndarray, hsv: np.ndarray,
                 box: tuple[int, int, int, int]) -> bool:
        """
        True if the person inside *box* (x1, y1, x2, y2) has orange at a wrist.
        False if no band is seen OR their wrists can't be found — when in
        doubt, the person counts as "no band" and the camera keeps recording.
        """
        x1, y1, x2, y2 = box
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return False

        result = self._pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        if not result.pose_landmarks:
            return False

        ch, cw = crop.shape[:2]
        size = max(15, int(min(frame.shape[:2]) * 0.06))
        lm = result.pose_landmarks.landmark
        for idx in (self._mp_pose.PoseLandmark.LEFT_WRIST,
                    self._mp_pose.PoseLandmark.RIGHT_WRIST):
            p = lm[idx]
            if p.visibility < 0.3:
                continue
            # crop coordinates -> full-frame coordinates
            fx, fy = x1 + int(p.x * cw), y1 + int(p.y * ch)
            if self._orange_near(hsv, fx, fy, size):
                return True
        return False

    def close(self):
        self._pose.close()
