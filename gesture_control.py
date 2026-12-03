"""
Gesture control with shoulder check.

Uses MediaPipe Hands to detect open palm (privacy mode) or closed fist
(start recording), and MediaPipe Pose to verify the hand is above the
shoulders.  A gesture must be held for GESTURE_HOLD_SEC to trigger,
preventing accidental activation from normal hand movement.
"""


from __future__ import annotations
import time
import cv2
import mediapipe as mp
import numpy as np
import config


class GestureController:
    """
    Detect gestures and return the current camera mode.

    Modes
    -----
    "normal"   — default, motion triggers recording
    "privacy"  — recording paused (open palm; hold again to turn off)
    "force_record" — always recording (fist; hold again to turn off)
    """

    _OPEN_PALM_FINGERS = [True, True, True, True, True]   # all extended
    _CLOSED_FIST_FINGERS = [False, False, False, False, False]  # none extended

    def __init__(self):
        self._mp_hands = mp.solutions.hands
        self._mp_pose = mp.solutions.pose

        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=config.GESTURE_CONFIDENCE,
            min_tracking_confidence=0.5,
        )
        self._pose = self._mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,  # lightest model for Pi
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self._frame_count = 0
        self._current_mode = "normal"

        # Gesture hold tracking
        self._pending_gesture: str | None = None
        self._pending_since: float = 0.0
        # Gesture that last switched the mode; ignored until the hand changes it
        self._await_release: str | None = None

    @property
    def mode(self) -> str:
        return self._current_mode

    # ------------------------------------------------------------------
    # Finger state helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _fingers_extended(hand_landmarks, handedness_label: str) -> list[bool]:
        """Return [thumb, index, middle, ring, pinky] extended booleans."""
        lm = hand_landmarks.landmark
        tips = [4, 8, 12, 16, 20]
        pips = [3, 6, 10, 14, 18]

        extended = []
        # Thumb: compare x (flipped for left hand)
        if handedness_label == "Right":
            extended.append(lm[tips[0]].x < lm[pips[0]].x)
        else:
            extended.append(lm[tips[0]].x > lm[pips[0]].x)

        # Other fingers: tip above pip in y (smaller y = higher)
        for i in range(1, 5):
            extended.append(lm[tips[i]].y < lm[pips[i]].y)

        return extended

    # ------------------------------------------------------------------
    # Shoulder check
    # ------------------------------------------------------------------
    def _hand_above_shoulders(
        self, hand_landmarks, pose_results, frame_h: int
    ) -> bool:
        """Return True if the detected hand's wrist is above the shoulders."""
        if not pose_results.pose_landmarks:
            return False

        pose_lm = pose_results.pose_landmarks.landmark
        left_shoulder_y = pose_lm[self._mp_pose.PoseLandmark.LEFT_SHOULDER].y
        right_shoulder_y = pose_lm[self._mp_pose.PoseLandmark.RIGHT_SHOULDER].y
        shoulder_y = min(left_shoulder_y, right_shoulder_y)  # highest shoulder

        wrist_y = hand_landmarks.landmark[0].y  # wrist landmark
        return wrist_y < shoulder_y  # smaller y = higher in frame

    # ------------------------------------------------------------------
    # Main update
    # ------------------------------------------------------------------
    def update(self, frame: np.ndarray) -> str:
        """
        Process one frame.  Returns the current mode string.
        Only runs ML every Nth frame to save CPU.
        """
        self._frame_count += 1
        if self._frame_count % config.GESTURE_PROCESS_EVERY_N != 0:
            return self._current_mode

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape

        hand_results = self._hands.process(rgb)

        detected_gesture: str | None = None

        if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
            # Pose is only needed for the shoulder check, so skip it
            # (the costlier model) on the many frames with no hand.
            pose_results = self._pose.process(rgb)
            hand_lm = hand_results.multi_hand_landmarks[0]
            handedness = hand_results.multi_handedness[0].classification[0].label

            # Shoulder check
            if not self._hand_above_shoulders(hand_lm, pose_results, h):
                detected_gesture = None
            else:
                fingers = self._fingers_extended(hand_lm, handedness)
                if fingers == self._OPEN_PALM_FINGERS:
                    detected_gesture = "privacy"
                elif fingers == self._CLOSED_FIST_FINGERS:
                    detected_gesture = "force_record"

        return self._apply_gesture(detected_gesture, time.monotonic())

    def _apply_gesture(self, detected_gesture: str | None, now: float) -> str:
        """
        Turn a per-frame gesture reading into a mode change.

        Each gesture is a toggle: hold it for GESTURE_HOLD_SEC to turn its
        mode on, hold the same gesture again to go back to "normal".
        Holding the other gesture switches straight to that mode.
        After a switch, that gesture must be dropped (or changed) before it
        counts again, so one long hold never flips the mode twice.
        """
        if detected_gesture != self._await_release:
            self._await_release = None  # hand dropped or changed the gesture
        if detected_gesture is None:
            self._pending_gesture = None
            return self._current_mode
        if self._await_release:
            return self._current_mode

        if detected_gesture != self._pending_gesture:
            self._pending_gesture = detected_gesture
            self._pending_since = now
        elif now - self._pending_since >= config.GESTURE_HOLD_SEC:
            if self._current_mode == detected_gesture:
                self._current_mode = "normal"
            else:
                self._current_mode = detected_gesture
            print(f"[gesture] Mode -> {self._current_mode}")
            self._pending_gesture = None
            self._await_release = detected_gesture

        return self._current_mode

    def pause(self):
        """
        Called when the loop skips gesture checks (empty scene).  Forget any
        half-held gesture so a hold can't "complete" across the gap.
        """
        self._pending_gesture = None

    def close(self):
        self._hands.close()
        self._pose.close()
