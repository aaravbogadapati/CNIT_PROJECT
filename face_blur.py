"""
Face detection and blurring.

Every face is blurred BEFORE the frame is written to disk or sent
to the web viewer.  Uses MediaPipe Face Detection (short-range model)
which runs well on a Pi and handles multiple faces.
"""

import cv2
import mediapipe as mp
import numpy as np
import config


class FaceBlurrer:
    """Detect faces with MediaPipe and apply Gaussian blur to each one."""

    def __init__(self):
        self._mp_face = mp.solutions.face_detection
        self._detector = self._mp_face.FaceDetection(
            model_selection=0,  # 0 = short-range (< 2 m), lighter on Pi
            min_detection_confidence=config.FACE_CONFIDENCE,
        )
        self._frame_count = 0
        self._last_boxes: list[tuple[int, int, int, int]] = []

    def blur_faces(self, frame: np.ndarray, fresh: bool = False) -> np.ndarray:
        """
        Return a copy of *frame* with every detected face blurred.
        Runs the detector every Nth frame and reuses boxes in between
        so the CPU can keep up.

        fresh=True forces a detection on this frame.  Use it whenever the
        previous call was NOT the frame just before this one (pre-buffer
        frames, or after blurring was paused) — reused boxes from another
        moment could leave a face unblurred on disk.
        """
        self._frame_count += 1
        h, w, _ = frame.shape

        if fresh or self._frame_count % config.FACE_PROCESS_EVERY_N == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self._detector.process(rgb)
            self._last_boxes = []
            if results.detections:
                for det in results.detections:
                    box = det.location_data.relative_bounding_box
                    x1 = max(0, int(box.xmin * w))
                    y1 = max(0, int(box.ymin * h))
                    bw = int(box.width * w)
                    bh = int(box.height * h)
                    # Pad the box a little so hair / ears are covered
                    pad_x = int(bw * 0.15)
                    pad_y = int(bh * 0.15)
                    x1 = max(0, x1 - pad_x)
                    y1 = max(0, y1 - pad_y)
                    x2 = min(w, x1 + bw + 2 * pad_x)
                    y2 = min(h, y1 + bh + 2 * pad_y)
                    self._last_boxes.append((x1, y1, x2, y2))

        blurred = frame.copy()
        k = config.FACE_BLUR_STRENGTH
        for (x1, y1, x2, y2) in self._last_boxes:
            roi = blurred[y1:y2, x1:x2]
            if roi.size > 0:
                blurred[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 30)

        return blurred

    def close(self):
        self._detector.close()
