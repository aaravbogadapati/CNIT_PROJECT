"""
Clip analyzer — describes what the camera saw in each saved clip.

After a clip is finished, a background thread samples a couple of
frames per second, runs MediaPipe's EfficientDet-Lite object detector
on them (entirely on this computer), and writes a small JSON file next
to the clip, e.g.  clip_2026-12-02_18-01-11.json :

    {
      "summary": "1 person, 1 chair, 1 cell phone",
      "duration_sec": 9.4,
      "objects": [
        {"label": "person", "max_count": 1, "first_sec": 0.0, "last_sec": 8.5},
        ...
      ]
    }

The web viewer shows the summary under each clip.
"""

from __future__ import annotations

import hashlib
import json
import os
import glob
import queue
import threading
import urllib.request

import cv2
import mediapipe as mp

import config

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/object_detector/"
    "efficientdet_lite0/float32/latest/efficientdet_lite0.tflite"
)

# Irregular plurals for nicer summaries ("2 people", not "2 persons")
_PLURALS = {"person": "people", "mouse": "mice", "knife": "knives", "skis": "skis",
            "scissors": "scissors", "sheep": "sheep"}


def sidecar_path(clip_path: str) -> str:
    """clip_x.mp4 -> clip_x.json"""
    return os.path.splitext(clip_path)[0] + ".json"


def _plural(label: str, n: int) -> str:
    if n == 1:
        return label
    if label in _PLURALS:
        return _PLURALS[label]
    if label.endswith(("s", "x", "ch", "sh")):
        return label + "es"
    return label + "s"


def _fmt_time(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60}:{sec % 60:02d}"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_verified: set[str] = set()


def _ensure_model() -> str:
    """
    Download the detector model once (~13 MB) into models/, and refuse to
    use it if its SHA-256 doesn't match the pinned value in config.py
    (proposal threat #4: a tampered model file).
    """
    path = config.OBJECT_MODEL_PATH
    name = os.path.basename(path)
    expected = config.MODEL_SHA256.get(name)

    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"[model] Downloading {name} (one-time) ...")
        tmp = path + ".part"
        urllib.request.urlretrieve(_MODEL_URL, tmp)
        if expected and _sha256(tmp) != expected:
            os.remove(tmp)
            raise RuntimeError(f"Downloaded {name} does not match its pinned SHA-256; not using it.")
        os.replace(tmp, path)

    if path not in _verified:
        actual = _sha256(path)
        if expected and actual != expected:
            raise RuntimeError(
                f"{path} has been modified (SHA-256 {actual[:12]}..., expected {expected[:12]}...). "
                "Delete it to re-download, or update MODEL_SHA256 in config.py if you replaced it on purpose."
            )
        _verified.add(path)
        print(f"[model] {name} verified (sha256 {actual[:12]}...)")
    return path


class ClipAnalyzer:
    """Queue clips for analysis; a single background thread processes them."""

    def __init__(self):
        options = mp.tasks.vision.ObjectDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=_ensure_model()),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            score_threshold=config.OBJECT_SCORE_THRESHOLD,
            max_results=20,
        )
        self._detector = mp.tasks.vision.ObjectDetector.create_from_options(options)
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Background worker
    # ------------------------------------------------------------------
    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        # Catch up on clips that were never analyzed (e.g. app was killed)
        from recorder import clip_files
        for path in sorted(clip_files()):
            if not os.path.exists(sidecar_path(path)):
                self.submit(path)

    def submit(self, clip_path: str):
        self._queue.put(clip_path)

    def stop(self, timeout: float = 30.0):
        """Finish any queued clips (up to *timeout* seconds), then stop."""
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout=timeout)
        self._detector.close()

    def _loop(self):
        while True:
            path = self._queue.get()
            if path is None:
                break
            try:
                info = self.analyze(path)
                print(f"[analyze] {os.path.basename(path)}: {info['summary']}")
            except Exception as e:  # never let one bad clip kill the thread
                print(f"[analyze] Failed on {os.path.basename(path)}: {e}")

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------
    def analyze(self, clip_path: str) -> dict:
        """Analyze one clip file and write its JSON sidecar. Returns the data."""
        cap = cv2.VideoCapture(clip_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or config.FPS
        step = max(1, int(round(fps / config.ANALYZE_SAMPLES_PER_SEC)))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total:  # long clips: spread at most ANALYZE_MAX_SAMPLES over the whole clip
            step = max(step, -(-total // config.ANALYZE_MAX_SAMPLES))

        seen: dict[str, dict] = {}
        idx = 0
        while True:
            # grab() advances without converting the frame to an image;
            # only the sampled frames are retrieve()d.
            if not cap.grab():
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                t = idx / fps
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = self._detector.detect(image)

                counts: dict[str, int] = {}
                for det in result.detections:
                    label = det.categories[0].category_name
                    counts[label] = counts.get(label, 0) + 1
                for label, n in counts.items():
                    entry = seen.setdefault(label, {"label": label, "max_count": 0,
                                                    "first_sec": t, "last_sec": t})
                    entry["max_count"] = max(entry["max_count"], n)
                    entry["last_sec"] = t
            idx += 1
        cap.release()

        duration = idx / fps if fps else 0.0
        objects = sorted(seen.values(), key=lambda o: (o["label"] != "person", o["first_sec"]))
        if objects:
            summary = ", ".join(f"{o['max_count']} {_plural(o['label'], o['max_count'])}"
                                for o in objects)
        else:
            summary = "Motion only — nothing recognizable"

        info = {
            "summary": summary,
            "duration_sec": round(duration, 1),
            "objects": [
                {**o, "first_sec": round(o["first_sec"], 1), "last_sec": round(o["last_sec"], 1),
                 "when": f"{_fmt_time(o['first_sec'])}–{_fmt_time(o['last_sec'])}"}
                for o in objects
            ],
        }
        with open(sidecar_path(clip_path), "w") as f:
            json.dump(info, f, indent=2)
        return info
