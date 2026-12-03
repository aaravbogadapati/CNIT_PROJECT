"""
Video recorder with automatic storage management.

Saves motion-triggered clips as individual files with timestamps.
Monitors disk usage and deletes the oldest clips when the limit
is reached, so the disk never fills up.
"""


from __future__ import annotations
import json
import os
import shutil
import time
import glob
import threading
from datetime import datetime
import cv2
import numpy as np
import config
import event_log


def clip_files() -> list[str]:
    """All saved clip files (normal and force-record), any order."""
    files = []
    for prefix in config.CLIP_PREFIXES:
        files += glob.glob(os.path.join(config.RECORDINGS_DIR, f"{prefix}*{config.VIDEO_EXT}"))
    return files


class ClipRecorder:
    """Write frames to a timestamped video file."""

    def __init__(self, frame_size: tuple[int, int], fps: float):
        self._frame_size = frame_size
        self._fps = fps
        self._writer: cv2.VideoWriter | None = None
        self._current_path: str | None = None

    @property
    def is_recording(self) -> bool:
        return self._writer is not None

    @property
    def current_path(self) -> str | None:
        return self._current_path

    def start(self, kind: str = "clip") -> str:
        """
        Start a new clip. Returns the file path.
        *kind* becomes the filename prefix: "clip" or "force_record".
        """
        os.makedirs(config.RECORDINGS_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = os.path.join(config.RECORDINGS_DIR, f"{kind}_{ts}{config.VIDEO_EXT}")
        n = 2
        while os.path.exists(path):  # two clips in the same second (rollover)
            path = os.path.join(config.RECORDINGS_DIR, f"{kind}_{ts}_{n}{config.VIDEO_EXT}")
            n += 1
        fourcc = cv2.VideoWriter_fourcc(*config.VIDEO_CODEC)
        self._writer = cv2.VideoWriter(path, fourcc, self._fps, self._frame_size)
        self._current_path = path
        return path

    def write(self, frame: np.ndarray):
        """Write one frame (must already be face-blurred)."""
        if self._writer is not None:
            self._writer.write(frame)

    def stop(self) -> str | None:
        """Finalize and close the current clip. Returns its path (None if discarded)."""
        saved = None
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            # Remove empty files (< 1 KB = basically nothing)
            if self._current_path and os.path.exists(self._current_path):
                if os.path.getsize(self._current_path) < 1024:
                    os.remove(self._current_path)
                else:
                    saved = self._current_path
            self._current_path = None
        return saved


class StorageManager:
    """
    Runs in a background thread and deletes the oldest clips
    when total usage exceeds MAX_DISK_USAGE_MB.
    """

    def __init__(self):
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _loop(self):
        while not self._stop_event.is_set():
            self._cleanup()
            self._stop_event.wait(config.DISK_CHECK_INTERVAL_SEC)

    @staticmethod
    def _cleanup():
        """
        Delete the oldest clips while either
          - clips use more than MAX_DISK_USAGE_MB, or
          - the disk has less than MIN_FREE_DISK_MB free (proposal threat #5).
        The newest KEEP_NEWEST_CLIPS are never deleted, so a disk filled by
        something else can't wipe out all the footage.
        """
        os.makedirs(config.RECORDINGS_DIR, exist_ok=True)  # fresh install: folder may not exist yet
        files = sorted(clip_files(), key=os.path.getmtime)
        total_mb = sum(os.path.getsize(f) for f in files) / (1024 * 1024)
        deletable = files[:-config.KEEP_NEWEST_CLIPS] if config.KEEP_NEWEST_CLIPS else files

        def free_mb() -> float:
            return shutil.disk_usage(config.RECORDINGS_DIR).free / (1024 * 1024)

        while deletable:
            if total_mb > config.MAX_DISK_USAGE_MB:
                reason = "storage limit"
            elif free_mb() < config.MIN_FREE_DISK_MB:
                reason = "disk almost full"
            else:
                break
            oldest = deletable.pop(0)
            size_mb = os.path.getsize(oldest) / (1024 * 1024)
            try:
                os.remove(oldest)
                summary = os.path.splitext(oldest)[0] + ".json"
                if os.path.exists(summary):
                    os.remove(summary)
                total_mb -= size_mb
                print(f"[storage] Deleted {os.path.basename(oldest)} ({size_mb:.1f} MB, {reason})")
                event_log.log("storage_cleanup", file=os.path.basename(oldest), reason=reason)
            except OSError as e:
                print(f"[storage] Could not delete {oldest}: {e}")

        if not deletable and free_mb() < config.MIN_FREE_DISK_MB:
            print(f"[storage] WARNING: under {config.MIN_FREE_DISK_MB} MB free and only the "
                  f"newest {config.KEEP_NEWEST_CLIPS} clips are left. Free up disk space.")

    @staticmethod
    def clips_version() -> str:
        """'<clips>:<summaries>' — a cheap fingerprint of the recordings folder."""
        if not os.path.isdir(config.RECORDINGS_DIR):
            return "0:0"
        clips = summaries = 0
        with os.scandir(config.RECORDINGS_DIR) as it:
            for e in it:
                if e.name.startswith(config.CLIP_PREFIXES):
                    if e.name.endswith(config.VIDEO_EXT):
                        clips += 1
                    elif e.name.endswith(".json"):
                        summaries += 1
        return f"{clips}:{summaries}"

    @staticmethod
    def list_clips() -> list[dict]:
        """Return clip metadata sorted newest-first (for the web viewer)."""
        files = sorted(clip_files(), key=os.path.getmtime, reverse=True)
        clips = []
        for f in files:
            name = os.path.basename(f)
            size_mb = os.path.getsize(f) / (1024 * 1024)
            mtime = datetime.fromtimestamp(os.path.getmtime(f))
            info = None
            summary_file = os.path.splitext(f)[0] + ".json"
            if os.path.exists(summary_file):
                try:
                    with open(summary_file) as sf:
                        info = json.load(sf)
                except (OSError, ValueError):
                    info = None
            clips.append({
                "name": name,
                "size_mb": round(size_mb, 2),
                "date": mtime.strftime("%Y-%m-%d %H:%M:%S"),
                "path": f,
                "info": info,  # None while still being analyzed
                "forced": name.startswith("force_record_"),
            })
        return clips
