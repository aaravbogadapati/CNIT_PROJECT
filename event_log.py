"""
Event log — the only data besides the clips that the camera keeps.

Proposal §2: "I also collect times, gesture events, and whether an orange
band was seen. I will not save hand or body landmark points."

Each line of logs/events.jsonl is one JSON object, e.g.
  {"time": "2026-12-02T18:20:01", "event": "mode_change", "mode": "privacy"}
  {"time": "...", "event": "bands", "people": 2, "with_band": 1, "exempt": false}

Only counts, modes, file names and times are written — never landmarks,
boxes or images.  The file rolls over at EVENT_LOG_MAX_MB.
"""

from __future__ import annotations

import json
import os
import threading
from collections import deque
from datetime import datetime

import config

_lock = threading.Lock()


def log(event: str, **fields) -> None:
    entry = {"time": datetime.now().isoformat(timespec="seconds"), "event": event, **fields}
    line = json.dumps(entry)
    with _lock:
        os.makedirs(os.path.dirname(config.EVENT_LOG_FILE), exist_ok=True)
        path = config.EVENT_LOG_FILE
        if os.path.exists(path) and os.path.getsize(path) > config.EVENT_LOG_MAX_MB * 1024 * 1024:
            os.replace(path, path + ".1")  # keep one old file
        with open(path, "a") as f:
            f.write(line + "\n")


def recent(n: int = 20) -> list[dict]:
    """Newest-first list of the last *n* events (for the web viewer)."""
    path = config.EVENT_LOG_FILE
    if not os.path.exists(path):
        return []
    with _lock, open(path) as f:
        lines = deque(f, maxlen=n)
    out = []
    for line in reversed(lines):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out
