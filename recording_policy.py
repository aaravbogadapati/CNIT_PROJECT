"""
Decides, frame by frame, what kind of clip (if any) should be recording.

Rules
-----
- privacy mode       -> never record
- force_record mode  -> always record, into a "force_record_*" clip
- normal mode        -> motion starts a "clip_*" recording; it keeps going
                        while there is motion OR a person is still in view,
                        and stops MOTION_COOLDOWN_SEC after both are gone.
                        So someone sitting still produces one long clip,
                        not dozens of short ones.
- Orange wristbands (proposal §1): activity is ignored only when EVERY
  person in view has a confirmed band ("exempt").  While a new person is
  still being checked ("band_pending"), the start of a clip waits up to
  BAND_DECISION_MAX_SEC; the pre-buffer is longer than that, so the clip
  still includes the moment they walked in.
- Clips longer than MAX_CLIP_MINUTES are rolled over into a new file so
  no single file grows forever.

Kept free of camera / ML code so it can be unit-tested.
"""

from __future__ import annotations

import config

CLIP = "clip"
FORCE = "force_record"


class RecordingPolicy:
    def __init__(self):
        self._last_activity = float("-inf")
        self._pending_since: float | None = None

    def decide(
        self,
        now: float,
        mode: str,
        motion: bool,
        person_in_view: bool,
        exempt: bool,
        recording_kind: str | None,
        band_pending: bool = False,
    ) -> str | None:
        """Return the clip kind that should be recording now, or None."""
        if mode == "privacy":
            self._pending_since = None
            return None
        if mode == "force_record":
            self._pending_since = None
            return FORCE

        # A person alone doesn't START a clip (avoids recording a poster
        # forever), but keeps an existing one going.
        activity = motion or (person_in_view and recording_kind == CLIP)

        if exempt:
            activity = False
        elif activity and band_pending and recording_kind is None:
            # Wait briefly for the band verdict before starting a clip.
            if self._pending_since is None:
                self._pending_since = now
            if now - self._pending_since < config.BAND_DECISION_MAX_SEC:
                activity = False

        if not band_pending or recording_kind is not None:
            self._pending_since = None
        if activity:
            self._last_activity = now

        if now - self._last_activity < config.MOTION_COOLDOWN_SEC:
            return CLIP
        return None

    @staticmethod
    def needs_rollover(now: float, clip_started: float) -> bool:
        return now - clip_started >= config.MAX_CLIP_MINUTES * 60
