#!/usr/bin/env python3
"""
Security Camera — main entry point.

Wires together:
  - USB camera capture + motion detection (shadows ignored)
  - Face blurring (runs on every frame before it is saved or shown)
  - Gesture control (open palm = privacy, fist = force record; hand
    must be above the shoulders and held for 1 s)
  - Person tracking with a per-person orange wristband check: the camera
    stops recording only when EVERY person in view wears a band
  - Video clip recorder with auto-cleanup when the disk gets full
  - Event log (times, gesture events, band status — no landmarks)
  - Password-protected Flask web viewer

Usage:
    python3 main.py                 # start camera + web server
    python3 main.py --local-only    # web viewer on this computer only
    python3 main.py --no-gesture    # disable gesture control
    python3 main.py --no-wristband  # disable wristband exemption
    python3 main.py --port 8081     # use a different web port
    python3 main.py --stats         # print fps and time per stage
    python3 main.py --light         # low-power mode for slow computers
"""

import argparse
import os
import signal
import threading
import time
from collections import defaultdict
from contextlib import contextmanager

import cv2

import config
import event_log
from camera_core import CameraCapture, MotionDetector
from clip_analyzer import ClipAnalyzer
from face_blur import FaceBlurrer
from gesture_control import GestureController
from person_detector import PersonTracker
from recorder import ClipRecorder, StorageManager
from recording_policy import RecordingPolicy
from web_viewer import create_app


def parse_args():
    p = argparse.ArgumentParser(description="Motion-activated security camera")
    p.add_argument("--local-only", action="store_true",
                   help="Bind web viewer to 127.0.0.1 only")
    p.add_argument("--no-gesture", action="store_true",
                   help="Disable gesture control")
    p.add_argument("--no-wristband", action="store_true",
                   help="Disable orange wristband exemption")
    p.add_argument("--port", type=int, default=config.WEB_PORT,
                   help=f"Web viewer port (default {config.WEB_PORT})")
    p.add_argument("--stats", action="store_true",
                   help=f"Print fps and ms per stage every {config.STATS_INTERVAL_SEC} s")
    p.add_argument("--light", action="store_true",
                   help="Low-power mode: run gesture and person models half as often")
    p.add_argument("--show-preview", action="store_true",
                   help="Show a live OpenCV preview window (needs display)")
    return p.parse_args()


class StageTimer:
    """Measures how long each stage of the loop takes (proposal §3, CPU timing)."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._ms = defaultdict(float)
        self._frames = 0
        self._since = time.monotonic()

    @contextmanager
    def stage(self, name: str):
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        yield
        self._ms[name] += (time.perf_counter() - t0) * 1000

    def frame_done(self):
        if not self.enabled:
            return
        self._frames += 1
        elapsed = time.monotonic() - self._since
        if elapsed >= config.STATS_INTERVAL_SEC:
            n = max(self._frames, 1)
            parts = " | ".join(f"{k} {v / n:.1f}ms" for k, v in self._ms.items())
            print(f"[stats] {self._frames / elapsed:.1f} fps | per frame: {parts}")
            self._ms.clear()
            self._frames = 0
            self._since = time.monotonic()


def main():
    args = parse_args()
    if args.light:
        config.apply_low_power()

    # Shared state between camera loop and web viewer.
    # "frame" holds the latest face-blurred frame for the live feed.
    # "viewers" is kept up to date by the web viewer's live-feed stream.
    camera_state = {"mode": "normal", "recording": False, "frame": None,
                    "frame_id": 0, "viewers": 0, "people": 0, "with_band": 0}

    # --- Components ---
    print("[init] Opening camera...")
    cam = CameraCapture()
    motion = MotionDetector()
    face_blur = FaceBlurrer()
    gesture = GestureController() if not args.no_gesture else None
    people = PersonTracker(check_bands=not args.no_wristband)
    recorder = ClipRecorder(cam.frame_size, cam.actual_fps)
    storage = StorageManager()
    analyzer = ClipAnalyzer()
    policy = RecordingPolicy()
    timer = StageTimer(args.stats)

    print(f"[init] Camera opened: {cam.frame_size[0]}x{cam.frame_size[1]} @ {cam.actual_fps:.0f} fps")
    print(f"[init] Recordings dir: {config.RECORDINGS_DIR}")
    print(f"[init] Event log: {config.EVENT_LOG_FILE}")
    print(f"[init] Gesture control: {'ON' if gesture else 'OFF'}")
    if args.light or config.PI_LOW_POWER:
        print("[init] Low-power mode: ON")
    print(f"[init] Wristband exemption: {'OFF' if args.no_wristband else 'ON (every person checked)'}")
    if not os.path.exists(config.PASSWORD_FILE):
        print("[init] WARNING: no viewer password set — nobody can log in. "
              "Run: python3 set_password.py")

    # --- Web server (background thread) ---
    host = "127.0.0.1" if args.local_only else config.WEB_HOST
    app = create_app(camera_state)
    web_thread = threading.Thread(
        target=lambda: app.run(host=host, port=args.port, debug=False,
                               use_reloader=False, threaded=True),
        daemon=True,
    )
    web_thread.start()
    print(f"[init] Web viewer at http://127.0.0.1:{args.port}"
          + ("" if args.local_only else "  (also reachable from your home network)"))

    # --- Background threads ---
    storage.start()
    analyzer.start()  # describes each finished clip

    event_log.log("app_start", gesture=bool(gesture), wristband=not args.no_wristband,
                  local_only=args.local_only)

    # --- Graceful shutdown ---
    running = True

    def _shutdown(sig, frame):
        nonlocal running
        print("\n[shutdown] Stopping...")
        running = False

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # --- Recording state ---
    recording_kind = None      # None, "clip" or "force_record"
    recording_file = ""
    clip_started = 0.0
    last_mode = "normal"
    last_band_state = None     # (people, with_band, exempt) last logged
    last_motion_time = float("-inf")
    blurred_last_frame = False

    def start_clip(kind: str, reason: str):
        nonlocal recording_kind, recording_file, clip_started
        path = recorder.start(kind)
        recording_kind, recording_file, clip_started = kind, os.path.basename(path), time.monotonic()
        camera_state["recording"] = True
        print(f"[rec] Started: {recording_file} ({reason})")
        event_log.log("recording_start", file=recording_file, kind=kind, reason=reason)

    def stop_clip():
        nonlocal recording_kind
        saved = recorder.stop()
        duration = round(time.monotonic() - clip_started, 1)
        if saved:
            analyzer.submit(saved)
            print(f"[rec] Stopped: {recording_file} ({duration}s)")
            event_log.log("recording_stop", file=recording_file, duration_sec=duration)
        recording_kind = None
        camera_state["recording"] = False

    print("[run] Camera loop started. Press Ctrl+C to stop.\n")

    try:
        while running:
            with timer.stage("camera_wait"):
                frame = cam.read()
            if frame is None:
                print("[warn] Dropped frame")
                time.sleep(0.01)
                continue

            now = time.monotonic()

            # 1. Motion detection (cheap; runs on every frame)
            with timer.stage("motion"):
                motion_detected, _ = motion.detect(frame)
            if motion_detected:
                last_motion_time = now

            # The ML models only run while something is happening. In an
            # empty, still room the loop is just capture + motion detection.
            scene_active = (now - last_motion_time < config.IDLE_AFTER_SEC
                            or recording_kind is not None or people.active)

            # 2. Gesture check (updates mode). Raising a hand is motion,
            #    so gestures still work from an idle scene.
            mode = last_mode
            if gesture:
                if scene_active:
                    with timer.stage("gesture"):
                        mode = gesture.update(frame)
                else:
                    gesture.pause()
            camera_state["mode"] = mode
            if mode != last_mode:
                event_log.log("mode_change", mode=mode, previous=last_mode)
                if last_mode != "normal":
                    people.reset()  # nobody was checked in privacy / force-record
                last_mode = mode

            # 3. Person tracking + per-person wristband check
            exempt = band_pending = person_in_view = False
            if mode == "normal":
                if scene_active:
                    with timer.stage("people"):
                        people.update(frame)
                person_in_view = people.count > 0
                exempt = people.all_banded
                band_pending = people.undecided
                camera_state["people"] = people.count
                camera_state["with_band"] = people.with_band
                if not band_pending:
                    state = (people.count, people.with_band, exempt)
                    if state != last_band_state and (people.count or last_band_state):
                        event_log.log("bands", people=people.count,
                                      with_band=people.with_band, exempt=exempt)
                        last_band_state = state

            # 4. Decide what (if anything) should be recording
            desired = policy.decide(now, mode, motion_detected, person_in_view,
                                    exempt, recording_kind, band_pending)

            # 5. Face blur — ALWAYS before a frame is saved or shown, and
            #    skipped when it would be neither (saves the face model).
            need_blur = (desired is not None or recording_kind is not None
                         or camera_state["viewers"] > 0 or args.show_preview)
            blurred_frame = None
            if need_blur:
                with timer.stage("face_blur"):
                    # After a pause, the old face boxes are from another moment
                    blurred_frame = face_blur.blur_faces(frame, fresh=not blurred_last_frame)
                camera_state["frame"] = blurred_frame  # for the live feed
                camera_state["frame_id"] += 1
            else:
                camera_state["frame"] = None
            blurred_last_frame = need_blur

            # 6. Recording logic
            with timer.stage("record"):
                rollover = False
                if recording_kind and desired != recording_kind:
                    stop_clip()  # stopped, or switched normal <-> force-record
                elif recording_kind and policy.needs_rollover(now, clip_started):
                    print(f"[rec] Clip reached {config.MAX_CLIP_MINUTES} min, starting a new file")
                    stop_clip()
                    rollover = True

                if desired and not recording_kind:
                    reason = ("rollover" if rollover else
                              "fist gesture" if desired == "force_record" else "motion")
                    start_clip(desired, reason)
                    # Pre-buffer frames are blurred before they reach the disk,
                    # each with a fresh face detection (they're from earlier).
                    for buf_frame in cam.drain_buffer():
                        recorder.write(face_blur.blur_faces(buf_frame, fresh=True))

                if recording_kind:
                    recorder.write(blurred_frame)
                else:
                    # 7. Keep the last few seconds for the next clip's start
                    cam.push_to_buffer(frame)

            timer.frame_done()

            # 8. Optional live preview window
            if args.show_preview:
                display = blurred_frame.copy()
                label = f"Mode: {mode} | People: {people.count} ({people.with_band} band)"
                if recording_kind:
                    label += " | REC"
                color = (0, 0, 255) if recording_kind else (0, 255, 0)
                cv2.putText(display, label, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.imshow("Security Camera", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        print("[shutdown] Cleaning up...")
        if recording_kind:
            stop_clip()
        print("[shutdown] Finishing clip descriptions...")
        analyzer.stop()
        storage.stop()
        face_blur.close()
        people.close()
        if gesture:
            gesture.close()
        cam.release()
        if args.show_preview:
            cv2.destroyAllWindows()
        event_log.log("app_stop")
        print("[shutdown] Done.")


if __name__ == "__main__":
    main()
