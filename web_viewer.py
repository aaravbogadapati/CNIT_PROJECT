"""
Password-protected Flask web viewer.

Serves the recorded clips behind a login page.
Sessions are cookie-based and expire when the browser closes.
"""


from __future__ import annotations
import os
import threading
import time
import bcrypt
import cv2
import numpy as np
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    jsonify,
    Response,
    session,
    send_from_directory,
    abort,
)
import config
import event_log
from recorder import StorageManager


def create_app(camera_state: dict | None = None) -> Flask:
    """
    Factory that builds the Flask app.

    *camera_state* is a shared dict updated by the main loop so the
    web UI can show live status (mode, recording flag, etc.).
    """
    app = Flask(
        __name__,
        template_folder=os.path.join(config.BASE_DIR, "templates"),
        static_folder=os.path.join(config.BASE_DIR, "static"),
    )
    app.secret_key = config.SECRET_KEY
    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,   # page scripts can't read the session cookie
        SESSION_COOKIE_SAMESITE="Lax",  # other sites can't submit forms as you
    )

    if camera_state is None:
        camera_state = {"mode": "normal"}

    # ------------------------------------------------------------------
    # Auth helpers
    # ------------------------------------------------------------------
    def _load_hash() -> bytes | None:
        if os.path.exists(config.PASSWORD_FILE):
            with open(config.PASSWORD_FILE, "rb") as f:
                return f.read().strip()
        return None

    def _check_password(plain: str) -> bool:
        stored = _load_hash()
        if stored is None:
            return False  # no default password (proposal threat #1)
        return bcrypt.checkpw(plain.encode(), stored)

    # Failed logins per client address: [count, lockout_until]
    failures: dict[str, list[float]] = {}

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------
    @app.route("/")
    def index():
        if session.get("authed"):
            return redirect(url_for("viewer"))
        return redirect(url_for("login"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            ip = request.remote_addr or "?"
            count, locked_until = failures.get(ip, [0, 0.0])
            now = time.time()
            if now < locked_until:
                flash(f"Too many wrong passwords. Try again in {int(locked_until - now) + 1} s.")
                return render_template("login.html"), 429
            if _load_hash() is None:
                flash("No password is set. Run  python3 set_password.py  first.")
                return render_template("login.html")

            if _check_password(request.form.get("password", "")):
                failures.pop(ip, None)
                session.clear()
                session["authed"] = True
                event_log.log("login", ip=ip)
                return redirect(url_for("viewer"))

            count += 1
            if count >= config.LOGIN_MAX_FAILURES:
                failures[ip] = [0, now + config.LOGIN_LOCKOUT_SEC]
                event_log.log("login_locked", ip=ip, seconds=config.LOGIN_LOCKOUT_SEC)
                flash(f"Too many wrong passwords. Locked for {config.LOGIN_LOCKOUT_SEC // 60} min.")
                return render_template("login.html"), 429
            failures[ip] = [count, 0.0]
            event_log.log("login_failed", ip=ip)
            flash(f"Wrong password. {config.LOGIN_MAX_FAILURES - count} tries left.")
        return render_template("login.html")

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.route("/viewer")
    def viewer():
        if not session.get("authed"):
            return redirect(url_for("login"))

        clips = StorageManager.list_clips()
        total_mb = round(sum(c["size_mb"] for c in clips), 1)
        playing = request.args.get("play")

        return render_template(
            "viewer.html",
            clips=clips,
            playing=playing,
            events=event_log.recent(15),
            status={
                "mode": camera_state.get("mode", "normal"),
                "recording": bool(camera_state.get("recording")),
                "storage_mb": total_mb,
                "max_mb": config.MAX_DISK_USAGE_MB,
            },
        )

    # ------------------------------------------------------------------
    # Live feed (MJPEG) — frames are already face-blurred by main loop
    # ------------------------------------------------------------------
    def _placeholder(text: str) -> np.ndarray:
        img = np.full((480, 640, 3), 24, np.uint8)
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.putText(img, text, ((640 - size[0]) // 2, 240), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (200, 200, 200), 2, cv2.LINE_AA)
        return img

    # One JPEG per camera frame, shared by every open viewer (instead of
    # each viewer re-encoding the same frame).
    jpeg_lock = threading.Lock()
    jpeg_cache = {"key": None, "data": b""}
    viewers_lock = threading.Lock()
    params = [cv2.IMWRITE_JPEG_QUALITY, config.LIVE_FEED_JPEG_QUALITY]

    def _current_jpeg() -> bytes:
        if camera_state.get("mode") == "privacy":
            key = "privacy"
        elif camera_state.get("frame") is None:
            key = "waiting"
        else:
            key = camera_state.get("frame_id")
        with jpeg_lock:
            if key != jpeg_cache["key"]:
                if key == "privacy":
                    img = _placeholder("Privacy mode - live feed paused")
                elif key == "waiting":
                    img = _placeholder("Waiting for camera...")
                else:
                    img = camera_state.get("frame")
                    if img is None:  # cleared between the checks above
                        img = _placeholder("Waiting for camera...")
                ok, jpg = cv2.imencode(".jpg", img, params)
                if ok:
                    jpeg_cache.update(key=key, data=jpg.tobytes())
            return jpeg_cache["data"]

    def _mjpeg():
        # While at least one viewer is connected, the camera loop keeps
        # producing blurred frames for the feed; otherwise it skips that work.
        with viewers_lock:
            camera_state["viewers"] = camera_state.get("viewers", 0) + 1
        try:
            interval = 1.0 / config.LIVE_FEED_FPS
            while True:
                data = _current_jpeg()
                if data:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
                time.sleep(interval)
        finally:  # browser tab closed or navigated away
            with viewers_lock:
                camera_state["viewers"] = max(0, camera_state.get("viewers", 1) - 1)

    @app.route("/stream")
    def stream():
        if not session.get("authed"):
            abort(401)
        return Response(_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/status")
    def status():
        if not session.get("authed"):
            abort(401)
        # Changes whenever a clip is added, removed or finishes analysis, so the
        # page knows when to refresh its list. Only counts files (no reading).
        version = StorageManager.clips_version()
        return jsonify(mode=camera_state.get("mode", "normal"),
                       recording=bool(camera_state.get("recording")),
                       people=camera_state.get("people", 0),
                       with_band=camera_state.get("with_band", 0),
                       clips_version=version)

    @app.route("/clip/<filename>")
    def serve_clip(filename: str):
        if not session.get("authed"):
            abort(401)
        # Prevent path traversal
        safe = os.path.basename(filename)
        return send_from_directory(config.RECORDINGS_DIR, safe)

    return app
