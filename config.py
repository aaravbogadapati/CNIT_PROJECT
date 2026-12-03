"""
Configuration for the security camera system.
Edit these values to match your setup.
"""

import os

# --- Camera ---
CAMERA_INDEX = 0                  # USB webcam device index (0 = first camera)
FRAME_WIDTH = 640                 # Capture width
FRAME_HEIGHT = 480                # Capture height
FPS = 20                          # Target frames per second

# --- Motion Detection ---
MOTION_THRESHOLD = 25             # Pixel-change threshold (0-255)
MOTION_MIN_AREA = 3000            # Minimum contour area to count as motion (pixels^2)
MOTION_COOLDOWN_SEC = 3.0         # Keep recording this long after motion stops
MOTION_DOWNSCALE = 0.5            # Detect motion on a half-size frame (4x fewer pixels)
PRE_BUFFER_SEC = 3                # Seconds of video to keep before motion starts

# --- Person tracking (keeps one clip going while someone stays in view,
#     and gives every person their own wristband verdict) ---
PERSON_SCORE_THRESHOLD = 0.5      # Confidence needed to count as a person
PERSON_CHECK_EVERY_N = 3          # Run person + band checks every Nth frame
TRACK_MIN_IOU = 0.3               # Box overlap needed to be "the same person"
TRACK_MAX_MISSES = 3              # Forget a person after this many missed checks
MAX_CLIP_MINUTES = 30             # Start a fresh file after this long

# --- Face Blur ---
FACE_BLUR_STRENGTH = 51           # Gaussian blur kernel size (must be odd)
FACE_CONFIDENCE = 0.5             # Minimum confidence for face detection (0.0-1.0)
FACE_PROCESS_EVERY_N = 2          # Run face detection every Nth frame (saves CPU)

# --- Gesture Control ---
GESTURE_HOLD_SEC = 1.0            # How long a gesture must be held to trigger
GESTURE_PROCESS_EVERY_N = 3       # Run gesture detection every Nth frame
GESTURE_CONFIDENCE = 0.6          # Minimum hand detection confidence

# --- Orange Wristband ---
# HSV range for "orange" — tune under your lighting
# Saturation/Value minimums sit ABOVE skin: measured skin near the wrist
# was S 146-172, V 125-165, so S>=100 counted bare skin as a "band".
ORANGE_HSV_LOW = (5, 190, 150)    # Lower bound (Hue, Saturation, Value)
ORANGE_HSV_HIGH = (25, 255, 255)  # Upper bound
ORANGE_MIN_AREA = 300             # Minimum orange blob area near wrist (pixels^2)
BAND_HISTORY = 5                  # Remember this many band checks per person
BAND_CONFIRM = 3                  # Positive checks needed to count as "has band"
BAND_RECHECK_EVERY = 5            # Once settled, re-check a person's band every Nth update
BAND_DECISION_MAX_SEC = 1.5       # Max wait for a verdict before recording anyway
                                  # (must stay below PRE_BUFFER_SEC)

# --- Recording / Storage ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")
VIDEO_CODEC = "avc1"              # H.264 — plays in any browser / QuickTime
VIDEO_EXT = ".mp4"
CLIP_PREFIXES = ("clip_", "force_record_")  # normal clips / force-record clips
MAX_DISK_USAGE_MB = 5000          # Auto-delete oldest clips above this limit
MIN_FREE_DISK_MB = 1000           # ...and also whenever the disk has less free than this
KEEP_NEWEST_CLIPS = 20            # Never auto-delete the newest N clips
DISK_CHECK_INTERVAL_SEC = 60      # How often to check disk usage

# --- Clip Analysis (what did the camera see?) ---
OBJECT_MODEL_PATH = os.path.join(BASE_DIR, "models", "efficientdet_lite0.tflite")
OBJECT_SCORE_THRESHOLD = 0.45     # Minimum confidence to count an object
ANALYZE_SAMPLES_PER_SEC = 2       # Frames per second of video to run detection on
ANALYZE_MAX_SAMPLES = 120         # ...but never more than this per clip (long clips)

# --- Live Feed ---
LIVE_FEED_FPS = 10                # Max frames/sec sent to the browser
LIVE_FEED_JPEG_QUALITY = 70

# --- Web Viewer ---
WEB_HOST = "0.0.0.0"             # Listen on all interfaces (set to 127.0.0.1 for local only)
WEB_PORT = 8080
SECRET_KEY = os.urandom(32).hex() # Session secret — regenerated each start
# There is no default password: set one with  python3 set_password.py
PASSWORD_FILE = os.path.join(BASE_DIR, "password.hash")
LOGIN_MAX_FAILURES = 5            # Wrong passwords allowed per address...
LOGIN_LOCKOUT_SEC = 300           # ...before that address is locked out this long

# --- Event log (times, gesture events, band status — no landmarks) ---
EVENT_LOG_FILE = os.path.join(BASE_DIR, "logs", "events.jsonl")
EVENT_LOG_MAX_MB = 5

# --- Model files (downloaded once; checked every start, proposal threat #4) ---
# SHA-256 of the file as first downloaded from Google's MediaPipe model store.
MODEL_SHA256 = {
    "efficientdet_lite0.tflite": "40338edf5ec70d43e318b0a716a84d4564cd1802759a7a07170c7e43796dbf58",
}

# --- Speed measurement (python3 main.py --stats) ---
STATS_INTERVAL_SEC = 10

# --- Performance ---
# The ML models (gestures, people/bands) only run while something is
# happening: motion in the last IDLE_AFTER_SEC, a recording, or someone
# being tracked.  An empty room costs little more than motion detection.
IDLE_AFTER_SEC = 5.0

# Low-power mode for slow hardware (e.g. a Raspberry Pi): run the models
# half as often and lower the live feed rate.  Turn on here, or with
#   python3 main.py --light
PI_LOW_POWER = False


def apply_low_power() -> None:
    """
    Halve how often the gesture and person/band models run. Costs some
    reaction speed.  Face detection is NOT slowed down: it is cheap, and
    reusing face boxes for longer could let a moving face slip out of the blur.
    """
    global GESTURE_PROCESS_EVERY_N, PERSON_CHECK_EVERY_N
    global LIVE_FEED_FPS, ANALYZE_SAMPLES_PER_SEC, ANALYZE_MAX_SAMPLES
    GESTURE_PROCESS_EVERY_N *= 2
    PERSON_CHECK_EVERY_N *= 2
    LIVE_FEED_FPS = 5
    ANALYZE_SAMPLES_PER_SEC = 1
    ANALYZE_MAX_SAMPLES = 60


if PI_LOW_POWER:
    apply_low_power()
