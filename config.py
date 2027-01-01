"""Central settings for the Hand Gesture Controlled Mouse."""
CAM_INDEX = 0
FRAME_W, FRAME_H = 640, 480
FRAME_MARGIN = 100          # active region margin (px) -> hand stays in a comfortable box
SMOOTH_ALPHA = 0.35         # cursor EMA smoothing (0..1, lower = smoother)
MOVE_DEADZONE = 3           # px on screen; ignore tiny jitter
PINCH_RATIO = 0.28          # thumb-index distance / hand size below this = pinch
STAB_WINDOW = 7             # frames in majority-vote window
STAB_MIN_VOTES = 5          # votes needed to accept a gesture
CLICK_COOLDOWN = 0.6        # seconds between click-type actions
SCROLL_DEADZONE = 0.04      # normalised vertical offset before scrolling starts
SCROLL_GAIN = 60
MODEL_PATH = "models/gesture_model.joblib"
DATA_PATH = "data/gestures.csv"
GESTURES = ["IDLE", "MOVE", "LEFT_CLICK", "RIGHT_CLICK", "DOUBLE_CLICK", "DRAG", "SCROLL"]

# ---------------- Security (used by enroll.py / secure_main.py) ----------------
PROFILE_PATH = "models/owner_profile.enc"   # encrypted owner template + PIN hash
SECURITY_LOG = "logs/security.log"          # audit trail (no images are stored)
ENROLL_FRAMES_PER_POSE = 40
# Fine-tuning of the matcher / locking rules lives in hand_auth.AuthConfig (see README "Tuning").
