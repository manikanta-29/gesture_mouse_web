"""Rule-based + ML gesture classifiers and the temporal stabiliser."""
from collections import deque, Counter
import numpy as np
import config
from hand_tracker import hand_size, features

def _d(a, b): return np.linalg.norm(a[:2] - b[:2])

def finger_states(p):
    """[thumb, index, middle, ring, pinky] -> True if extended (rotation-robust, uses wrist distance)."""
    ext = [_d(p[4], p[17]) > _d(p[3], p[17])]
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        ext.append(_d(p[tip], p[0]) > _d(p[pip], p[0]))
    return ext

def rule_gesture(p):
    th, ix, md, rg, pk = finger_states(p)
    if _d(p[4], p[8]) / hand_size(p) < config.PINCH_RATIO: return "DRAG"
    if ix and md and rg and pk:            return "SCROLL"        # open palm
    if ix and md and rg and not pk:        return "DOUBLE_CLICK"  # three fingers
    if ix and md and not rg and not pk:    return "LEFT_CLICK"    # V sign
    if ix and pk and not md and not rg:    return "RIGHT_CLICK"   # index + pinky
    if ix and not md and not rg and not pk:return "MOVE"          # index only
    return "IDLE"

class MLGesture:
    def __init__(self, path=config.MODEL_PATH):
        import joblib
        self.model = joblib.load(path)
    def __call__(self, p):
        return str(self.model.predict([features(p)])[0])

class Stabiliser:
    """Majority vote over the last N frames -> suppresses flicker / accidental actions."""
    def __init__(self, n=config.STAB_WINDOW, votes=config.STAB_MIN_VOTES):
        self.buf, self.votes, self.current = deque(maxlen=n), votes, "IDLE"
    def update(self, g):
        self.buf.append(g)
        label, cnt = Counter(self.buf).most_common(1)[0]
        if cnt >= self.votes: self.current = label
        return self.current
