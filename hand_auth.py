"""
hand_auth.py - Reusable hand-biometric + gesture-PIN access control.

No camera / OpenCV / PyAutoGUI dependency.  Feed it, once per video frame:
    * how many hands MediaPipe sees,
    * the 21 MediaPipe *world* landmarks of the first hand,
    * the handedness label ("Left"/"Right"),
    * a stabilised gesture label,
and it tells you whether the enrolled owner is allowed to control the machine.

Security layers
    1. Hand biometrics   - scale/rotation-invariant finger & palm proportions must match the owner.
    2. Gesture PIN       - a secret sequence of hand gestures (knowledge factor).
    3. Continuous check  - every frame is re-verified; a different hand, a 2nd hand, a long absence
                           or inactivity locks the session again.
    4. Encrypted profile - the template + PIN hash are stored AES-encrypted (Fernet / PBKDF2) under
                           a passphrase, and any tampering with the file is detected.
    5. Brute-force limit - wrong PIN sequences trigger an exponentially growing lockout.
    6. Audit log         - every unlock / lock / failure is logged (no images are stored).

Minimal usage
    profile  = load_profile("owner.enc", passphrase)
    session  = HandAuthSession(profile)
    ...per frame...
    session.update(n_hands, biometric_features(world_landmarks), handedness, gesture)
    if session.control_ok:
        do_something_with_the_hand()
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

log = logging.getLogger("hand_auth")

LOCKED, AWAIT_PIN, UNLOCKED, LOCKOUT = "LOCKED", "AWAIT_PIN", "UNLOCKED", "LOCKOUT"
PIN_GESTURES = ["MOVE", "LEFT_CLICK", "RIGHT_CLICK", "DOUBLE_CLICK", "DRAG", "SCROLL"]  # fist (IDLE) = separator


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
@dataclass
class AuthConfig:
    # --- biometric matching ---
    window: int = 10               # frames in the rolling-median used to de-noise landmarks
    std_floor: float = 0.03        # minimum per-feature spread (prevents over-tight templates)
    min_thresh: float = 2.0        # never accept a threshold tighter than this
    thresh_margin: float = 1.3     # enrolment 98th-percentile distance * margin = threshold
    # --- unlocking ---
    unlock_frames: int = 20        # consecutive frames of evidence needed ...
    unlock_ratio: float = 0.8      # ... of which this fraction must match
    pin_length: int = 5            # gestures in the secret sequence
    pin_timeout: float = 20.0      # seconds allowed to finish the sequence
    max_pin_fails: int = 3         # wrong sequences before a lockout
    lockout_base: float = 30.0     # first lockout (s); doubles every time ...
    lockout_max: float = 600.0     # ... up to this
    # --- continuous verification while unlocked ---
    verify_window: int = 30        # frames
    verify_min_ratio: float = 0.5  # lock if fewer than this fraction match
    no_hand_lock_sec: float = 10.0 # owner absent this long -> "soft" lock
    soft_reauth_sec: float = 45.0  # after a soft lock, biometrics alone re-unlock for this long
    soft_lock_skips_pin: bool = True
    freeze_on_multi_hand: bool = True   # >1 hand visible: ignore everything
    multi_hand_lock_sec: float = 5.0    # ... and hard-lock if it lasts this long
    idle_lock_sec: float = 120.0        # no gesture activity -> hard lock
    kdf_iterations: int = 480_000


# --------------------------------------------------------------------------------------
# Biometric features
# --------------------------------------------------------------------------------------
# Bone / palm segments whose LENGTH does not change when fingers bend.
_BONES = [(0, 1), (1, 2), (2, 3), (3, 4),                      # thumb chain
          (5, 6), (6, 7), (7, 8),                              # index
          (9, 10), (10, 11), (11, 12),                         # middle
          (13, 14), (14, 15), (15, 16),                        # ring
          (17, 18), (18, 19), (19, 20),                        # pinky
          (0, 5), (0, 13), (0, 17), (5, 9), (9, 13), (13, 17)]  # palm
N_FEATURES = len(_BONES)


def biometric_features(world_landmarks) -> np.ndarray:
    """22-D vector of bone/palm lengths divided by wrist->middle-knuckle length.
    Uses MediaPipe *world* landmarks (metric 3-D, hand-centred) so it is invariant to
    distance from the camera, translation, in-plane rotation and (mostly) pose."""
    w = np.asarray(world_landmarks, dtype=float)
    ref = np.linalg.norm(w[0] - w[9]) + 1e-9
    return np.array([np.linalg.norm(w[a] - w[b]) for a, b in _BONES]) / ref


class Authenticator:
    """Rolling-median biometric matcher: RMS z-score distance to the owner template."""

    def __init__(self, profile: dict, window: int = 10):
        self.mean = np.array(profile["mean"], dtype=float)
        self.std = np.array(profile["std"], dtype=float)
        self.thresh = float(profile["threshold"])
        self.hand = profile.get("hand")
        self.buf = deque(maxlen=window)

    def reset(self):
        self.buf.clear()

    def score(self, feat, handedness=None):
        """-> (distance, matched).  Needs >=3 frames of the same hand before it can match."""
        if handedness and self.hand and handedness != self.hand:
            self.buf.clear()
            return float("inf"), False
        self.buf.append(np.asarray(feat, dtype=float))
        if len(self.buf) < 3:
            return float("inf"), False
        med = np.median(np.array(self.buf), axis=0)
        d = float(np.sqrt(np.mean(((med - self.mean) / self.std) ** 2)))
        return d, d <= self.thresh


# --------------------------------------------------------------------------------------
# Gesture PIN
# --------------------------------------------------------------------------------------
def hash_pin(seq, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", ",".join(seq).encode(), salt, 200_000).hex()


class SequenceRecorder:
    """Turns a stream of stabilised gestures into a sequence.
    A gesture is recorded when it CHANGES; a fist (IDLE) is a separator so repeats are possible."""

    def __init__(self, length: int, start: str | None = None):
        self.length = length
        self.reset(start)

    def reset(self, start: str | None = None):
        self.seq = []
        self.last = start or "IDLE"        # whatever is being held right now is ignored

    @property
    def progress(self) -> int:
        return len(self.seq)

    def feed(self, g):
        if not g or g == self.last:
            return None
        self.last = g
        if g == "IDLE" or g not in PIN_GESTURES:
            return None
        self.seq.append(g)
        if len(self.seq) == self.length:
            done, self.seq = self.seq, []
            return done
        return None


class PinEntry:
    def __init__(self, profile: dict):
        self.salt = bytes.fromhex(profile["pin_salt"])
        self.hash = profile["pin_hash"]
        self.rec = SequenceRecorder(int(profile["pin_len"]))

    def reset(self, current=None):
        self.rec.reset(current)

    @property
    def progress(self):
        return self.rec.progress

    @property
    def length(self):
        return self.rec.length

    def feed(self, g):
        """None while incomplete, then True / False for the finished sequence."""
        seq = self.rec.feed(g)
        if seq is None:
            return None
        return hmac.compare_digest(hash_pin(seq, self.salt), self.hash)


# --------------------------------------------------------------------------------------
# Encrypted profile
# --------------------------------------------------------------------------------------
class ProfileError(Exception):
    pass


_MAGIC = b"HAP1"


def _derive_key(passphrase: str, salt: bytes, iterations: int) -> bytes:
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=iterations)
    return base64.urlsafe_b64encode(kdf.derive(passphrase.encode("utf-8")))


def build_profile(pose_frames, hand, pin_seq, cfg: AuthConfig | None = None) -> dict:
    """pose_frames: list of (N_i, 22) arrays of biometric_features(), one per enrolment pose."""
    cfg = cfg or AuthConfig()
    meds = []
    for F in pose_frames:
        F = np.asarray(F, dtype=float)
        for i in range(0, len(F) - cfg.window + 1, 2):
            meds.append(np.median(F[i:i + cfg.window], axis=0))
    if len(meds) < 20:
        raise ValueError("Not enough enrolment samples")
    meds = np.array(meds)
    mean = meds.mean(axis=0)
    std = np.maximum(meds.std(axis=0), cfg.std_floor)
    d = np.sqrt(np.mean(((meds - mean) / std) ** 2, axis=1))
    thr = max(float(np.percentile(d, 98)) * cfg.thresh_margin, cfg.min_thresh)
    salt = secrets.token_bytes(16)
    return {"version": 1, "hand": hand,
            "mean": mean.tolist(), "std": std.tolist(), "threshold": thr,
            "pin_salt": salt.hex(), "pin_hash": hash_pin(pin_seq, salt), "pin_len": len(pin_seq),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def save_profile(path: str, profile: dict, passphrase: str, iterations: int = 480_000):
    salt = secrets.token_bytes(16)
    token = Fernet(_derive_key(passphrase, salt, iterations)).encrypt(json.dumps(profile).encode())
    blob = _MAGIC + iterations.to_bytes(4, "big") + salt + token
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)           # no-op on Windows
    except OSError:
        pass


def load_profile(path: str, passphrase: str) -> dict:
    try:
        with open(path, "rb") as f:
            blob = f.read()
    except FileNotFoundError:
        raise ProfileError("No owner profile found - run enroll.py first")
    if blob[:4] != _MAGIC or len(blob) < 24:
        raise ProfileError("Profile file is corrupted")
    iterations = int.from_bytes(blob[4:8], "big")
    if not 100_000 <= iterations <= 5_000_000:
        raise ProfileError("Profile file is corrupted")
    salt, token = blob[8:24], blob[24:]
    try:
        raw = Fernet(_derive_key(passphrase, salt, iterations)).decrypt(token)
    except InvalidToken:
        raise ProfileError("Wrong passphrase, or the profile file was modified")
    return json.loads(raw)


# --------------------------------------------------------------------------------------
# Session state machine
# --------------------------------------------------------------------------------------
class HandAuthSession:
    """LOCKED -> (owner hand) -> AWAIT_PIN -> (secret gesture sequence) -> UNLOCKED
       any state -> LOCKOUT after repeated wrong sequences."""

    def __init__(self, profile: dict, cfg: AuthConfig | None = None, on_event=None, clock=time.monotonic):
        self.cfg = cfg or AuthConfig()
        self.auth = Authenticator(profile, self.cfg.window)
        self.pin = PinEntry(profile)
        self.on_event, self.clock = on_event, clock
        self.state = LOCKED
        self.message = "LOCKED - show your registered hand"
        self.control_ok = False        # <- the flag your application should obey
        self.frozen = False
        self.last_dist = None
        self.fails = self.lockouts = 0
        self.lockout_until = self.soft_until = 0.0
        self.unlock_hist = deque(maxlen=self.cfg.unlock_frames)
        self.recent = deque(maxlen=self.cfg.verify_window)
        self.last_seen = self.last_activity = 0.0
        self.multi_since = None
        self.pin_deadline = self.pin_last_seen = 0.0
        self._impostor_logged = False

    # ---- public ----
    @property
    def threshold(self):
        return self.auth.thresh

    def lock(self, reason="manual", hard=True):
        now = self.clock()
        self.state = LOCKED
        self._reset_runtime()
        self.soft_until = 0.0 if hard else now + self.cfg.soft_reauth_sec
        self.message = f"LOCKED ({reason})"
        self._event("LOCK", f"{'hard' if hard else 'soft'} lock: {reason}")

    def update(self, n_hands, feat, handedness, gesture, now=None):
        now = self.clock() if now is None else now
        cfg = self.cfg
        self.control_ok = False
        if self.state == LOCKOUT:
            if now >= self.lockout_until:
                self.state = LOCKED
                self._reset_runtime()
                self.message = "LOCKED - show your registered hand"
            else:
                self.message = f"TOO MANY FAILURES - wait {int(self.lockout_until - now) + 1}s"
                return self.state

        matched, self.frozen = None, False
        if n_hands == 0 or feat is None:
            self.auth.reset()
            self.multi_since = None
        elif n_hands > 1 and cfg.freeze_on_multi_hand:
            self.frozen = True
            self.auth.reset()
            self.multi_since = self.multi_since or now
        else:
            self.multi_since = None
            self.last_dist, matched = self.auth.score(feat, handedness)

        if self.state == LOCKED:
            self._locked(matched, gesture, now)
        elif self.state == AWAIT_PIN:
            self._await_pin(matched, gesture, now)
        elif self.state == UNLOCKED:
            self._unlocked(matched, gesture, now)

        if self.state == UNLOCKED and matched is True and not self.frozen:
            self.control_ok = sum(list(self.recent)[-5:]) >= 3
        return self.state

    # ---- internals ----
    def _reset_runtime(self):
        self.unlock_hist.clear()
        self.recent.clear()
        self.auth.reset()
        self.pin.reset()
        self._impostor_logged = False

    def _event(self, kind, msg):
        (log.warning if kind in ("LOCK", "FAIL", "LOCKOUT", "ALERT") else log.info)("%s | %s", kind, msg)
        if self.on_event:
            self.on_event(kind, msg)

    def _locked(self, matched, gesture, now):
        cfg = self.cfg
        if matched is None:
            self.unlock_hist.clear()
            self._impostor_logged = False
            self.message = "FROZEN - only one hand allowed" if self.frozen else "LOCKED - show your registered hand"
            return
        self.unlock_hist.append(matched)
        h = self.unlock_hist
        if len(h) < h.maxlen:
            self.message = "Verifying hand..."
            return
        ratio = sum(h) / len(h)
        if ratio >= cfg.unlock_ratio:
            if cfg.soft_lock_skips_pin and now < self.soft_until:
                self._unlock(now, "biometric re-authentication")
            else:
                self.state = AWAIT_PIN
                self.recent.clear()
                self.pin.reset(gesture)
                self.pin_last_seen = now
                self.pin_deadline = now + cfg.pin_timeout
                self.message = "Hand verified - show a FIST, then enter your gesture sequence"
                self._event("INFO", "hand verified, waiting for gesture PIN")
        elif ratio < 0.5 and not self._impostor_logged:
            self._impostor_logged = True
            self._event("FAIL", f"unrecognised hand presented (distance {self.last_dist:.2f} > {self.auth.thresh:.2f})")
            self.message = "Hand NOT recognised"

    def _await_pin(self, matched, gesture, now):
        if matched is None:
            if now - self.pin_last_seen > 2.0:
                self.lock("hand left during PIN entry")
            return
        self.pin_last_seen = now
        self.recent.append(matched)
        r = list(self.recent)
        if len(r) >= 8 and not any(r[-8:]):
            self.lock("different hand during PIN entry")
            return
        if now > self.pin_deadline:
            self.lock("PIN entry timed out")
            return
        if matched:
            res = self.pin.feed(gesture)
            if res is True:
                self._unlock(now, "gesture PIN accepted")
            elif res is False:
                self._pin_fail(now)

    def _pin_fail(self, now):
        cfg = self.cfg
        self.fails += 1
        self._event("FAIL", f"wrong gesture PIN ({self.fails}/{cfg.max_pin_fails})")
        if self.fails >= cfg.max_pin_fails:
            dur = min(cfg.lockout_base * (2 ** self.lockouts), cfg.lockout_max)
            self.lockouts += 1
            self.fails = 0
            self.state = LOCKOUT
            self.lockout_until = now + dur
            self._reset_runtime()
            self._event("LOCKOUT", f"locked out for {dur:.0f}s")
        else:
            self.pin_deadline = now + cfg.pin_timeout
            self.message = f"Wrong sequence ({self.fails}/{cfg.max_pin_fails}) - show a FIST and retry"

    def _unlock(self, now, how):
        self.state = UNLOCKED
        self.fails = self.lockouts = 0
        self.soft_until = 0.0
        self.recent.clear()
        self.unlock_hist.clear()
        self.last_seen = self.last_activity = now
        self.message = "UNLOCKED"
        self._event("UNLOCK", how)

    def _unlocked(self, matched, gesture, now):
        cfg = self.cfg
        if matched is True:
            self.last_seen = now
            self.recent.append(True)
            if gesture not in (None, "IDLE"):
                self.last_activity = now
        elif matched is False:
            self.recent.append(False)
        r = list(self.recent)
        if self.frozen and self.multi_since is not None and now - self.multi_since > cfg.multi_hand_lock_sec:
            return self.lock("second hand present too long")
        if len(r) >= 8 and not any(r[-8:]):
            return self.lock("unrecognised hand took over")
        if len(r) == self.recent.maxlen and sum(r) / len(r) < cfg.verify_min_ratio:
            return self.lock("hand no longer matches owner")
        if now - self.last_seen > cfg.no_hand_lock_sec:
            return self.lock("owner hand absent", hard=False)
        if now - self.last_activity > cfg.idle_lock_sec:
            return self.lock("idle timeout")
