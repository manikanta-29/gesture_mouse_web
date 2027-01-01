"""Camera-free tests for hand_auth.py (synthetic hands).  Run:  python test_hand_auth.py"""
import os, tempfile, random
import numpy as np
from hand_auth import *

rng = np.random.default_rng(0)
cfg = AuthConfig()

def synth_hand(base, noise=0.03):
    return base * (1 + rng.normal(0, noise, base.shape))

owner = np.abs(rng.normal(0.6, 0.2, N_FEATURES)) + 0.2

# 1. features are invariant to scale / rotation / translation
pts = rng.normal(size=(21, 3))
Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
f1 = biometric_features(pts); f2 = biometric_features(pts @ Q * 3.7 + 5)
assert np.allclose(f1, f2, atol=1e-9); print("ok  features invariant to scale/rotation/translation")

# 2. enrol + encrypted round trip
poses = [np.array([synth_hand(owner * (1 + 0.02 * i)) for _ in range(40)]) for i in range(5)]
pin = ["SCROLL", "MOVE", "DRAG", "LEFT_CLICK", "RIGHT_CLICK"]
prof = build_profile(poses, "Right", pin, cfg)
path = os.path.join(tempfile.mkdtemp(), "p.enc")
save_profile(path, prof, "correct horse", 120_000)
assert load_profile(path, "correct horse")["pin_hash"] == prof["pin_hash"]
for bad in ("wrong pass",):
    try: load_profile(path, bad); raise SystemExit("FAIL wrong passphrase accepted")
    except ProfileError: pass
blob = bytearray(open(path, "rb").read()); blob[-5] ^= 1; open(path, "wb").write(bytes(blob))
try: load_profile(path, "correct horse"); raise SystemExit("FAIL tampering undetected")
except ProfileError: pass
print("ok  encrypted profile: right pass loads, wrong pass / tampering rejected")
print(f"    threshold = {prof['threshold']:.2f}")

# 3. matcher on synthetic people (only meaningful for THIS synthetic model - not a real FAR/FRR)
def rate(base, n=400):
    a = Authenticator(prof, cfg.window); ok = 0
    for _ in range(n):
        ok += a.score(synth_hand(base))[1]
    return ok / n
print(f"    synthetic genuine accept rate  : {rate(owner):.2f}")
for pct in (0.05, 0.10):
    imp = owner * (1 + rng.normal(0, pct, owner.shape))
    print(f"    synthetic impostor ({pct*100:.0f}% proportion diff) accept rate: {rate(imp):.2f}")
assert rate(owner) > 0.9

# 4. session state machine with a fake clock
class Clock:
    t = 0.0
clk = Clock()
events = []
s = HandAuthSession(prof, cfg, on_event=lambda k, m: events.append((k, m)), clock=lambda: clk.t)

def frames(n, hand=owner, gesture="IDLE", hands=1, dt=1/30):
    for _ in range(n):
        clk.t += dt
        feat = synth_hand(hand) if hand is not None else None
        s.update(hands if hand is not None else 0, feat, "Right", gesture)

def do_pin(seq):
    for g in seq:
        frames(12, gesture=g); frames(12, gesture="IDLE")      # gesture then fist

stranger = owner * (1 + np.random.default_rng(5).normal(0, 0.12, owner.shape))
frames(40, hand=stranger); assert s.state == LOCKED and not s.control_ok
print("ok  stranger's hand cannot unlock")
frames(40, hand=owner); assert s.state == AWAIT_PIN, s.state
print("ok  owner hand -> asks for gesture PIN")
do_pin(["MOVE", "SCROLL", "DRAG", "LEFT_CLICK", "RIGHT_CLICK"]); assert s.state == AWAIT_PIN and s.fails == 1
print("ok  wrong PIN rejected")
do_pin(pin); assert s.state == UNLOCKED, (s.state, events[-3:])
frames(10); assert s.control_ok
print("ok  correct PIN -> UNLOCKED, control enabled")
frames(5, hand=stranger); assert not s.control_ok
frames(30, hand=stranger); assert s.state == LOCKED and s.soft_until == 0
print("ok  hand swapped for stranger -> control stops immediately, hard lock")

frames(40, hand=owner); do_pin(pin); assert s.state == UNLOCKED
frames(10, hands=2); assert s.frozen and not s.control_ok
frames(200, hands=2); assert s.state == LOCKED
print("ok  second hand freezes control, then locks")

frames(40, hand=owner); do_pin(pin); assert s.state == UNLOCKED
frames(400, hand=None); assert s.state == LOCKED and s.soft_until > clk.t
frames(40, hand=owner); assert s.state == UNLOCKED
print("ok  owner leaves -> soft lock; owner returns within grace period -> biometric re-auth only")
s.lock("test", hard=True); frames(40, hand=owner); assert s.state == AWAIT_PIN
print("ok  hard lock always requires PIN again")
s.lockouts = s.fails = 0

# brute-force lockout (escalating)
for rnd in range(3):
    do_pin(["DRAG"] * 5)
    if s.state == LOCKOUT: break
assert s.state == LOCKOUT, s.state
t1 = s.lockout_until - clk.t
frames(1); assert s.state == LOCKOUT and not s.control_ok
clk.t += t1 + 1; frames(40, hand=owner); assert s.state == AWAIT_PIN
for rnd in range(3): do_pin(["DRAG"] * 5)
assert s.state == LOCKOUT and (s.lockout_until - clk.t) > t1 * 1.5
print(f"ok  3 wrong PINs -> lockout {t1:.0f}s, second lockout longer ({s.lockout_until - clk.t:.0f}s)")

# idle timeout
clk.t += 1000; frames(1); frames(40, hand=owner); do_pin(pin); assert s.state == UNLOCKED
clk.t += cfg.idle_lock_sec + 1; frames(2); assert s.state == LOCKED
print("ok  idle timeout locks")
print("\nALL TESTS PASSED")
