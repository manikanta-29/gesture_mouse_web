"""Camera-free tests of the web layer: python test_web.py   (needs flask)"""
import os, tempfile, time, threading
import numpy as np
import config, server
from hand_tracker import HandResult
from hand_auth import AuthConfig, N_FEATURES

tmp = tempfile.mkdtemp()
config.PROFILE_PATH = os.path.join(tmp, "owner.enc"); config.SECURITY_LOG = os.path.join(tmp, "sec.log")
config.ENROLL_FRAMES_PER_POSE = 30

rng = np.random.default_rng(1)
OWNER = np.abs(rng.normal(0.6, 0.2, N_FEATURES)) + 0.2
STRANGER = OWNER * (1 + np.random.default_rng(9).normal(0, 0.15, OWNER.shape))

class Fake:                       # remote-control for the fake hand
    who, hands, gesture = "owner", 1, "IDLE"
F = Fake()
server.biometric_features = lambda world: (OWNER if F.who == "owner" else STRANGER) * (1 + rng.normal(0, 0.03, N_FEATURES))
server.rule_gesture = lambda pts: F.gesture

class Cam:
    released = False
    def read(self): time.sleep(0.002); return True, np.zeros((120, 160, 3), np.uint8)
    def release(self): Cam.released = True
class Tracker:
    def process_full(self, frame):
        if F.hands == 0: return HandResult(None, None, None, 0)
        return HandResult(np.zeros((21, 3)), np.zeros((21, 3)), "Right", F.hands)
class Mouse:
    prev_g, actions = "IDLE", 0
    def act(self, g, pts, w, h): Mouse.actions += 1
    def release(self): pass

eng = server.Engine(camera_factory=Cam, tracker_factory=Tracker, mouse_factory=Mouse,
                    cfg=AuthConfig(kdf_iterations=120_000))
eng.start()
TOKEN = "t" * 43; PORT = 8765
app = server.create_app(eng, TOKEN, PORT)
c = app.test_client(); BASE = "http://127.0.0.1:%d" % PORT
H = {"X-Requested-With": "gesture-ui"}
get = lambda p, **k: c.get(p, base_url=BASE, **k)
post = lambda p, j=None, **k: c.post(p, json=j or {}, base_url=BASE, headers=H, **k)
def wait(cond, t=8):
    end = time.time() + t
    while time.time() < end:
        if cond(): return True
        time.sleep(0.02)
    raise SystemExit("TIMEOUT waiting for condition; status=%s" % eng.status())
def do_pin(seq):
    for g in seq:
        F.gesture = g; time.sleep(0.25); F.gesture = "IDLE"; time.sleep(0.25)
PIN = ["SCROLL", "MOVE", "DRAG", "LEFT_CLICK", "RIGHT_CLICK"]

# ---- HTTP hardening ----
assert get("/").status_code == 401 and get("/api/status").status_code == 401
assert c.get("/?token=wrong", base_url=BASE).status_code == 401
assert c.get("/api/status", base_url="http://evil.example:8765").status_code == 403
r = get("/?token=" + TOKEN); assert r.status_code == 302 and "HttpOnly" in r.headers["Set-Cookie"] and "SameSite=Strict" in r.headers["Set-Cookie"]
assert get("/").status_code == 200 and "Content-Security-Policy" in get("/").headers
assert get("/static/app.js").status_code == 200 and get("/static/../server.py").status_code == 404
assert c.post("/api/lock", json={}, base_url=BASE).status_code == 403                       # no CSRF header
assert c.post("/api/lock", json={}, base_url=BASE, headers={**H, "Origin": "http://evil.example"}).status_code == 403
print("ok  HTTP hardening: auth cookie, Host/Origin/CSRF checks, CSP, static whitelist")

# ---- idle = camera off ----
assert get("/api/status").json["mode"] == "idle" and get("/api/status").json["profile_exists"] is False
time.sleep(0.3); assert eng.camera is None
print("ok  camera is off until you log in / enrol")

# ---- enrolment via the API ----
assert post("/api/enroll/begin", {"passphrase": "short"}).status_code == 400
assert post("/api/enroll/begin", {"passphrase": "correct horse"}).status_code == 200
for i in range(5):
    wait(lambda: eng.status()["enroll"]["step"] == "pose" and eng.status()["enroll"]["pose"] == i)
    assert post("/api/enroll/capture").status_code == 200
wait(lambda: eng.status()["enroll"]["step"] == "pin1")
do_pin(PIN); wait(lambda: eng.status()["enroll"]["step"] == "pin2")
do_pin(PIN); wait(lambda: eng.status()["mode"] == "idle" and os.path.exists(config.PROFILE_PATH))
print("ok  enrolment wizard (5 poses + PIN twice) saved an encrypted profile")

# ---- re-enrol needs the current passphrase ----
assert post("/api/enroll/begin", {"passphrase": "attacker pass1"}).status_code == 400
assert post("/api/enroll/begin", {"passphrase": "attacker pass1", "old_passphrase": "nope nope"}).status_code == 400
print("ok  replacing the profile without the current passphrase is refused")

# ---- login + passphrase rate limiting ----
eng.pass_fails = eng.pass_blocks = 0; eng.pass_block_until = 0
assert post("/api/login", {"passphrase": "wrong"}).status_code == 400
post("/api/login", {"passphrase": "wrong2"}); post("/api/login", {"passphrase": "wrong3"})
assert eng.status()["pass_block"] > 0 and post("/api/login", {"passphrase": "correct horse"}).status_code == 400
print("ok  3 wrong passphrases -> temporary block (even the right one is refused)")
eng.pass_block_until = 0
assert post("/api/login", {"passphrase": "correct horse"}).status_code == 200
wait(lambda: eng.camera is not None)

# ---- stranger vs owner ----
F.who = "stranger"; time.sleep(1.0)
s = eng.status(); assert s["state"] == "LOCKED" and not s["control_ok"] and Mouse.actions == 0
F.who = "owner"; wait(lambda: eng.status()["state"] == "AWAIT_PIN")
do_pin(PIN); wait(lambda: eng.status()["state"] == "UNLOCKED")
F.gesture = "MOVE"; wait(lambda: eng.status()["gesture"] == "MOVE"); assert Mouse.actions > 0
print("ok  stranger stays locked; owner + gesture PIN unlocks; mouse actions flow")

# ---- control stops for others / second hand / lock / pause ----
F.who = "stranger"; wait(lambda: not eng.status()["control_ok"])
n = Mouse.actions; time.sleep(0.4); assert Mouse.actions == n
wait(lambda: eng.status()["state"] == "LOCKED"); assert eng.status()["gesture"] is None
print("ok  stranger takes over -> control stops, session hard-locks, gesture hidden")
F.who = "owner"; F.gesture = "IDLE"; wait(lambda: eng.status()["state"] == "AWAIT_PIN"); do_pin(PIN)
wait(lambda: eng.status()["state"] == "UNLOCKED"); F.gesture = "MOVE"
post("/api/pause", {"paused": True}); time.sleep(0.2); n = Mouse.actions; time.sleep(0.3); assert Mouse.actions == n
post("/api/pause", {"paused": False}); wait(lambda: Mouse.actions > n)
F.hands = 2; wait(lambda: eng.status()["frozen"]); n = Mouse.actions; time.sleep(0.3); assert Mouse.actions == n
F.hands = 1
post("/api/lock"); wait(lambda: eng.status()["state"] == "LOCKED")
print("ok  pause / second-hand freeze / manual lock all stop the cursor")

# ---- stream + logout ----
r = get("/video", buffered=False); chunk = next(iter(r.response)); assert b"image/jpeg" in chunk; r.close()
post("/api/logout"); wait(lambda: Cam.released and eng.camera is None)
assert eng.status()["mode"] == "idle"
print("ok  MJPEG stream works; logout turns the camera off")
events = get("/api/log").json["lines"]
print("ok  security log has %d lines" % len(events))
eng.stop(); print("\nALL WEB TESTS PASSED")
