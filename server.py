"""
server.py - Secure Gesture Mouse as a LOCAL web app.

    python server.py [--port 8765] [--mode rule|ml] [--no-browser]

Architecture
    Browser dashboard  <--HTTP/JSON + MJPEG-->  this Python server (127.0.0.1 only)  -->  webcam + mouse
A web page cannot move the operating-system cursor, so the camera, hand-tracking, authentication and
mouse control all run in THIS process on your laptop; the web page is only the control panel
(enrol, log in, live preview, lock / pause, security log).

Hardening of the local server
    * binds to 127.0.0.1 only (never reachable from the network)
    * random per-run access token  ->  HttpOnly + SameSite=Strict session cookie
    * Host-header check (blocks DNS-rebinding), Origin check + custom header on every POST (blocks CSRF)
    * strict Content-Security-Policy, no third-party scripts, no CORS
    * camera is ON only while you are logged in or enrolling
    * replacing the enrolled profile requires the CURRENT passphrase
    * passphrase attempts are rate-limited
"""
import argparse, collections, hmac, logging, os, secrets, threading, time, webbrowser

import cv2, numpy as np
from flask import Flask, Response, abort, jsonify, redirect, request, send_from_directory

import config
from hand_tracker import HandTracker
from gestures import rule_gesture, MLGesture, Stabiliser
from hand_auth import (AuthConfig, HandAuthSession, ProfileError, SequenceRecorder, UNLOCKED, AWAIT_PIN,
                       LOCKOUT, biometric_features, build_profile, load_profile, save_profile)

log = logging.getLogger("gesture_web")
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
POSES = ["Open palm (fingers spread)", "Fist", "Index finger up", "V sign (index + middle)",
         "Thumb + index pinch"]


def _default_camera():
    cap = cv2.VideoCapture(config.CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam (check CAM_INDEX in config.py)")
    cap.set(3, config.FRAME_W); cap.set(4, config.FRAME_H)
    return cap


def _default_mouse():
    from mouse_controller import MouseController          # imported lazily: needs a desktop session
    return MouseController()


# =======================================================================================
# Engine: camera loop + authentication + mouse control (runs in a background thread)
# =======================================================================================
class Engine:
    def __init__(self, camera_factory=None, tracker_factory=None, mouse_factory=None,
                 cfg=None, gesture_mode="rule"):
        self.cfg = cfg or AuthConfig()
        self.camera_factory = camera_factory or _default_camera
        self.tracker_factory = tracker_factory or (lambda: HandTracker(max_hands=2))
        self.mouse_factory = mouse_factory or _default_mouse
        self.gesture_mode = gesture_mode
        self.lock = threading.RLock()
        self.mode_ = "idle"                      # idle | run | enroll
        self.camera = self.tracker = self.mouse = self.classify = None
        self.session, self.enroll = None, None
        self.paused, self.jpeg, self.fps, self.last_gesture = False, None, 0.0, "IDLE"
        self.events = collections.deque(maxlen=50)
        self.stab, self.pin_stab = Stabiliser(), Stabiliser()
        self.pass_fails, self.pass_blocks, self.pass_block_until = 0, 0, 0.0
        self._stop = threading.Event()
        self.thread = None

    # ---------------- lifecycle ----------------
    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True, name="gesture-engine")
        self.thread.start()

    def stop(self):
        self._stop.set()
        if self.thread:
            self.thread.join(timeout=3)
        self._release_hw()

    def _on_event(self, kind, msg):
        self.events.append({"t": time.strftime("%H:%M:%S"), "kind": kind, "msg": msg})

    # ---------------- commands (called from HTTP threads) ----------------
    def _try_profile(self, passphrase):
        """Rate-limited profile decryption -> (profile | None, message)."""
        now = time.monotonic()
        if now < self.pass_block_until:
            return None, f"Too many wrong passphrases - wait {int(self.pass_block_until - now) + 1}s"
        try:
            profile = load_profile(config.PROFILE_PATH, passphrase or "")
        except ProfileError as e:
            if "No owner profile" in str(e):
                return None, str(e)
            self.pass_fails += 1
            log.warning("PROFILE | wrong passphrase (%d)", self.pass_fails)
            self._on_event("FAIL", "wrong passphrase")
            if self.pass_fails >= 3:
                self.pass_fails = 0
                dur = min(30 * 2 ** self.pass_blocks, 600)
                self.pass_blocks += 1
                self.pass_block_until = now + dur
                self._on_event("LOCKOUT", f"passphrase entry blocked for {dur}s")
            return None, str(e)
        self.pass_fails = self.pass_blocks = 0
        return profile, "ok"

    def login(self, passphrase):
        if self.mode_ == "enroll":
            return False, "Finish or cancel enrolment first"
        profile, msg = self._try_profile(passphrase)
        if profile is None:
            return False, msg
        with self.lock:
            self.session = HandAuthSession(profile, self.cfg, on_event=self._on_event)
            self.paused, self.enroll, self.mode_ = False, None, "run"
        self._on_event("INFO", "logged in - camera starting")
        return True, "ok"

    def logout(self):
        with self.lock:
            self.session, self.enroll, self.mode_ = None, None, "idle"
        self._on_event("INFO", "logged out - camera off")

    def lock_now(self):
        with self.lock:
            if self.session:
                self.session.lock("manual lock (dashboard)")

    def set_paused(self, value):
        self.paused = bool(value)

    def enroll_begin(self, new_pass, old_pass=None):
        if len(new_pass or "") < 8:
            return False, "Passphrase must be at least 8 characters"
        if os.path.exists(config.PROFILE_PATH):
            profile, msg = self._try_profile(old_pass)
            if profile is None:
                return False, "Current passphrase is required to replace the existing profile (" + msg + ")"
        with self.lock:
            self.session, self.paused = None, False
            self.enroll = {"pass": new_pass, "pose": 0, "step": "pose", "cur": [], "labels": [],
                           "frames": [], "pin1": None, "rec": SequenceRecorder(self.cfg.pin_length),
                           "msg": "Hold the first pose in front of the camera, then press Capture"}
            self.mode_ = "enroll"
        return True, "ok"

    def enroll_capture(self):
        with self.lock:
            e = self.enroll
            if self.mode_ != "enroll" or not e or e["step"] != "pose":
                return False, "Not waiting for a pose"
            e["step"], e["cur"] = "capturing", []
            e["msg"] = "Hold still and tilt/rotate the hand slightly..."
        return True, "ok"

    def enroll_cancel(self):
        with self.lock:
            self.enroll, self.mode_ = None, "idle"

    # ---------------- status ----------------
    def status(self):
        with self.lock:
            s, e = self.session, self.enroll
            d = {"mode": self.mode_, "profile_exists": os.path.exists(config.PROFILE_PATH),
                 "paused": self.paused, "fps": round(self.fps, 1), "events": list(self.events)[-15:],
                 "pass_block": max(0, int(self.pass_block_until - time.monotonic()))}
            if s:
                dist = s.last_dist
                d.update(state=s.state, message=s.message, control_ok=s.control_ok, frozen=s.frozen,
                         dist=float(dist) if dist is not None and np.isfinite(dist) else None,
                         threshold=float(s.threshold), pin_progress=s.pin.progress, pin_length=s.pin.length,
                         gesture=self.last_gesture if s.state == UNLOCKED else None)   # hidden while locked
            if e:
                i = e["pose"]
                d["enroll"] = {"step": e["step"], "pose": i, "total_poses": len(POSES),
                               "pose_name": POSES[i] if i < len(POSES) else None,
                               "captured": len(e["cur"]), "need": config.ENROLL_FRAMES_PER_POSE,
                               "pin_progress": e["rec"].progress, "pin_length": self.cfg.pin_length,
                               "message": e["msg"]}
            return d

    # ---------------- camera loop ----------------
    def _open(self):
        cam = None
        try:
            cam = self.camera_factory()
            if self.tracker is None:
                self.tracker = self.tracker_factory()
            if self.mode_ == "run" and self.mouse is None:
                self.mouse = self.mouse_factory()
            self.classify = MLGesture() if self.gesture_mode == "ml" else rule_gesture
        except Exception as ex:                      # camera busy, missing model, no display ...
            if cam is not None:
                cam.release()
            self._on_event("ERROR", f"{type(ex).__name__}: {ex}")
            log.error("engine open failed: %s", ex)
            with self.lock:
                self.session, self.enroll, self.mode_ = None, None, "idle"
            return False
        self.camera = cam
        self.stab, self.pin_stab = Stabiliser(), Stabiliser()
        return True

    def _release_hw(self):
        if self.mouse is not None:
            try: self.mouse.release()
            except Exception: pass
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.jpeg = None

    def _loop(self):
        t_prev = time.time()
        while not self._stop.is_set():
            with self.lock:
                mode, session, enroll = self.mode_, self.session, self.enroll
            if mode == "idle":
                self._release_hw(); time.sleep(0.1); continue
            if self.camera is None and not self._open():
                continue
            ok, frame = self.camera.read()
            if not ok:
                time.sleep(0.01); continue
            frame = cv2.flip(frame, 1); h, w = frame.shape[:2]
            res = self.tracker.process_full(frame)
            if res.n >= 1:
                g = self.stab.update(self.classify(res.pts))
                pin_g = self.pin_stab.update(rule_gesture(res.pts))     # PIN always uses rule gestures
                feat = biometric_features(res.world)
            else:
                g, pin_g, feat = self.stab.update("IDLE"), self.pin_stab.update("IDLE"), None
            if mode == "run" and session is not None:
                self._step_run(session, res, feat, g, pin_g, w, h, frame)
            elif mode == "enroll" and enroll is not None:
                self._step_enroll(enroll, res, feat, pin_g, frame)
            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 / max(now - t_prev, 1e-6); t_prev = now
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                self.jpeg = buf.tobytes()

    def _step_run(self, s, res, feat, g, pin_g, w, h, frame):
        state = s.update(res.n, feat, res.label, pin_g if s.state != UNLOCKED else g)
        if s.control_ok and not self.paused:
            self.mouse.act(g, res.pts, w, h)
        else:
            self.mouse.release(); self.mouse.prev_g = g       # no phantom click when control starts
        self.last_gesture = g
        col = (0, 200, 0) if state == UNLOCKED else ((0, 200, 255) if state == AWAIT_PIN else (0, 0, 255))
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), col, 6)
        cv2.putText(frame, "UNLOCKED" if state == UNLOCKED else s.message, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)           # gestures never drawn while locked

    def _step_enroll(self, e, res, feat, pin_g, frame):
        with self.lock:
            if e["step"] == "capturing":
                if res.n == 1:
                    e["cur"].append(feat); e["labels"].append(res.label)
                elif res.n > 1:
                    e["msg"] = "Only ONE hand please"
                if len(e["cur"]) >= config.ENROLL_FRAMES_PER_POSE:
                    e["frames"].append(np.array(e["cur"])); e["cur"] = []; e["pose"] += 1
                    if e["pose"] < len(POSES):
                        e["step"], e["msg"] = "pose", f"Pose {e['pose'] + 1}/{len(POSES)} - press Capture when ready"
                    else:
                        top = collections.Counter(e["labels"]).most_common(1)[0]
                        if top[1] / len(e["labels"]) < 0.9:
                            e.update(pose=0, frames=[], labels=[], step="pose",
                                     msg="Left/Right hand detection was inconsistent - improve lighting and redo the poses")
                        else:
                            e["hand"] = top[0]; e["step"] = "pin1"; e["rec"].reset(pin_g)
                            e["msg"] = f"Now perform your secret sequence of {self.cfg.pin_length} gestures (fist between repeats)"
            elif e["step"] in ("pin1", "pin2"):
                seq = e["rec"].feed(pin_g) if res.n == 1 else None
                if seq:
                    if e["step"] == "pin1":
                        e["pin1"], e["step"] = seq, "pin2"
                        e["msg"] = "Repeat the SAME sequence to confirm"
                    elif seq == e["pin1"] and len(set(seq)) >= 2:
                        profile = build_profile(e["frames"], e["hand"], seq, self.cfg)
                        save_profile(config.PROFILE_PATH, profile, e["pass"], self.cfg.kdf_iterations)
                        self._on_event("INFO", "owner profile enrolled")
                        log.info("ENROLL | new owner profile saved (threshold %.2f)", profile["threshold"])
                        self.enroll, self.mode_ = None, "idle"
                        self.pass_fails = self.pass_blocks = 0
                    else:
                        e["pin1"], e["step"] = None, "pin1"
                        e["msg"] = "Sequences differ (or all identical) - start again"
                    e["rec"].reset(pin_g)
        cv2.putText(frame, "ENROLLING", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)


# =======================================================================================
# HTTP layer
# =======================================================================================
def create_app(engine, token, port):
    app = Flask(__name__, static_folder=None)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {"http://" + h for h in hosts}
    COOKIE = "gm_session"

    def authed():
        return hmac.compare_digest(request.cookies.get(COOKIE, ""), token)

    @app.before_request
    def guard():
        if request.host not in hosts:                       # DNS-rebinding defence
            abort(403)
        if request.path == "/" and hmac.compare_digest(request.args.get("token", ""), token):
            return None                                     # one-time bootstrap link
        if not authed():
            return Response("Not authorised - open the link printed in the terminal.", 401)
        if request.method == "POST":                        # CSRF defence
            if request.headers.get("Origin") and request.headers["Origin"] not in origins:
                abort(403)
            if request.headers.get("X-Requested-With") != "gesture-ui":
                abort(403)
        return None

    @app.after_request
    def headers(r):
        r.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self'; "
                                                "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        r.headers.update({"X-Frame-Options": "DENY", "X-Content-Type-Options": "nosniff",
                          "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"})
        return r

    @app.get("/")
    def index():
        if request.args.get("token"):
            r = redirect("/")
            r.set_cookie(COOKIE, token, httponly=True, samesite="Strict")
            return r
        return send_from_directory(STATIC, "index.html")

    @app.get("/static/<name>")
    def static_files(name):
        if name not in ("app.js", "style.css"):
            abort(404)
        return send_from_directory(STATIC, name)

    def body():
        return request.get_json(silent=True) or {}

    def reply(res):
        ok, msg = res
        return jsonify(ok=ok, message=msg), (200 if ok else 400)

    @app.get("/api/status")
    def status():
        return jsonify(engine.status())

    @app.post("/api/login")
    def login():
        return reply(engine.login(body().get("passphrase", "")))

    @app.post("/api/logout")
    def logout():
        engine.logout(); return jsonify(ok=True)

    @app.post("/api/lock")
    def lock():
        engine.lock_now(); return jsonify(ok=True)

    @app.post("/api/pause")
    def pause():
        engine.set_paused(body().get("paused", False)); return jsonify(ok=True)

    @app.post("/api/enroll/begin")
    def e_begin():
        b = body(); return reply(engine.enroll_begin(b.get("passphrase", ""), b.get("old_passphrase", "")))

    @app.post("/api/enroll/capture")
    def e_capture():
        return reply(engine.enroll_capture())

    @app.post("/api/enroll/cancel")
    def e_cancel():
        engine.enroll_cancel(); return jsonify(ok=True)

    @app.get("/api/log")
    def get_log():
        try:
            with open(config.SECURITY_LOG, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()[-60:]
        except FileNotFoundError:
            lines = []
        return jsonify(lines=[ln.rstrip() for ln in lines])

    @app.get("/video")
    def video():
        def gen():
            last = None
            while True:
                jpg = engine.jpeg
                if jpg is not None and jpg is not last:
                    last = jpg
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                time.sleep(0.03)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--mode", default="rule", choices=["rule", "ml"])
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(config.SECURITY_LOG) or ".", exist_ok=True)
    logging.basicConfig(filename=config.SECURITY_LOG, level=logging.INFO,
                        format="%(asctime)s | %(message)s", datefmt="%F %T")
    token = secrets.token_urlsafe(32)
    engine = Engine(gesture_mode=a.mode)
    engine.start()
    app = create_app(engine, token, a.port)
    url = f"http://127.0.0.1:{a.port}/?token={token}"
    print("\nSecure Gesture Mouse dashboard (local only):\n  " + url + "\nPress Ctrl+C to stop.\n")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        app.run(host="127.0.0.1", port=a.port, threaded=True, debug=False)
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
