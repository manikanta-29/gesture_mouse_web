"""Secured Gesture Mouse -  python secure_main.py [--mode rule|ml]
Only the enrolled owner's hand (+ secret gesture sequence) can move the cursor.
Keys: ESC/q quit | p pause control | l lock now | f mark a FALSE action (for evaluation)"""
import argparse, csv, getpass, logging, os, sys, time
import cv2, numpy as np
import config
from hand_tracker import HandTracker
from gestures import rule_gesture, MLGesture, Stabiliser
from mouse_controller import MouseController
from hand_auth import (AuthConfig, HandAuthSession, ProfileError, biometric_features, load_profile,
                       LOCKED, AWAIT_PIN, UNLOCKED, LOCKOUT)

ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="rule", choices=["rule", "ml"])
mode = ap.parse_args().mode

# ---- audit log -------------------------------------------------------------------------
os.makedirs(os.path.dirname(config.SECURITY_LOG) or ".", exist_ok=True)
logging.basicConfig(filename=config.SECURITY_LOG, level=logging.INFO,
                    format="%(asctime)s | %(message)s", datefmt="%F %T")

# ---- unlock the encrypted owner profile (3 passphrase attempts) -------------------------
profile = None
for attempt in range(3):
    try:
        profile = load_profile(config.PROFILE_PATH, getpass.getpass("Passphrase: "))
        break
    except ProfileError as e:
        logging.warning("PROFILE | %s", e)
        print(e)
        if "enroll" in str(e) or "corrupted" in str(e):
            break
if profile is None:
    sys.exit("Access denied.")

cfg = AuthConfig()
session = HandAuthSession(profile, cfg)
logging.info("START | secure gesture mouse started (mode=%s)", mode)

classify = MLGesture() if mode == "ml" else rule_gesture
cap = cv2.VideoCapture(config.CAM_INDEX)
if not cap.isOpened(): sys.exit("Cannot open webcam (check CAM_INDEX in config.py)")
cap.set(3, config.FRAME_W); cap.set(4, config.FRAME_H)
tracker, stab, pin_stab, mouse = HandTracker(max_hands=2), Stabiliser(), Stabiliser(), MouseController()
paused, false_actions, lat, t_prev = False, 0, [], time.time()
COLORS = {UNLOCKED: (0, 255, 0), AWAIT_PIN: (0, 200, 255), LOCKED: (0, 0, 255), LOCKOUT: (0, 0, 255)}

while True:
    ok, frame = cap.read()
    if not ok: continue
    t0 = time.perf_counter()
    frame = cv2.flip(frame, 1); h, w = frame.shape[:2]
    m = config.FRAME_MARGIN
    res = tracker.process_full(frame)
    if res.n >= 1:
        g = stab.update(classify(res.pts))
        pin_g = pin_stab.update(rule_gesture(res.pts))          # the PIN always uses rule gestures
        feat = biometric_features(res.world)
    else:
        g, pin_g, feat = stab.update("IDLE"), pin_stab.update("IDLE"), None

    # PIN entry reads rule gestures, unlocked control reads the selected classifier
    state = session.update(res.n, feat, res.label, pin_g if session.state != UNLOCKED else g)

    if session.control_ok and not paused:
        mouse.act(g, res.pts, w, h)
    else:
        mouse.release(); mouse.prev_g = g          # never fire a click "on entry" at unlock time

    lat.append((time.perf_counter() - t0) * 1000)
    fps = 1 / max(time.time() - t_prev, 1e-6); t_prev = time.time()
    col = COLORS[state]
    if state == UNLOCKED:
        cv2.rectangle(frame, (m, m), (w - m, h - m), (255, 0, 255), 2)
        txt = f"{mode.upper()} | {g} | FPS {fps:.0f} | {'PAUSED' if paused else 'ACTIVE'}"
    else:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), col, 6)
        txt = session.message                                   # gestures are hidden while locked
        if state == AWAIT_PIN:
            txt += f"  [{'* ' * session.pin.progress}{'_ ' * (session.pin.length - session.pin.progress)}]"
    cv2.putText(frame, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    if session.last_dist is not None and np.isfinite(session.last_dist):
        cv2.putText(frame, f"hand match {session.last_dist:.2f} (limit {session.threshold:.2f})",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    cv2.imshow("Secure Gesture Mouse", frame)
    k = cv2.waitKey(1) & 0xFF
    if k in (27, ord('q')): break
    if k == ord('p'): paused = not paused
    if k == ord('l'): session.lock("manual lock (keyboard)")
    if k == ord('f'): false_actions += 1

cap.release(); mouse.release(); cv2.destroyAllWindows()
logging.info("STOP | secure gesture mouse closed")
if lat:
    n = mouse.actions
    rate = false_actions / n * 100 if n else 0.0
    print(f"Frames {len(lat)} | mean latency {np.mean(lat):.1f} ms | p95 {np.percentile(lat,95):.1f} ms")
    print(f"Actions {n} | false actions {false_actions} | false-action rate {rate:.1f}%")
    new = not os.path.exists("logs/session_metrics.csv")
    with open("logs/session_metrics.csv", "a", newline="") as f:
        wr = csv.writer(f)
        if new: wr.writerow(["time", "mode", "frames", "mean_latency_ms", "p95_ms", "actions", "false_actions"])
        wr.writerow([time.strftime("%F %T"), mode + "+auth", len(lat), f"{np.mean(lat):.1f}",
                     f"{np.percentile(lat,95):.1f}", n, false_actions])
