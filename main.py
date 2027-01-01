"""Run the gesture mouse.  python main.py [--mode rule|ml]
Keys: ESC/q quit | p pause/resume control | f mark a FALSE action (for evaluation)"""
import argparse, time, csv, os
import cv2, numpy as np
import config
from hand_tracker import HandTracker
from gestures import rule_gesture, MLGesture, Stabiliser
from mouse_controller import MouseController

ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="rule", choices=["rule", "ml"])
mode = ap.parse_args().mode
classify = MLGesture() if mode == "ml" else rule_gesture

cap = cv2.VideoCapture(config.CAM_INDEX)
if not cap.isOpened(): raise SystemExit("Cannot open webcam (check CAM_INDEX in config.py)")
cap.set(3, config.FRAME_W); cap.set(4, config.FRAME_H)
tracker, stab, mouse = HandTracker(), Stabiliser(), MouseController()
paused, false_actions, lat, t_prev = False, 0, [], time.time()

while True:
    ok, frame = cap.read()
    if not ok: continue
    t0 = time.perf_counter()
    frame = cv2.flip(frame, 1); h, w = frame.shape[:2]
    m = config.FRAME_MARGIN
    cv2.rectangle(frame, (m, m), (w - m, h - m), (255, 0, 255), 2)
    pts = tracker.process(frame)
    if pts is not None:
        g = stab.update(classify(pts))
        if not paused: mouse.act(g, pts, w, h)
    else:
        g = stab.update("IDLE"); mouse.release()
    lat.append((time.perf_counter() - t0) * 1000)
    fps = 1 / max(time.time() - t_prev, 1e-6); t_prev = time.time()
    cv2.putText(frame, f"{mode.upper()} | {g} | FPS {fps:.0f} | {'PAUSED' if paused else 'ACTIVE'}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("Gesture Mouse", frame)
    k = cv2.waitKey(1) & 0xFF
    if k in (27, ord('q')): break
    if k == ord('p'): paused = not paused
    if k == ord('f'): false_actions += 1

cap.release(); mouse.release(); cv2.destroyAllWindows()
if lat:
    n = mouse.actions
    rate = false_actions / n * 100 if n else 0.0
    print(f"Frames {len(lat)} | mean latency {np.mean(lat):.1f} ms | p95 {np.percentile(lat,95):.1f} ms")
    print(f"Actions {n} | false actions {false_actions} | false-action rate {rate:.1f}%")
    new = not os.path.exists("logs/session_metrics.csv")
    with open("logs/session_metrics.csv", "a", newline="") as f:
        wr = csv.writer(f)
        if new: wr.writerow(["time", "mode", "frames", "mean_latency_ms", "p95_ms", "actions", "false_actions"])
        wr.writerow([time.strftime("%F %T"), mode, len(lat), f"{np.mean(lat):.1f}",
                     f"{np.percentile(lat,95):.1f}", n, false_actions])
