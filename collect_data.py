"""Record labelled landmark samples.  Hold a gesture in front of the camera and HOLD its number key.
0 IDLE 1 MOVE 2 LEFT_CLICK 3 RIGHT_CLICK 4 DOUBLE_CLICK 5 DRAG 6 SCROLL | ESC quit"""
import os, csv, cv2
import config
from hand_tracker import HandTracker, features

os.makedirs(os.path.dirname(config.DATA_PATH) or ".", exist_ok=True)
cap, tr = cv2.VideoCapture(config.CAM_INDEX), HandTracker()
new = not os.path.exists(config.DATA_PATH); count = {g: 0 for g in config.GESTURES}
f = open(config.DATA_PATH, "a", newline=""); wr = csv.writer(f)
if new: wr.writerow(["label"] + [f"f{i}" for i in range(42)])
while True:
    ok, frame = cap.read()
    if not ok: continue
    frame = cv2.flip(frame, 1); pts = tr.process(frame)
    k = cv2.waitKey(1) & 0xFF
    if k == 27: break
    if pts is not None and ord('0') <= k <= ord('6'):
        lab = config.GESTURES[k - ord('0')]; wr.writerow([lab] + list(features(pts))); count[lab] += 1
    cv2.putText(frame, " ".join(f"{i}:{c}" for i, c in enumerate(count.values())), (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("Collect", frame)
f.close(); cap.release(); cv2.destroyAllWindows(); print("Samples this session:", count)
