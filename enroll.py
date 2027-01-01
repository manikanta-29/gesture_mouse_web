"""Register the OWNER of this laptop.   python enroll.py

1. choose a passphrase (encrypts your profile; needed every time you start secure_main.py)
2. show 5 hand poses to the camera so your hand's proportions are recorded (no images are saved)
3. record a secret gesture sequence (your gesture PIN) twice
Re-running this replaces the old profile.
"""
import getpass, os, sys
from collections import Counter
import cv2, numpy as np
import config
from hand_tracker import HandTracker
from gestures import rule_gesture, Stabiliser
from hand_auth import (AuthConfig, biometric_features, build_profile, save_profile,
                       SequenceRecorder, PIN_GESTURES)

cfg = AuthConfig()
POSES = ["OPEN PALM (fingers spread)", "FIST", "INDEX FINGER UP", "V SIGN (index + middle)",
         "THUMB + INDEX PINCH"]


def ask_passphrase():
    while True:
        p1 = getpass.getpass("Choose a passphrase (min 8 characters): ")
        if len(p1) < 8:
            print("  too short"); continue
        if getpass.getpass("Repeat passphrase: ") != p1:
            print("  they do not match"); continue
        return p1


def hud(frame, lines, color=(0, 255, 0)):
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)


def read(cap, tracker):
    ok, frame = cap.read()
    if not ok:
        return None, None
    frame = cv2.flip(frame, 1)
    return frame, tracker.process_full(frame)


def capture_pose(cap, tracker, name, idx):
    """Wait for SPACE, then collect ENROLL_FRAMES_PER_POSE frames with exactly one hand."""
    feats, labels, started = [], [], False
    while len(feats) < config.ENROLL_FRAMES_PER_POSE:
        frame, res = read(cap, tracker)
        if frame is None:
            continue
        if not started:
            hud(frame, [f"Pose {idx}/{len(POSES)}: {name}", "Press SPACE to start, ESC to abort"])
        else:
            hud(frame, [f"Pose {idx}/{len(POSES)}: {name}",
                        f"Hold it and tilt/rotate slightly...  {len(feats)}/{config.ENROLL_FRAMES_PER_POSE}"])
        if started and res.n == 1:
            feats.append(biometric_features(res.world)); labels.append(res.label)
        elif started and res.n > 1:
            hud(frame, ["", "", "Only ONE hand please"], (0, 0, 255))
        cv2.imshow("Enroll", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == 27:
            sys.exit("Enrollment aborted")
        if k == 32:
            started = True
    return np.array(feats), labels


def record_sequence(cap, tracker, prompt):
    rec, stab, seq = SequenceRecorder(cfg.pin_length), Stabiliser(), None
    while seq is None:
        frame, res = read(cap, tracker)
        if frame is None:
            continue
        g = stab.update(rule_gesture(res.pts)) if res.n == 1 else stab.update("IDLE")
        seq = rec.feed(g)
        hud(frame, [prompt, "Show a FIST between gestures. Progress: " + "* " * rec.progress,
                    "Allowed: " + ", ".join(PIN_GESTURES)])
        cv2.imshow("Enroll", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            sys.exit("Enrollment aborted")
    return seq


def main():
    passphrase = ask_passphrase()
    cap = cv2.VideoCapture(config.CAM_INDEX)
    if not cap.isOpened():
        sys.exit("Cannot open webcam (check CAM_INDEX in config.py)")
    cap.set(3, config.FRAME_W); cap.set(4, config.FRAME_H)
    tracker = HandTracker(max_hands=2)

    pose_frames, all_labels = [], []
    for i, name in enumerate(POSES, 1):
        f, l = capture_pose(cap, tracker, name, i)
        pose_frames.append(f); all_labels += l
    hand, cnt = Counter(all_labels).most_common(1)[0]
    if cnt / len(all_labels) < 0.9:
        sys.exit("Left/Right hand detection was inconsistent - improve lighting and run again")

    while True:
        a = record_sequence(cap, tracker, f"SECRET SEQUENCE: perform {cfg.pin_length} gestures")
        cv2.waitKey(700)
        b = record_sequence(cap, tracker, "Repeat the SAME sequence to confirm")
        if a == b and len(set(a)) >= 2:
            break
        print("Sequences differ (or are all identical) - try again")
    cap.release(); cv2.destroyAllWindows()

    profile = build_profile(pose_frames, hand, a, cfg)
    save_profile(config.PROFILE_PATH, profile, passphrase, cfg.kdf_iterations)
    print(f"\nEnrolled {hand} hand.  Match threshold = {profile['threshold']:.2f}")
    print(f"Encrypted profile saved -> {config.PROFILE_PATH}")
    print("Remember your passphrase and gesture sequence - they cannot be recovered.")


if __name__ == "__main__":
    main()
