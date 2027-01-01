# Gesture Mouse Web

Control the mouse with webcam gestures and manage enrollment, locking and live preview from a local Flask dashboard.

## Browser regression tests

[Playwright tests](browser_ui.py) render the real HTML, JavaScript and CSS at 1440 × 900 and a touch-enabled 390 × 844 viewport. The status endpoint is simulated. Tests switch between login and enrolment, check the lock countdown and event list, and verify that idle mode leaves the video source unset. No webcam, mouse automation or real passphrases are involved.

Run `python -m pip install playwright`, `python -m playwright install chromium` and `python browser_ui.py`. The smaller viewport exercises mobile web layout only.

## Windows setup

Use 64-bit Python 3.12 and run these commands from the project folder in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_hand_auth.py
.\.venv\Scripts\python.exe test_web.py
.\.venv\Scripts\python.exe server.py
```

Open the link printed by the server. Choose enrollment on first use. Keep your passphrase private. The default rule-based mode works without training a model.

Hand shape matching is experimental. Similar hands can pass the biometric check. Keep the gesture PIN enabled and use your operating system lock when away.

## Quick start (secured)
    python enroll.py                 # once: passphrase + 5 poses of YOUR hand + secret gesture sequence
    python secure_main.py            # daily use: passphrase -> show hand -> enter gesture PIN -> control
    python secure_main.py --mode ml  # same, with the ML gesture classifier
    python test_hand_auth.py         # camera-free tests of the security logic

The original unsecured `python main.py` still works but anyone's hand can control the cursor - use secure_main.py.


## Web dashboard (local web app)
    pip install -r requirements.txt
    python server.py                 # opens http://127.0.0.1:8765 in your browser (use the link printed in the terminal)
    python test_web.py               # camera-free tests of the web layer

The page is only the *control panel* (enrol, log in, live preview, lock / pause, security events).
Camera, hand tracking, authentication and mouse control run in the Python process on your laptop, because a web page
cannot move the operating-system cursor. The server listens on 127.0.0.1 only, uses a per-run access token ->
HttpOnly SameSite=Strict cookie, checks Host / Origin / a custom header on every POST, and sends a strict CSP.
The camera is on only while you are logged in or enrolling. Replacing the profile needs the current passphrase.
**Never** expose this server to the internet (no port-forwarding, no 0.0.0.0, no tunnels): it controls your mouse.

Make it a double-click app (optional): `pip install pyinstaller` then
`pyinstaller --onefile --add-data "static;static" server.py` (use `:` instead of `;` on macOS/Linux).

## How unlocking works
1. Start `secure_main.py`, type your passphrase (decrypts your profile).
2. Show your enrolled hand for ~1 s            -> "Hand verified".
3. Show a FIST, then perform your secret gesture sequence (fist between repeated gestures).
4. Cursor control is enabled. Gesture names are hidden on screen while locked.

## What keeps it locked
| Situation | Result |
|---|---|
| Different hand shown | stays locked, event logged |
| Owner's hand swapped for another while unlocked | control stops within a few frames, hard lock |
| Two hands visible | control frozen; hard lock after 5 s |
| Owner leaves camera > 10 s | soft lock: re-unlock by hand only, within 45 s; after that PIN needed |
| No gesture activity for 120 s | hard lock (PIN needed) |
| Press `l` | hard lock now |
| 3 wrong gesture PINs | lockout 30 s, then 60 s, 120 s ... (max 10 min) |
| Edited / wrong-passphrase profile file | refuses to start |

Keys: ESC/q quit, p pause, l lock now, f mark false action.
Audit trail: `logs/security.log`. No camera images are ever stored.

## Tuning (hand_auth.AuthConfig)
The on-screen line `hand match X (limit Y)` shows how close the current hand is to yours (lower = closer).
**Test it with 2-3 other people's hands.** If a stranger's value is below the limit, make matching stricter:
lower `thresh_margin` / `min_thresh` / `std_floor`. If YOUR hand is rejected, raise them or re-run enroll.py
in better light. Soft re-lock can be disabled with `soft_lock_skips_pin=False`; `pin_length` up to 6.

## For other developers: use hand_auth.py in your own app
    from hand_auth import *
    profile = load_profile("owner.enc", passphrase)
    session = HandAuthSession(profile, AuthConfig(), on_event=lambda kind, msg: print(kind, msg))
    # every frame:
    session.update(n_hands, biometric_features(world_landmarks), "Right", stabilised_gesture)
    if session.control_ok:
        ...  # act on the hand
No OpenCV / PyAutoGUI dependency - it works with any hand-tracking source that provides 21 metric 3-D landmarks.

## Honest limits
* This protects *gesture control*. Someone at your keyboard/trackpad can still use the laptop and can quit the app -
  keep your normal OS lock screen / login password.
* Hand-proportion biometrics from a webcam are weaker than fingerprint / Windows Hello: similar hands (e.g. siblings)
  may match, and a video replay of your hand could in principle fool the biometric step. The gesture PIN, continuous
  re-checking, lockouts and the encrypted profile are what add real strength. Do not use it to guard sensitive systems alone.
* The lockout counter resets if the program is restarted.

## Original (unsecured) pipeline
    python main.py                 # rule-based mode
    python collect_data.py         # record samples (keys 0-6)
    python train_model.py          # accuracy/precision/recall/F1, saves model
    python main.py --mode ml
Gestures: index up=MOVE | V sign=LEFT CLICK | index+pinky=RIGHT CLICK | 3 fingers=DOUBLE CLICK |
thumb-index pinch (hold)=DRAG & DROP | open palm + move hand up/down=SCROLL | fist=IDLE
