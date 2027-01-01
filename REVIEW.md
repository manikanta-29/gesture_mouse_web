# Gesture Mouse · Verification guide

The webcam supplies landmarks. Gesture rules or a trained model translate movement into mouse commands. The local dashboard exposes enrollment and control state. Keep physical mouse access available when testing.

## Start without a camera

After the [Windows setup](README.md), run the following in the activated Python environment.

```sh
python test_hand_auth.py
python test_web.py
```

Read the [authentication tests](test_hand_auth.py) and [web checks](test_web.py) before starting [the server](server.py). These checks do not measure tracking accuracy or the usability of physical gestures.

## Manual checks

| Condition | Expected behavior to verify |
| --- | --- |
| Dashboard starts locked | No unintended cursor movement |
| Hand leaves the frame | Control stops safely |
| Wrong gesture PIN | Control stays locked |
| Lighting changes | Note false activations and missed commands |
| Local preview closes | Verify camera release and restart behavior |

Run each condition repeatedly. Separate unrecognized gestures from incorrect commands and record the lighting, camera and control mode. Keep all enrollment data private. Experimental hand matching is unsuitable as a replacement for an operating-system lock.
