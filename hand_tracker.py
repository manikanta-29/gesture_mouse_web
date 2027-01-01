"""MediaPipe wrapper: webcam frame -> 21 hand landmarks -> normalised feature vector."""
from collections import namedtuple
import cv2, numpy as np

# pts: (21,3) image-normalised | world: (21,3) metric hand-centred | label: "Left"/"Right" | n: hands seen
HandResult = namedtuple("HandResult", "pts world label n")

class HandTracker:
    def __init__(self, conf=0.7, max_hands=1):
        import mediapipe as mp
        self.mp_hands, self.draw = mp.solutions.hands, mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(max_num_hands=max_hands, min_detection_confidence=conf,
                                         min_tracking_confidence=conf)

    def process(self, frame_bgr):
        res = self.hands.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not res.multi_hand_landmarks:
            return None
        lm = res.multi_hand_landmarks[0]
        self.draw.draw_landmarks(frame_bgr, lm, self.mp_hands.HAND_CONNECTIONS)
        return np.array([[p.x, p.y, p.z] for p in lm.landmark])   # (21, 3)

    def process_full(self, frame_bgr):
        """Like process() but also returns world landmarks, handedness and how many hands are visible.
        Use max_hands=2 so a second (unknown) hand can be detected."""
        res = self.hands.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not res.multi_hand_landmarks:
            return HandResult(None, None, None, 0)
        for lm in res.multi_hand_landmarks:
            self.draw.draw_landmarks(frame_bgr, lm, self.mp_hands.HAND_CONNECTIONS)
        lm = res.multi_hand_landmarks[0]
        pts = np.array([[p.x, p.y, p.z] for p in lm.landmark])
        world = np.array([[p.x, p.y, p.z] for p in res.multi_hand_world_landmarks[0].landmark])
        label = res.multi_handedness[0].classification[0].label
        return HandResult(pts, world, label, len(res.multi_hand_landmarks))

def hand_size(pts):
    return np.linalg.norm(pts[0, :2] - pts[9, :2]) + 1e-6          # wrist -> middle MCP

def features(pts):
    """Translation- and scale-invariant 42-D feature vector (x,y relative to wrist / hand size)."""
    rel = (pts[:, :2] - pts[0, :2]) / hand_size(pts)
    return rel.flatten()
