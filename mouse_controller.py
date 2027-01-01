"""Turns stable gestures into OS mouse actions (PyAutoGUI)."""
import time, pyautogui
import config
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

class MouseController:
    def __init__(self):
        self.sw, self.sh = pyautogui.size()
        self.x, self.y = pyautogui.position()
        self.last_click, self.dragging, self.prev_g = 0.0, False, "IDLE"
        self.scroll_anchor = None
        self.actions = 0                      # counts click/drag/scroll actions for metrics

    def _target(self, nx, ny, w, h):
        m = config.FRAME_MARGIN
        px, py = nx * w, ny * h
        tx = min(max((px - m) / (w - 2 * m), 0), 1) * self.sw
        ty = min(max((py - m) / (h - 2 * m), 0), 1) * self.sh
        return tx, ty

    def _move(self, nx, ny, w, h):
        tx, ty = self._target(nx, ny, w, h)
        nx_ = self.x + (tx - self.x) * config.SMOOTH_ALPHA
        ny_ = self.y + (ty - self.y) * config.SMOOTH_ALPHA
        if abs(nx_ - self.x) > config.MOVE_DEADZONE or abs(ny_ - self.y) > config.MOVE_DEADZONE:
            self.x, self.y = nx_, ny_
            pyautogui.moveTo(self.x, self.y)

    def _click_ok(self):
        return time.time() - self.last_click > config.CLICK_COOLDOWN

    def act(self, gesture, pts, w, h):
        """Edge-triggered clicks (fire once on entering the gesture), continuous move/drag/scroll."""
        entered = gesture != self.prev_g
        idx = pts[8]
        if gesture == "MOVE":
            self._move(idx[0], idx[1], w, h)
        elif gesture == "DRAG":
            mx, my = (pts[4][0] + idx[0]) / 2, (pts[4][1] + idx[1]) / 2
            if not self.dragging:
                pyautogui.mouseDown(); self.dragging = True; self.actions += 1
            self._move(mx, my, w, h)
        elif gesture == "SCROLL":
            cy = pts[9][1]
            if entered or self.scroll_anchor is None: self.scroll_anchor = cy
            off = self.scroll_anchor - cy
            if abs(off) > config.SCROLL_DEADZONE:
                pyautogui.scroll(int(off * config.SCROLL_GAIN)); self.actions += 1
        elif entered and self._click_ok():
            if gesture == "LEFT_CLICK":    pyautogui.click(); self.actions += 1
            elif gesture == "RIGHT_CLICK": pyautogui.rightClick(); self.actions += 1
            elif gesture == "DOUBLE_CLICK":pyautogui.doubleClick(); self.actions += 1
            if gesture in ("LEFT_CLICK", "RIGHT_CLICK", "DOUBLE_CLICK"): self.last_click = time.time()
        if gesture != "DRAG" and self.dragging:
            pyautogui.mouseUp(); self.dragging = False
        if gesture != "SCROLL": self.scroll_anchor = None
        self.prev_g = gesture

    def release(self):
        if self.dragging: pyautogui.mouseUp(); self.dragging = False
