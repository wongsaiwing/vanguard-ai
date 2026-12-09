"""Cross-platform mouse/keyboard automation driver for Cardfight Connect v1.40 (Linux Xvfb xdotool + Windows pyautogui)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .layout import CFCBoardLayout, WindowRect

_XDOTOOL_KEY_MAP: Dict[str, str] = {
    "right": "Right",
    "left": "Left",
    "up": "Up",
    "down": "Down",
    "space": "space",
    "enter": "Return",
    "return": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "backspace": "BackSpace",
    "delete": "Delete",
}


@dataclass
class CFCActionStep:
    """Single atomic desktop action for Cardfight Connect (drag, hotkey, attack ping, or manual checklist)."""

    kind: str  # "drag" | "hover_key" | "key" | "click" | "double_click" | "right_click" | "ping_attack" | "type" | "manual"
    params: Dict[str, Any] = field(default_factory=dict)
    label: str = ""


class CFCWindowsController:
    """Executes calibrated mouse/keyboard sequences inside Cardfight Connect (Windows pyautogui OR Linux Xvfb xdotool)."""

    def __init__(
        self,
        layout: CFCBoardLayout,
        win_rect: Optional[WindowRect] = None,
        action_delay: float = 0.14,
        drag_duration: float = 0.40,
        dry_run: bool = False,
        display: Optional[str] = None,
        backend: Optional[str] = None,
        frame_hold: float = 0.16,
    ) -> None:
        self.layout = layout
        self.win_rect = win_rect or WindowRect(0, 0, 1280, 720)
        self.action_delay = action_delay
        self.drag_duration = drag_duration
        self.frame_hold = frame_hold
        self.dry_run = dry_run
        self.display = display or os.environ.get("DISPLAY")
        if backend is None:
            if sys.platform.startswith("linux") and shutil.which("xdotool"):
                self.backend = "xdotool"
            else:
                self.backend = "pyautogui"
        else:
            self.backend = backend
        self.paused = False
        self.executed_log: List[str] = []

    def _xdo_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        if self.display:
            env["DISPLAY"] = self.display
        return env

    def _xdo(self, *args: str) -> None:
        subprocess.run(
            ["xdotool", *args],
            env=self._xdo_env(),
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _get_pg(self) -> Any:
        import pyautogui

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.04
        return pyautogui

    def move_xy(self, x: int, y: int) -> None:
        if self.dry_run:
            return
        if self.backend == "xdotool":
            self._xdo("mousemove", str(int(x)), str(int(y)))
        else:
            self._get_pg().moveTo(x, y, duration=0.05)

    def click_xy(self, x: int, y: int) -> None:
        """Frame-safe click (mousedown + hold + mouseup) for Unity 6.3 Input System (both GPU & software GL)."""
        if self.dry_run:
            return
        if self.backend == "xdotool":
            self._xdo("mousemove", str(int(x)), str(int(y)))
            time.sleep(self.frame_hold)
            self._xdo("mousedown", "1")
            time.sleep(self.frame_hold)
            self._xdo("mouseup", "1")
        else:
            self._get_pg().click(x, y)

    def double_click_xy(self, x: int, y: int) -> None:
        if self.dry_run:
            return
        if self.backend == "xdotool":
            self.move_xy(x, y)
            time.sleep(self.frame_hold)
            self.press_key("a")  # Verified CFC shortcut: 'a' = Double Click on hovered card/deck!
        else:
            self._get_pg().doubleClick(x, y)

    def right_click_xy(self, x: int, y: int) -> None:
        if self.dry_run:
            return
        if self.backend == "xdotool":
            self._xdo("mousemove", str(int(x)), str(int(y)))
            time.sleep(self.frame_hold)
            self._xdo("mousedown", "3")
            time.sleep(self.frame_hold)
            self._xdo("mouseup", "3")
        else:
            self._get_pg().rightClick(x, y)

    def drag_xy(self, x1: int, y1: int, x2: int, y2: int, steps: int = 6) -> None:
        """Smooth frame-safe drag verified live on Unity 6.3 Cardfight Connect Linux (both GPU & software GL)."""
        if self.dry_run:
            return
        if self.backend == "xdotool":
            self._xdo("mousemove", str(int(x1)), str(int(y1)))
            time.sleep(max(0.20, self.frame_hold * 2.0))
            self._xdo("mousedown", "1")
            time.sleep(max(0.18, self.frame_hold * 1.6))
            dt = max(0.06, self.drag_duration / max(1, steps))
            for i in range(1, steps + 1):
                t = i / steps
                xi = int(round(x1 + (x2 - x1) * t))
                yi = int(round(y1 + (y2 - y1) * t))
                self._xdo("mousemove", str(xi), str(yi))
                time.sleep(dt)
            time.sleep(max(0.18, self.frame_hold * 1.6))
            self._xdo("mouseup", "1")
        else:
            pg = self._get_pg()
            pg.moveTo(x1, y1, duration=0.06)
            pg.dragTo(x2, y2, duration=self.drag_duration, button="left")

    def press_key(self, key: str) -> None:
        """Frame-safe keypress (keydown + hold + keyup) so Unity Input System never misses keys at any FPS."""
        if self.dry_run:
            return
        if self.backend == "xdotool":
            keysym = _XDOTOOL_KEY_MAP.get(key.lower(), key)
            self._xdo("keydown", "--clearmodifiers", keysym)
            time.sleep(self.frame_hold)
            self._xdo("keyup", "--clearmodifiers", keysym)
        else:
            self._get_pg().press(key)

    def paste_text(self, text: str, clear_first: bool = True, enter: bool = False) -> None:
        """Paste exact text into Unity text inputs via xclip + Ctrl+V (100% immune to Shift-key drops!)."""
        if self.dry_run:
            return
        if self.backend == "xdotool" and shutil.which("xclip"):
            subprocess.run(
                ["xclip", "-selection", "clipboard"],
                input=text.encode("utf-8"),
                env=self._xdo_env(),
                check=False,
            )
            if clear_first:
                self._xdo("key", "ctrl+a")
                time.sleep(0.08)
                self._xdo("key", "BackSpace")
                time.sleep(0.08)
            self._xdo("key", "ctrl+v")
            time.sleep(max(0.12, self.frame_hold))
            if enter:
                self.press_key("enter")
        else:
            self.type_text(text, enter=enter)

    def type_text(self, text: str, enter: bool = False) -> None:
        if self.dry_run:
            return
        if self.backend == "xdotool":
            if shutil.which("xclip"):
                self.paste_text(text, clear_first=False, enter=enter)
            else:
                self._xdo("type", "--delay", "25", "--clearmodifiers", text)
                if enter:
                    time.sleep(0.08)
                    self.press_key("enter")
        else:
            pg = self._get_pg()
            pg.write(text, interval=0.012)
            if enter:
                pg.press("enter")

    def _resolve_point(self, ref: Any) -> Tuple[int, int]:
        if isinstance(ref, tuple) and len(ref) == 2 and isinstance(ref[0], int):
            return ref
        if isinstance(ref, dict) and "hand_index" in ref:
            return self.layout.hand_card_point(
                int(ref["hand_index"]),
                int(ref.get("hand_size", 5)),
                self.win_rect,
            )
        if isinstance(ref, str):
            return self.layout.point(ref, self.win_rect)
        raise ValueError(f"Unsupported point spec: {ref!r}")

    def execute_steps(self, steps: List[CFCActionStep]) -> bool:
        """Run a list of `CFCActionStep`s. Stops immediately if `paused` or a `manual` checkpoint is reached."""
        if self.paused:
            return False

        for step in steps:
            if self.paused:
                return False
            if step.kind == "manual":
                self.executed_log.append(f"[MANUAL] {step.label}")
                return False

            p = step.params
            if step.kind == "drag":
                x1, y1 = self._resolve_point(p["src"])
                x2, y2 = self._resolve_point(p["dst"])
                self.executed_log.append(f"DRAG ({x1},{y1}) -> ({x2},{y2}) | {step.label}")
                self.drag_xy(x1, y1, x2, y2)

            elif step.kind == "hover_key":
                # Verified CFC v1.29/v1.30 shortcut: hover hand card + 'g' moves straight to Guardian Circle!
                x, y = self._resolve_point(p["target"])
                key = str(p["key"])
                self.executed_log.append(f"HOVER ({x},{y}) + KEY '{key}' | {step.label}")
                self.move_xy(x, y)
                if not self.dry_run:
                    time.sleep(0.05)
                self.press_key(key)

            elif step.kind == "key":
                # Verified CFC v1.29 shortcut: 'right' / 'left' arrows step through Fight Phases!
                key = str(p["key"])
                self.executed_log.append(f"KEY '{key}' | {step.label}")
                self.press_key(key)

            elif step.kind == "click":
                x, y = self._resolve_point(p["target"])
                self.executed_log.append(f"CLICK ({x},{y}) | {step.label}")
                self.click_xy(x, y)

            elif step.kind == "double_click":
                x, y = self._resolve_point(p["target"])
                self.executed_log.append(f"DBLCLICK ({x},{y}) | {step.label}")
                self.double_click_xy(x, y)

            elif step.kind == "right_click":
                x, y = self._resolve_point(p["target"])
                self.executed_log.append(f"RCLICK ({x},{y}) | {step.label}")
                self.right_click_xy(x, y)

            elif step.kind == "type":
                txt = str(p.get("text", ""))
                self.executed_log.append(f"TYPE '{txt}' | {step.label}")
                self.type_text(txt, enter=bool(p.get("enter", False)))

            elif step.kind == "ping_attack":
                # Verified CFC v1.27+ shortcut: Space-ping attacker -> Space-ping opponent target (auto-sets guard target!)
                ax, ay = self._resolve_point(p["attacker"])
                tx, ty = self._resolve_point(p["target"])
                self.executed_log.append(f"PING_ATTACK ({ax},{ay}) -> ({tx},{ty}) | {step.label}")
                self.move_xy(ax, ay)
                self.press_key("space")
                if not self.dry_run:
                    time.sleep(0.10)
                self.move_xy(tx, ty)
                self.press_key("space")
                if p.get("boost_zone"):
                    bx, by = self._resolve_point(p["boost_zone"])
                    if not self.dry_run:
                        time.sleep(0.08)
                    self.move_xy(bx, by)
                    self.press_key("space")

            if not self.dry_run and self.action_delay > 0:
                time.sleep(self.action_delay)

        return True


CFCDesktopController = CFCWindowsController

