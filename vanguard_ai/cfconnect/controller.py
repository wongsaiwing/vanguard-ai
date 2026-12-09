"""Safe Windows mouse/keyboard automation driver for Cardfight Connect v1.40 using verified CFC shortcuts."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .layout import CFCBoardLayout, WindowRect


@dataclass
class CFCActionStep:
    """Single atomic desktop action for Cardfight Connect (drag, hotkey, attack ping, or manual checklist)."""

    kind: str  # "drag" | "hover_key" | "key" | "click" | "right_click" | "ping_attack" | "manual"
    params: Dict[str, Any] = field(default_factory=dict)
    label: str = ""


class CFCWindowsController:
    """Executes calibrated mouse/keyboard sequences inside `Cardfight Connect.exe` with instant F12 pause safety."""

    def __init__(
        self,
        layout: CFCBoardLayout,
        win_rect: Optional[WindowRect] = None,
        action_delay: float = 0.14,
        drag_duration: float = 0.22,
        dry_run: bool = False,
    ) -> None:
        self.layout = layout
        self.win_rect = win_rect or WindowRect(0, 0, 1280, 720)
        self.action_delay = action_delay
        self.drag_duration = drag_duration
        self.dry_run = dry_run
        self.paused = False
        self.executed_log: List[str] = []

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

        pg = None
        if not self.dry_run:
            import pyautogui

            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.04
            pg = pyautogui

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
                if pg is not None:
                    pg.moveTo(x1, y1, duration=0.06)
                    pg.dragTo(x2, y2, duration=self.drag_duration, button="left")

            elif step.kind == "hover_key":
                # Verified CFC v1.29/v1.30 shortcut: hover hand card + 'g' moves straight to Guardian Circle!
                x, y = self._resolve_point(p["target"])
                key = str(p["key"])
                self.executed_log.append(f"HOVER ({x},{y}) + KEY '{key}' | {step.label}")
                if pg is not None:
                    pg.moveTo(x, y, duration=0.06)
                    time.sleep(0.05)
                    pg.press(key)

            elif step.kind == "key":
                # Verified CFC v1.29 shortcut: 'right' / 'left' arrows step through Fight Phases!
                key = str(p["key"])
                self.executed_log.append(f"KEY '{key}' | {step.label}")
                if pg is not None:
                    pg.press(key)

            elif step.kind == "click":
                x, y = self._resolve_point(p["target"])
                self.executed_log.append(f"CLICK ({x},{y}) | {step.label}")
                if pg is not None:
                    pg.click(x, y)

            elif step.kind == "right_click":
                x, y = self._resolve_point(p["target"])
                self.executed_log.append(f"RCLICK ({x},{y}) | {step.label}")
                if pg is not None:
                    pg.rightClick(x, y)

            elif step.kind == "ping_attack":
                # Verified CFC v1.27+ shortcut: Space-ping attacker -> Space-ping opponent target (auto-sets guard target!)
                ax, ay = self._resolve_point(p["attacker"])
                tx, ty = self._resolve_point(p["target"])
                self.executed_log.append(f"PING_ATTACK ({ax},{ay}) -> ({tx},{ty}) | {step.label}")
                if pg is not None:
                    pg.moveTo(ax, ay, duration=0.06)
                    pg.press("space")
                    time.sleep(0.10)
                    pg.moveTo(tx, ty, duration=0.08)
                    pg.press("space")
                    if p.get("boost_zone"):
                        bx, by = self._resolve_point(p["boost_zone"])
                        time.sleep(0.08)
                        pg.moveTo(bx, by, duration=0.06)
                        pg.press("space")

            if not self.dry_run and self.action_delay > 0:
                time.sleep(self.action_delay)

        return True
