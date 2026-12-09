"""Board geometry, 6-click calibration, and Windows window-bounds detection for Cardfight Connect v1.40."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

DEFAULT_LAYOUT_PATH = Path.home() / ".vanguard_ai" / "cfc_layout.json"


@dataclass
class WindowRect:
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


def _default_normalized_zones() -> Dict[str, Tuple[float, float]]:
    """Exact normalized (x, y) coordinates live-verified on native Cardfight Connect v1.40 (1280x720)."""
    return {
        # Own 6 unit circles (3D perspective playmat, live-verified at 1280x720!)
        "VC": (802 / 1280, 412 / 720),
        "FL": (692 / 1280, 412 / 720),
        "FR": (914 / 1280, 412 / 720),
        "BL": (680 / 1280, 525 / 720),
        "BC": (802 / 1280, 525 / 720),
        "BR": (926 / 1280, 525 / 720),
        # Opponent 6 unit circles (upper mirror in perspective)
        "OPP_VC": (802 / 1280, 240 / 720),
        "OPP_FL": (895 / 1280, 240 / 720),
        "OPP_FR": (709 / 1280, 240 / 720),
        "OPP_BL": (886 / 1280, 178 / 720),
        "OPP_BC": (802 / 1280, 178 / 720),
        "OPP_BR": (718 / 1280, 178 / 720),
        # Shared center zones & match buttons
        "GC": (802 / 1280, 322 / 720),
        "TRIGGER_OWN": (571 / 1280, 398 / 720),
        "TRIGGER_OPP": (555 / 1280, 305 / 720),
        "PHASE_PREV": (585 / 1280, 350 / 720),
        "PHASE_CUR": (655 / 1280, 350 / 720),
        "PHASE_NEXT": (724 / 1280, 350 / 720),
        "GUARD_OK": (904 / 1280, 297 / 720),
        "FRONT_POWER": (1002 / 1280, 297 / 720),
        "TOOLBOX": (486 / 1280, 217 / 720),
        # Own right-side stacks (Deck, Ride Deck, Drop, Order, Gauge, Bind)
        "DECK": (1018 / 1280, 405 / 720),
        "RIDE_DECK": (1078 / 1280, 398 / 720),
        "DROP": (1038 / 1280, 518 / 720),
        "SOUL": (802 / 1280, 442 / 720),
        "ORDER_ZONE": (1001 / 1280, 338 / 720),
        "AUTOMOD_GAUGE": (1096 / 1280, 466 / 720),
        "BIND": (1112 / 1280, 540 / 720),
        # Own Energy Crest (+1/-1/-3 buttons) & Damage Zone
        "ENERGY_CREST": (896 / 1280, 336 / 720),
        "ENERGY_PLUS1": (939 / 1280, 323 / 720),
        "ENERGY_MINUS1": (939 / 1280, 339 / 720),
        "ENERGY_MINUS3": (939 / 1280, 354 / 720),
        "DAMAGE": (546 / 1280, 505 / 720),
        # Opponent side stacks
        "OPP_DAMAGE": (972 / 1280, 198 / 720),
        "OPP_DECK": (620 / 1280, 232 / 720),
        "OPP_DROP": (568 / 1280, 198 / 720),
        # Hand fan anchors (5-card centers verified at 602, 702, 802, 902, 1002; y=655)
        "HAND_LEFT": (510 / 1280, 655 / 720),
        "HAND_RIGHT": (1094 / 1280, 655 / 720),
        # Left-side Multiplayer Chat / Card-Info panel anchors (x=100..423)
        "CARD_TAB": (180 / 1280, 696 / 720),
        "CHAT_TAB": (340 / 1280, 696 / 720),
        "CHAT_INPUT": (260 / 1280, 668 / 720),
        "CHAT_LOG_TL": (105 / 1280, 315 / 720),
        "CHAT_LOG_BR": (418 / 1280, 645 / 720),
    }


@dataclass
class CFCBoardLayout:
    """Normalized [0..1] layout profile for Cardfight Connect, adaptable to any window resolution."""

    zones: Dict[str, Tuple[float, float]] = field(default_factory=_default_normalized_zones)
    card_box_w: float = 0.068   # Normalized crop width of a standing unit card
    card_box_h: float = 0.135   # Normalized crop height of a standing unit card
    calibrated: bool = False

    def point(self, zone_name: str, win: WindowRect) -> Tuple[int, int]:
        nx, ny = self.zones[zone_name]
        return (int(round(win.left + nx * win.width)), int(round(win.top + ny * win.height)))

    def hand_card_point(self, hand_index: int, hand_size: int, win: WindowRect) -> Tuple[int, int]:
        """Compute exact screen center for card `hand_index` in CFC's bottom hand row (verified at 1280x720)."""
        lx, ly = self.zones["HAND_LEFT"]
        rx, ry = self.zones["HAND_RIGHT"]
        n = max(1, hand_size)
        idx = max(0, min(n - 1, hand_index))
        cx = 0.5 * (lx + rx)
        cy = 0.5 * (ly + ry)
        if n == 1:
            nx = cx
        else:
            # Verified spacing: ~100px per card at 1280w (0.078125 norm), shrinking smoothly when hand > 6
            max_span = max(0.05, rx - lx)
            step = min(100.0 / 1280.0, max_span / max(1, n - 1))
            total_span = step * (n - 1)
            nx = cx - 0.5 * total_span + idx * step
        return (int(round(win.left + nx * win.width)), int(round(win.top + cy * win.height)))

    def box(self, zone_name: str, win: WindowRect, scale: float = 1.0) -> Tuple[int, int, int, int]:
        """Return (left, top, width, height) screen bounding box centered on `zone_name`."""
        cx, cy = self.point(zone_name, win)
        bw = max(16, int(round(self.card_box_w * win.width * scale)))
        bh = max(16, int(round(self.card_box_h * win.height * scale)))
        return (cx - bw // 2, cy - bh // 2, bw, bh)

    def hand_strip_box(self, win: WindowRect) -> Tuple[int, int, int, int]:
        lx, ly = self.point("HAND_LEFT", win)
        rx, _ = self.point("HAND_RIGHT", win)
        pad_x = int(round(self.card_box_w * win.width * 0.65))
        bh = int(round(self.card_box_h * win.height * 1.15))
        left = max(win.left, lx - pad_x)
        right = min(win.right, rx + pad_x)
        top = max(win.top, ly - bh // 2)
        height = min(win.bottom - top, bh)
        return (left, top, max(32, right - left), max(32, height))

    @classmethod
    def calibrate_from_6_points(
        cls,
        win: WindowRect,
        vc_xy: Tuple[int, int],
        fl_xy: Tuple[int, int],
        hand_left_xy: Tuple[int, int],
        hand_right_xy: Tuple[int, int],
        deck_xy: Tuple[int, int],
        gc_xy: Tuple[int, int],
    ) -> CFCBoardLayout:
        """Infer ALL 28 board coordinates accurately from just 6 user calibration clicks on Cardfight Connect!"""
        w = max(1, win.width)
        h = max(1, win.height)
        norm = lambda pt: ((pt[0] - win.left) / w, (pt[1] - win.top) / h)

        vc_x, vc_y = norm(vc_xy)
        fl_x, fl_y = norm(fl_xy)
        hl_x, hl_y = norm(hand_left_xy)
        hr_x, hr_y = norm(hand_right_xy)
        dk_x, dk_y = norm(deck_xy)
        gc_x, gc_y = norm(gc_xy)

        col_dx = max(0.06, abs(vc_x - fl_x))
        row_dy = max(0.08, abs(vc_y - gc_y))
        back_y = min(0.90, vc_y + row_dy * 0.96)
        opp_front_y = max(0.08, gc_y - row_dy)
        opp_back_y = max(0.04, opp_front_y - row_dy * 0.96)

        zones = _default_normalized_zones()
        zones.update(
            {
                "VC": (vc_x, vc_y),
                "FL": (vc_x - col_dx, fl_y),
                "FR": (vc_x + col_dx, fl_y),
                "BL": (vc_x - col_dx, back_y),
                "BC": (vc_x, back_y),
                "BR": (vc_x + col_dx, back_y),
                "OPP_VC": (vc_x, opp_front_y),
                "OPP_FL": (vc_x + col_dx, opp_front_y),
                "OPP_FR": (vc_x - col_dx, opp_front_y),
                "OPP_BL": (vc_x + col_dx, opp_back_y),
                "OPP_BC": (vc_x, opp_back_y),
                "OPP_BR": (vc_x - col_dx, opp_back_y),
                "GC": (gc_x, gc_y),
                "DECK": (dk_x, dk_y),
                "DROP": (dk_x, min(0.88, dk_y + row_dy * 1.15)),
                "RIDE_DECK": (dk_x, min(0.95, dk_y + row_dy * 2.25)),
                "ORDER_ZONE": (min(0.98, dk_x + col_dx * 0.75), dk_y),
                "AUTOMOD_GAUGE": (min(0.98, dk_x + col_dx * 0.75), min(0.85, dk_y + row_dy * 0.85)),
                "BIND": (min(0.98, dk_x + col_dx * 0.75), min(0.92, dk_y + row_dy * 1.65)),
                "SOUL": (vc_x, min(0.88, vc_y + row_dy * 0.25)),
                "DAMAGE": (max(0.05, 1.0 - dk_x), min(0.90, back_y + row_dy * 0.30)),
                "ENERGY_CREST": (max(0.05, 1.0 - dk_x), vc_y),
                "HAND_LEFT": (hl_x, hl_y),
                "HAND_RIGHT": (hr_x, hr_y),
            }
        )
        return cls(
            zones=zones,
            card_box_w=max(0.045, min(0.11, col_dx * 0.55)),
            card_box_h=max(0.075, min(0.17, row_dy * 0.82)),
            calibrated=True,
        )

    def save(self, path: str | Path = DEFAULT_LAYOUT_PATH) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path = DEFAULT_LAYOUT_PATH) -> CFCBoardLayout:
        p = Path(path)
        if not p.exists():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        zones = {k: (float(v[0]), float(v[1])) for k, v in data.get("zones", {}).items()}
        merged = _default_normalized_zones()
        merged.update(zones)
        return cls(
            zones=merged,
            card_box_w=float(data.get("card_box_w", 0.075)),
            card_box_h=float(data.get("card_box_h", 0.125)),
            calibrated=bool(data.get("calibrated", False)),
        )


def find_cfc_window_rect(title_substring: str = "Cardfight Connect") -> Optional[WindowRect]:
    """Locate the live `Cardfight Connect` window bounds on Windows using built-in ctypes (zero extra deps)."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        found: list[WindowRect] = []
        target = title_substring.lower()

        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            if target in buf.value.lower():
                rect = wintypes.RECT()
                if user32.GetClientRect(hwnd, ctypes.byref(rect)):
                    pt = wintypes.POINT(0, 0)
                    user32.ClientToScreen(hwnd, ctypes.byref(pt))
                    w = rect.right - rect.left
                    h = rect.bottom - rect.top
                    if w >= 400 and h >= 300:
                        found.append(WindowRect(left=pt.x, top=pt.y, width=w, height=h))
                        return False
            return True

        user32.EnumWindows(WNDENUMPROC(_cb), 0)
        return found[0] if found else None
    except Exception:
        return None
