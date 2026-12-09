"""Cardfight Connect (Windows Unity 6.3 desktop simulator) hybrid vision, controller & sidecar AI package."""

from .bridge import CFCBridge, CFCRecommendation
from .controller import CFCActionStep, CFCWindowsController
from .layout import CFCBoardLayout, WindowRect, find_cfc_window_rect
from .vision import CFCCardRecognizer, CircleVisionReading

__all__ = [
    "CFCActionStep",
    "CFCBoardLayout",
    "CFCBridge",
    "CFCCardRecognizer",
    "CFCRecommendation",
    "CFCWindowsController",
    "CircleVisionReading",
    "WindowRect",
    "find_cfc_window_rect",
]
