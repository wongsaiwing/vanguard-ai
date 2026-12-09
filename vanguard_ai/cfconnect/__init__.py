"""Cardfight Connect (Windows Unity 6.3 desktop simulator) autonomous AI-PC host, vision, controller & sidecar package."""

from .autonomous_host import CFCAutonomousHostBot, ChatEvent, parse_cfc_chat_event
from .bridge import CFCBridge, CFCRecommendation
from .controller import CFCActionStep, CFCWindowsController
from .layout import CFCBoardLayout, WindowRect, find_cfc_window_rect
from .vision import CFCCardRecognizer, CircleVisionReading

__all__ = [
    "CFCActionStep",
    "CFCAutonomousHostBot",
    "CFCBoardLayout",
    "CFCBridge",
    "CFCCardRecognizer",
    "CFCRecommendation",
    "CFCWindowsController",
    "ChatEvent",
    "CircleVisionReading",
    "WindowRect",
    "find_cfc_window_rect",
    "parse_cfc_chat_event",
]
