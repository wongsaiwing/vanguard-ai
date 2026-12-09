"""Cardfight Connect (native Linux Cloud Xvfb & Windows Unity 6.3) autonomous bot, vision, controller & sidecar package."""

from .autonomous_host import CFCAutonomousHostBot, ChatEvent, parse_cfc_chat_event
from .bridge import CFCBridge, CFCRecommendation
from .cloud_bot import (
    CFCCloudLinuxBot,
    IMPAULDIO_CFC_DECK_PATH,
    ensure_cfc_linux_installed,
    extract_room_code_from_text,
    install_impauldio_cfc_deck,
)
from .controller import CFCActionStep, CFCDesktopController, CFCWindowsController
from .layout import CFCBoardLayout, WindowRect, find_cfc_window_rect
from .vision import CFCCardRecognizer, CircleVisionReading

__all__ = [
    "CFCActionStep",
    "CFCAutonomousHostBot",
    "CFCBoardLayout",
    "CFCBridge",
    "CFCCardRecognizer",
    "CFCCloudLinuxBot",
    "CFCDesktopController",
    "CFCRecommendation",
    "CFCWindowsController",
    "ChatEvent",
    "CircleVisionReading",
    "IMPAULDIO_CFC_DECK_PATH",
    "WindowRect",
    "ensure_cfc_linux_installed",
    "extract_room_code_from_text",
    "find_cfc_window_rect",
    "install_impauldio_cfc_deck",
    "parse_cfc_chat_event",
]
