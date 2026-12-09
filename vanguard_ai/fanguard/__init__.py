"""FanGuard (https://fanguard-d.pages.dev/) visual gameplay bridge, Playwright auto-player, and local AI HUD server."""

from .card_map import (
    CIRCLE_TO_FG_SLOT,
    FG_SLOT_TO_CIRCLE,
    FANGUARD_ID_TO_CODE,
    IMPAULDIO_FANGUARD_DECK_PATH,
    resolve_fanguard_card_id,
)
from .state_bridge import FanGuardBridge, FanGuardDecision, FanGuardSnapshot

__all__ = [
    "CIRCLE_TO_FG_SLOT",
    "FG_SLOT_TO_CIRCLE",
    "FANGUARD_ID_TO_CODE",
    "IMPAULDIO_FANGUARD_DECK_PATH",
    "resolve_fanguard_card_id",
    "FanGuardBridge",
    "FanGuardDecision",
    "FanGuardSnapshot",
]
