"""Uniformly random legal-action baseline agent."""

from __future__ import annotations

import random
from typing import Optional

from vanguard_ai.engine.game import VanguardEngine
from vanguard_ai.engine.state import GameState

from .base import Agent


class RandomAgent(Agent):
    """Selects uniformly at random among legal actions."""

    def __init__(self, name: str = "Random") -> None:
        self.name = name

    def select_action(
        self,
        engine: VanguardEngine,
        state: GameState,
        rng: Optional[random.Random] = None,
    ) -> int:
        legal = engine.legal_actions(state)
        if rng is None:
            return random.choice(legal)
        return rng.choice(legal)
