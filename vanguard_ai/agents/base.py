"""Base Agent interface for Cardfight!! Vanguard."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Optional

from vanguard_ai.engine.game import VanguardEngine
from vanguard_ai.engine.state import GameState


class Agent(ABC):
    """Abstract base class for all Vanguard playing agents."""

    name: str = "Agent"

    @abstractmethod
    def select_action(
        self,
        engine: VanguardEngine,
        state: GameState,
        rng: Optional[random.Random] = None,
    ) -> int:
        """Return a legal discrete action index for `state.decision_player`."""
        raise NotImplementedError
