"""Cardfight!! Vanguard Standard (DivineZ) Rules Engine & RL Environment."""

from .cards import CARD_FEAT_DIM, CardDef, CardRegistry, DEFAULT_REGISTRY
from .constants import ACTION_SPACE_SIZE, CardKind, Nation, Phase, TriggerType
from .decks import DECK_NAMES, DEFAULT_DECKS, DeckSpec, load_deck_from_json, validate_deck
from .env import (
    BELIEF_DIM,
    ENTITY_FEAT_DIM,
    EncodedObs,
    GLOBAL_FEAT_DIM,
    NUM_ENTITIES,
    PRIV_FEAT_DIM,
    VanguardEnv,
    encode_observation,
)
from .game import VanguardEngine
from .state import GameState, PlayerState, UnitSlot

__all__ = [
    "ACTION_SPACE_SIZE",
    "BELIEF_DIM",
    "CARD_FEAT_DIM",
    "CardDef",
    "CardKind",
    "CardRegistry",
    "DECK_NAMES",
    "DEFAULT_DECKS",
    "DEFAULT_REGISTRY",
    "DeckSpec",
    "ENTITY_FEAT_DIM",
    "EncodedObs",
    "GLOBAL_FEAT_DIM",
    "GameState",
    "NUM_ENTITIES",
    "Nation",
    "PRIV_FEAT_DIM",
    "Phase",
    "PlayerState",
    "TriggerType",
    "UnitSlot",
    "VanguardEngine",
    "VanguardEnv",
    "encode_observation",
    "load_deck_from_json",
    "validate_deck",
]
