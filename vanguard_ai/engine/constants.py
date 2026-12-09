"""Core constants, enums, and discrete action space mapping for Cardfight!! Vanguard (Standard / DivineZ)."""

from __future__ import annotations

from enum import IntEnum


class Nation(IntEnum):
    NONE = 0
    DRAGON_EMPIRE = 1
    KETER_SANCTUARY = 2
    DARK_STATES = 3
    STOICHEIA = 4
    BRANDT_GATE = 5
    LYRICAL_MONASTERIO = 6


class CardKind(IntEnum):
    NORMAL_UNIT = 0
    TRIGGER_UNIT = 1
    NORMAL_ORDER = 2
    BLITZ_ORDER = 3
    SET_ORDER = 4
    CREST = 5


class TriggerType(IntEnum):
    NONE = 0
    CRITICAL = 1
    DRAW = 2
    FRONT = 3
    HEAL = 4
    OVER = 5


class OverTriggerBonus(IntEnum):
    NONE = 0
    DRAGVEDA = 1     # Dragon Empire: Stand your Vanguard
    AMARTINOA = 2    # Keter Sanctuary: Rear-guards also perform drive checks this turn
    GALLMAGEHELD = 3 # Dark States: Permanent +10k / +1 Crit to VG on your turns rest of fight
    BLESSFAVOR = 4   # Stoicheia: Draw 1, +1 Crit to a unit, Front row +10k, conditional Heal 1
    ELDOBREATH = 5   # Brandt Gate: Double Power & Critical of all front-row units this turn
    OLBARIA = 6      # Generic: Another unit also gets +100M Power


class Phase(IntEnum):
    MULLIGAN = 0
    RIDE = 1
    MAIN = 2
    BATTLE_SELECT = 3
    GUARD = 4
    GUARD_DISCARD = 5
    TRIGGER_POWER = 6
    TRIGGER_CRIT = 7
    SKILL_PROMPT = 8
    SKILL_TARGET_OWN = 9
    SKILL_TARGET_OPP = 10
    SKILL_DISCARD = 11
    SKILL_REVIVE = 12
    GAME_OVER = 13


# Board circle indices (6 circles per player)
CIRCLE_VC = 0
CIRCLE_FL = 1  # Front-Left RC
CIRCLE_FR = 2  # Front-Right RC
CIRCLE_BL = 3  # Back-Left RC (behind FL)
CIRCLE_BC = 4  # Back-Center RC (behind VC)
CIRCLE_BR = 5  # Back-Right RC (behind FR)
NUM_CIRCLES = 6

CIRCLE_NAMES = ("VC", "FL", "FR", "BL", "BC", "BR")
FRONT_CIRCLES = (CIRCLE_VC, CIRCLE_FL, CIRCLE_FR)
FRONT_RG_CIRCLES = (CIRCLE_FL, CIRCLE_FR)
BACK_RG_CIRCLES = (CIRCLE_BL, CIRCLE_BC, CIRCLE_BR)
RG_CIRCLES = (CIRCLE_FL, CIRCLE_FR, CIRCLE_BL, CIRCLE_BC, CIRCLE_BR)

BEHIND_CIRCLE = {
    CIRCLE_VC: CIRCLE_BC,
    CIRCLE_FL: CIRCLE_BL,
    CIRCLE_FR: CIRCLE_BR,
}
IN_FRONT_OF = {
    CIRCLE_BL: CIRCLE_FL,
    CIRCLE_BC: CIRCLE_VC,
    CIRCLE_BR: CIRCLE_FR,
}

# Standard Format Rules Constants (DivineZ / 2024+ Official Rules)
MAIN_DECK_SIZE = 50
RIDE_DECK_UNITS = 4
TOTAL_TRIGGERS = 16
MAX_COPIES_PER_CARD = 4
MAX_SENTINELS = 4
MAX_HEALS = 4
MAX_OVER_TRIGGERS = 1
MAX_SAME_TRIGGER_TYPE = 8
STARTING_HAND_SIZE = 5
DAMAGE_TO_LOSE = 6
MAX_ENERGY = 10
ENERGY_PER_TURN = 3
ENERGY_GOING_SECOND_BONUS = 3
ENERGY_DRAW_COST = 7
PERSONA_RIDE_POWER = 10_000
TRIGGER_POWER = 10_000
OVER_TRIGGER_POWER = 100_000_000

# Action space limits & offsets (234 discrete structured actions)
MAX_HAND_SLOTS = 18
MAX_REVIVE_CANDIDATES = 6

ACT_PASS = 0
ACT_ACCEPT = 1
ACT_SWAP_LEFT = 2
ACT_SWAP_RIGHT = 3

ACT_MULLIGAN_BASE = 4         # 4..8 (5 slots)
ACT_RIDE_DECK_BASE = 9        # 9..26 (18 hand slots: discard h to ride from Ride Deck)
ACT_RIDE_HAND_BASE = 27       # 27..44 (18 hand slots: ride h from hand)
ACT_CALL_BASE = 45            # 45..134 (18 hand slots x 5 RCs = 90)
ACT_ORDER_BASE = 135          # 135..152 (18 hand slots)
ACT_ENERGY_DRAW = 153         # 153 (Energy Generator EB7 -> Draw 1)
ACT_UNIT_ACT_BASE = 154       # 154..159 (6 circles)
ACT_ATTACK_BASE = 160         # 160..177 (3 attackers x 3 targets x 2 boost flags = 18)
ACT_GUARD_HAND_BASE = 178     # 178..195 (18 hand slots)
ACT_DISCARD_HAND_BASE = 196   # 196..213 (18 hand slots)
ACT_INTERCEPT_FL = 214        # 214
ACT_INTERCEPT_FR = 215        # 215
ACT_TARGET_OWN_BASE = 216     # 216..221 (6 circles)
ACT_TARGET_OPP_BASE = 222     # 222..227 (6 circles)
ACT_REVIVE_BASE = 228         # 228..233 (6 revive candidates)

ACTION_SPACE_SIZE = 234


def encode_call_action(hand_idx: int, rc_circle: int) -> int:
    """Encode calling hand_idx (0..17) to rc_circle (1..5)."""
    return ACT_CALL_BASE + hand_idx * 5 + (rc_circle - 1)


def decode_call_action(action: int) -> tuple[int, int]:
    """Decode call action -> (hand_idx, rc_circle in 1..5)."""
    offset = action - ACT_CALL_BASE
    return offset // 5, (offset % 5) + 1


def encode_attack_action(attacker: int, target: int, boost: int) -> int:
    """Encode attack: attacker in {0,1,2}, target in {0,1,2}, boost in {0,1}."""
    return ACT_ATTACK_BASE + attacker * 6 + target * 2 + boost


def decode_attack_action(action: int) -> tuple[int, int, int]:
    """Decode attack action -> (attacker in 0..2, target in 0..2, boost in 0..1)."""
    offset = action - ACT_ATTACK_BASE
    attacker = offset // 6
    rem = offset % 6
    target = rem // 2
    boost = rem % 2
    return attacker, target, boost
