"""Complete Cardfight!! Vanguard Standard (DivineZ) Rules Engine.

Implements official Standard format rules:
- 50-card Main Deck + 4-unit Ride Deck + Energy Generator Crest
- Opening 5-card Mulligan (bottom selected, draw, shuffle)
- Turn 1 no-attack rule, going-second +1 starter draw & +3 starting Energy
- Stand -> Draw -> Ride (Ride Deck discard or Normal/Persona Ride) -> Main -> Battle -> End
- Energy Generator (+3/turn up to 10, ACT 1/turn EB7 -> Draw 1)
- Boost, Intercept, Sentinels (PG + Elementaria Sanctitude Blitz Order), Guard Shield math
- Twin Drive, Triple Drive, Critical / Draw / Front / Heal / Over Triggers (all 4 nation OTs)
- Authentic skills & once-per-fight Divine Skills for Varga Dragres, Rezael, Blangdmire, Lianorn
- Exact Opponent Hand Tracking (public reveals vs private draws)
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

import numpy as np

from .cards import CardDef, CardRegistry, DEFAULT_REGISTRY
from .constants import (
    ACT_ACCEPT,
    ACT_ATTACK_BASE,
    ACT_CALL_BASE,
    ACT_DISCARD_HAND_BASE,
    ACT_ENERGY_DRAW,
    ACT_GUARD_HAND_BASE,
    ACT_INTERCEPT_FL,
    ACT_INTERCEPT_FR,
    ACT_MULLIGAN_BASE,
    ACT_ORDER_BASE,
    ACT_PASS,
    ACT_REVIVE_BASE,
    ACT_RIDE_DECK_BASE,
    ACT_RIDE_HAND_BASE,
    ACT_SWAP_LEFT,
    ACT_SWAP_RIGHT,
    ACT_TARGET_OPP_BASE,
    ACT_TARGET_OWN_BASE,
    ACT_UNIT_ACT_BASE,
    ACTION_SPACE_SIZE,
    BACK_RG_CIRCLES,
    BEHIND_CIRCLE,
    CIRCLE_BC,
    CIRCLE_BL,
    CIRCLE_BR,
    CIRCLE_FL,
    CIRCLE_FR,
    CIRCLE_VC,
    CardKind,
    DAMAGE_TO_LOSE,
    ENERGY_DRAW_COST,
    ENERGY_GOING_SECOND_BONUS,
    ENERGY_PER_TURN,
    FRONT_CIRCLES,
    FRONT_RG_CIRCLES,
    MAX_ENERGY,
    MAX_HAND_SLOTS,
    MAX_REVIVE_CANDIDATES,
    NUM_CIRCLES,
    OVER_TRIGGER_POWER,
    OverTriggerBonus,
    PERSONA_RIDE_POWER,
    Phase,
    RG_CIRCLES,
    STARTING_HAND_SIZE,
    TRIGGER_POWER,
    TriggerType,
    decode_attack_action,
    decode_call_action,
    encode_attack_action,
    encode_call_action,
)
from .decks import DEFAULT_DECKS, DeckSpec
from .state import GameState, PendingSkill, PlayerState

MAX_GAME_STEPS = 700


class VanguardEngine:
    """Stateless rules engine operating on mutable GameState instances."""

    def __init__(self, registry: CardRegistry = DEFAULT_REGISTRY) -> None:
        self.registry = registry
        self._cards: Tuple[CardDef, ...] = tuple(registry.cards)

    def card(self, card_id: int) -> CardDef:
        return self._cards[card_id]

    # =========================================================================
    # GAME INITIALIZATION
    # =========================================================================

    def new_game(
        self,
        deck0: DeckSpec | str = "varga_dragres",
        deck1: DeckSpec | str = "rezael",
        rng: Optional[random.Random] = None,
        first_player: Optional[int] = None,
    ) -> GameState:
        if rng is None:
            rng = random.Random()
        d0 = DEFAULT_DECKS[deck0] if isinstance(deck0, str) else deck0
        d1 = DEFAULT_DECKS[deck1] if isinstance(deck1, str) else deck1
        if first_player is None:
            first_player = rng.randint(0, 1)

        players: List[PlayerState] = []
        for pid, dspec in enumerate((d0, d1)):
            deck_list = list(dspec.main_deck_ids)
            rng.shuffle(deck_list)
            p = PlayerState(
                deck_name=dspec.name,
                nation=int(dspec.nation),
                initial_main_deck=dspec.main_deck_ids,
                deck=deck_list,
                ride_deck=list(dspec.ride_deck_ids[1:]),  # [G1, G2, G3]
                starter_id=dspec.ride_deck_ids[0],
                went_second=(pid != first_player),
            )
            for _ in range(STARTING_HAND_SIZE):
                p.add_hand_card(p.deck.pop(), revealed_publicly=False)
            players.append(p)

        return GameState(players[0], players[1], first_player=first_player)

    # =========================================================================
    # STAT CALCULATORS (POWER, CRIT, SHIELD, DRIVE)
    # =========================================================================

    def get_unit_power(
        self,
        state: GameState,
        pid: int,
        circle: int,
        is_boosting_vg: bool = False,
        is_boosting: bool = False,
    ) -> int:
        p = state.players[pid]
        slot = p.circles[circle]
        if slot.card_id < 0:
            return 0
        c = self._cards[slot.card_id]
        power = c.power + slot.turn_power + slot.battle_power

        # Persona Ride: dynamically +10,000 to all Front Row units on your turn
        if p.persona_ride_active and state.turn_player == pid and circle in FRONT_CIRCLES:
            power += PERSONA_RIDE_POWER

        # Gallmageheld OverTrigger permanent VG buff on your turns
        if p.gallmageheld_active and state.turn_player == pid and circle == CIRCLE_VC:
            power += 10_000

        # Continuous abilities (skip if VC is nullified by Blangdmire Divine Skill)
        if not (circle == CIRCLE_VC and p.vg_skills_nullified):
            skills = c.skills
            if skills:
                if "vg_booster_5k" in skills and is_boosting_vg:
                    power += 5_000
                if "evoke_bind_scale" in skills:
                    power += 2_000 * min(5, len(p.bind_face_down) // 2)
                if "steam_scara" in skills and is_boosting and len(p.bind_face_down) >= 4:
                    power += 5_000
                if "sylvan_10k_boost" in skills and circle in BACK_RG_CIRCLES:
                    power += 2_000
                if "blooming_15k" in skills:
                    if (
                        p.circles[CIRCLE_BL].card_id >= 0
                        and p.circles[CIRCLE_BC].card_id >= 0
                        and p.circles[CIRCLE_BR].card_id >= 0
                    ):
                        power += 5_000
                if "rosarium_restand" in skills and state.turn_player == pid:
                    vg_c = self._cards[p.circles[CIRCLE_VC].card_id]
                    if vg_c.grade >= 3 and "lianorn_vc" in vg_c.skills:
                        power += 5_000
        return power

    def get_unit_crit(self, state: GameState, pid: int, circle: int) -> int:
        p = state.players[pid]
        slot = p.circles[circle]
        if slot.card_id < 0:
            return 0
        c = self._cards[slot.card_id]
        crit = c.critical + slot.turn_crit + slot.battle_crit
        if p.gallmageheld_active and state.turn_player == pid and circle == CIRCLE_VC:
            crit += 1
        return max(0, crit)

    def get_attack_power(self, state: GameState) -> int:
        b = state.battle
        if not b.active:
            return 0
        atk_pid = state.turn_player
        total = self.get_unit_power(state, atk_pid, b.attacker_circle)
        boost_vg = b.attacker_circle == CIRCLE_VC
        for bc in b.boost_circles:
            if state.players[atk_pid].circles[bc].card_id >= 0:
                total += self.get_unit_power(
                    state, atk_pid, bc, is_boosting_vg=boost_vg, is_boosting=True
                )
        return total

    def get_attack_drive(self, state: GameState) -> int:
        b = state.battle
        if not b.active:
            return 0
        atk_pid = state.turn_player
        p = state.players[atk_pid]
        slot = p.circles[b.attacker_circle]
        if slot.card_id < 0:
            return 0
        if b.attacker_circle == CIRCLE_VC:
            c = self._cards[slot.card_id]
            return max(0, c.base_drive + slot.turn_drive_mod)
        return 1 if p.amartinoa_active else 0

    def get_card_shield(self, state: GameState, defender_pid: int, card_id: int) -> int:
        c = self._cards[card_id]
        shield = c.shield
        skills = c.skills
        if not skills:
            return shield
        atk_pid = 1 - defender_pid
        atk_p = state.players[atk_pid]
        atk_vg = self._cards[atk_p.circles[CIRCLE_VC].card_id]
        if "effect_front_20k" in skills and atk_vg.grade >= 3:
            shield += 5_000
        if "effect_draw_10k" in skills:
            shield += 5_000
        if "effect_heal_counter" in skills and state.battle.active:
            atk_crit = self.get_unit_crit(state, atk_pid, state.battle.attacker_circle)
            if atk_crit >= 2 or atk_p.battles_this_turn >= 2:
                shield += 10_000
        return shield

    # =========================================================================
    # LEGAL ACTION MASK (EXACT, FAST, ACYCLIC)
    # =========================================================================

    def legal_action_mask(self, state: GameState) -> np.ndarray:
        mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.bool_)
        if state.is_terminal:
            return mask

        phase = state.phase
        pid = state.decision_player
        p = state.players[pid]
        opp = state.players[1 - pid]
        hand_n = min(len(p.hand), MAX_HAND_SLOTS)

        if phase == Phase.MULLIGAN:
            mask[ACT_PASS] = True
            for i in range(min(5, len(p.hand))):
                if not p.mulligan_flags[i]:
                    mask[ACT_MULLIGAN_BASE + i] = True
            return mask

        if phase == Phase.RIDE:
            mask[ACT_PASS] = True
            vg = self._cards[p.circles[CIRCLE_VC].card_id]
            # Ride from Ride Deck: discard 1 card from hand to ride next grade
            if p.ride_deck:
                next_ride_card = self._cards[p.ride_deck[0]]
                if next_ride_card.grade == vg.grade + 1:
                    for h in range(hand_n):
                        mask[ACT_RIDE_DECK_BASE + h] = True
            # Normal / Persona Ride from hand (same grade or grade + 1, normal/trigger unit)
            for h in range(hand_n):
                c = self._cards[p.hand[h]]
                if c.kind in (CardKind.NORMAL_UNIT, CardKind.TRIGGER_UNIT):
                    if c.grade == vg.grade or c.grade == vg.grade + 1:
                        mask[ACT_RIDE_HAND_BASE + h] = True
            return mask

        if phase == Phase.MAIN:
            mask[ACT_PASS] = True
            vg = self._cards[p.circles[CIRCLE_VC].card_id]

            # Call units from hand to any of 5 RCs (grade <= VG grade)
            for h in range(hand_n):
                c = self._cards[p.hand[h]]
                if c.kind in (CardKind.NORMAL_UNIT, CardKind.TRIGGER_UNIT):
                    if c.grade <= vg.grade:
                        for rc in RG_CIRCLES:
                            mask[encode_call_action(h, rc)] = True
                elif c.kind in (CardKind.NORMAL_ORDER, CardKind.SET_ORDER):
                    if not p.order_played_this_turn and c.grade <= vg.grade:
                        if self._can_play_normal_order(state, pid, c):
                            mask[ACT_ORDER_BASE + h] = True

            # Energy Generator ACT [1/turn]: EB7 -> Draw 1
            if p.crest_in_zone and not p.used_energy_draw and p.energy >= ENERGY_DRAW_COST:
                mask[ACT_ENERGY_DRAW] = True

            # Unit [ACT] abilities
            for circ in range(NUM_CIRCLES):
                if self._can_use_unit_act(state, pid, circ):
                    mask[ACT_UNIT_ACT_BASE + circ] = True

            # Column swaps (max 1 per column per turn -> strictly acyclic Main Phase)
            if not p.swapped_left and (
                p.circles[CIRCLE_FL].card_id >= 0 or p.circles[CIRCLE_BL].card_id >= 0
            ):
                if p.circles[CIRCLE_FL].card_id != p.circles[CIRCLE_BL].card_id:
                    mask[ACT_SWAP_LEFT] = True
            if not p.swapped_right and (
                p.circles[CIRCLE_FR].card_id >= 0 or p.circles[CIRCLE_BR].card_id >= 0
            ):
                if p.circles[CIRCLE_FR].card_id != p.circles[CIRCLE_BR].card_id:
                    mask[ACT_SWAP_RIGHT] = True
            return mask

        if phase == Phase.BATTLE_SELECT:
            mask[ACT_PASS] = True
            for atk in FRONT_CIRCLES:
                slot = p.circles[atk]
                if slot.card_id < 0 or slot.rested:
                    continue
                behind = BEHIND_CIRCLE[atk]
                b_slot = p.circles[behind]
                can_boost = (
                    b_slot.card_id >= 0
                    and not b_slot.rested
                    and self._cards[b_slot.card_id].has_boost
                )
                for tgt in FRONT_CIRCLES:
                    if opp.circles[tgt].card_id < 0:
                        continue
                    mask[encode_attack_action(atk, tgt, 0)] = True
                    if can_boost:
                        mask[encode_attack_action(atk, tgt, 1)] = True
            return mask

        if phase == Phase.GUARD:
            mask[ACT_PASS] = True
            if state.battle.perfect_guarded:
                return mask
            def_vg = self._cards[p.circles[CIRCLE_VC].card_id]
            atk_drive = self.get_attack_drive(state)
            for h in range(hand_n):
                cid = p.hand[h]
                c = self._cards[cid]
                if c.kind == CardKind.BLITZ_ORDER:
                    if (
                        "elementaria_sanctitude" in c.skills
                        and not p.order_played_this_turn
                        and not p.sentinel_locked
                        and def_vg.grade <= 3
                    ):
                        # Free vs Triple Drive (drive >= 3), else requires another card to discard
                        if atk_drive >= 3 or len(p.hand) >= 2:
                            mask[ACT_GUARD_HAND_BASE + h] = True
                elif c.kind in (CardKind.NORMAL_UNIT, CardKind.TRIGGER_UNIT):
                    if c.grade > def_vg.grade:
                        continue
                    if "pg_unit" in c.skills:
                        if not p.sentinel_locked:
                            mask[ACT_GUARD_HAND_BASE + h] = True
                    elif self.get_card_shield(state, pid, cid) > 0:
                        mask[ACT_GUARD_HAND_BASE + h] = True
            # Intercept with Front-Row Grade 2 RGs (can intercept even if rested!)
            if (
                p.circles[CIRCLE_FL].card_id >= 0
                and self._cards[p.circles[CIRCLE_FL].card_id].has_intercept
            ):
                mask[ACT_INTERCEPT_FL] = True
            if (
                p.circles[CIRCLE_FR].card_id >= 0
                and self._cards[p.circles[CIRCLE_FR].card_id].has_intercept
            ):
                mask[ACT_INTERCEPT_FR] = True
            return mask

        if phase in (Phase.GUARD_DISCARD, Phase.SKILL_DISCARD):
            for h in range(hand_n):
                mask[ACT_DISCARD_HAND_BASE + h] = True
            if hand_n == 0:
                mask[ACT_PASS] = True
            return mask

        if phase in (Phase.TRIGGER_POWER, Phase.TRIGGER_CRIT):
            for c in range(NUM_CIRCLES):
                if p.circles[c].card_id >= 0:
                    mask[ACT_TARGET_OWN_BASE + c] = True
            return mask

        if phase == Phase.SKILL_PROMPT:
            mask[ACT_PASS] = True
            mask[ACT_ACCEPT] = True
            return mask

        if phase == Phase.SKILL_TARGET_OWN:
            ps = state.pending
            assert ps is not None
            if ps.kind == "blazembar_target":
                for c in FRONT_RG_CIRCLES:
                    if c != ps.source_circle and p.circles[c].card_id >= 0:
                        mask[ACT_TARGET_OWN_BASE + c] = True
            else:
                for c in range(NUM_CIRCLES):
                    if p.circles[c].card_id >= 0:
                        mask[ACT_TARGET_OWN_BASE + c] = True
            if not mask.any():
                mask[ACT_PASS] = True
            return mask

        if phase == Phase.SKILL_TARGET_OPP:
            ps = state.pending
            assert ps is not None
            if ps.kind == "blangdmire_retire":
                for c in FRONT_RG_CIRCLES:
                    if opp.circles[c].card_id >= 0:
                        mask[ACT_TARGET_OPP_BASE + c] = True
            else:
                for c in RG_CIRCLES:
                    if opp.circles[c].card_id >= 0:
                        mask[ACT_TARGET_OPP_BASE + c] = True
            if not mask.any():
                mask[ACT_PASS] = True
            return mask

        if phase == Phase.SKILL_REVIVE:
            ps = state.pending
            assert ps is not None
            mask[ACT_PASS] = True
            for i in range(min(len(ps.revive_candidates), MAX_REVIVE_CANDIDATES)):
                mask[ACT_REVIVE_BASE + i] = True
            return mask

        return mask

    def legal_actions(self, state: GameState) -> List[int]:
        mask = self.legal_action_mask(state)
        return np.flatnonzero(mask).tolist()

    # =========================================================================
    # STEP FUNCTION
    # =========================================================================

    def step(
        self,
        state: GameState,
        action: int,
        rng: Optional[random.Random] = None,
    ) -> GameState:
        """Apply one legal action to `state` in-place and return `state`."""
        if state.is_terminal:
            return state
        if rng is None:
            rng = random.Random()

        state.step_count += 1
        if state.step_count >= MAX_GAME_STEPS:
            # Adjudicate by damage differential if a degenerate random loop ever hits cap
            d0 = state.players[0].damage_count
            d1 = state.players[1].damage_count
            if d0 < d1:
                self._end_game(state, 0, "step_limit")
            elif d1 < d0:
                self._end_game(state, 1, "step_limit")
            else:
                self._end_game(state, 2, "draw_step_limit")
            return state

        phase = state.phase
        if phase == Phase.MULLIGAN:
            self._step_mulligan(state, action, rng)
        elif phase == Phase.RIDE:
            self._step_ride(state, action, rng)
        elif phase == Phase.MAIN:
            self._step_main(state, action, rng)
        elif phase == Phase.BATTLE_SELECT:
            self._step_battle_select(state, action, rng)
        elif phase == Phase.GUARD:
            self._step_guard(state, action, rng)
        elif phase == Phase.GUARD_DISCARD:
            self._step_guard_discard(state, action)
        elif phase == Phase.TRIGGER_POWER:
            self._step_trigger_power(state, action, rng)
        elif phase == Phase.TRIGGER_CRIT:
            self._step_trigger_crit(state, action, rng)
        elif phase == Phase.SKILL_PROMPT:
            self._step_skill_prompt(state, action, rng)
        elif phase == Phase.SKILL_TARGET_OWN:
            self._step_skill_target_own(state, action, rng)
        elif phase == Phase.SKILL_TARGET_OPP:
            self._step_skill_target_opp(state, action, rng)
        elif phase == Phase.SKILL_DISCARD:
            self._step_skill_discard(state, action, rng)
        elif phase == Phase.SKILL_REVIVE:
            self._step_skill_revive(state, action, rng)
        return state

    # =========================================================================
    # INTERNAL HELPERS: DRAW, SOUL, BIND, RETIRE, WIN/LOSS
    # =========================================================================

    def _end_game(self, state: GameState, winner: int, reason: str) -> None:
        state.winner = winner
        state.win_reason = reason
        state.phase = Phase.GAME_OVER

    def _check_deck_out(self, state: GameState, pid: int) -> bool:
        if len(state.players[pid].deck) == 0:
            self._end_game(state, 1 - pid, "deck_out")
            return True
        return False

    def _draw_card(
        self,
        state: GameState,
        pid: int,
        count: int = 1,
        revealed_publicly: bool = False,
    ) -> bool:
        """Draw `count` cards; returns False if game ended via deck-out."""
        p = state.players[pid]
        for _ in range(count):
            if len(p.deck) == 0:
                self._end_game(state, 1 - pid, "deck_out")
                return False
            p.add_hand_card(p.deck.pop(), revealed_publicly=revealed_publicly)
            if len(p.deck) == 0:
                self._end_game(state, 1 - pid, "deck_out")
                return False
        return True

    def _soul_charge(self, state: GameState, pid: int, count: int = 1) -> bool:
        p = state.players[pid]
        for _ in range(count):
            if len(p.deck) == 0:
                self._end_game(state, 1 - pid, "deck_out")
                return False
            p.soul.append(p.deck.pop())
            if len(p.deck) == 0:
                self._end_game(state, 1 - pid, "deck_out")
                return False
        return True

    def _mill_card(self, state: GameState, pid: int, count: int = 1) -> bool:
        p = state.players[pid]
        for _ in range(count):
            if len(p.deck) == 0:
                self._end_game(state, 1 - pid, "deck_out")
                return False
            p.drop.append(p.deck.pop())
            if len(p.deck) == 0:
                self._end_game(state, 1 - pid, "deck_out")
                return False
        return True

    def _bind_from_soul(self, p: PlayerState, count: int) -> int:
        bound = 0
        for _ in range(count):
            if not p.soul:
                break
            p.bind_face_down.append(p.soul.pop())
            bound += 1
        return bound

    def _retire_circle(
        self,
        state: GameState,
        pid: int,
        circle: int,
        by_varga: bool = False,
    ) -> None:
        if circle == CIRCLE_VC:
            return
        p = state.players[pid]
        slot = p.circles[circle]
        if slot.card_id < 0:
            return
        cid = slot.card_id
        bounce = slot.bounce_on_retire
        slot.clear()

        if bounce:
            p.add_hand_card(cid, revealed_publicly=True)
            return

        p.drop.append(cid)
        if by_varga:
            c = self._cards[cid]
            if "midhat_cc" in c.skills:
                p.counter_charge(1)
            if "boulder_axe" in c.skills:
                state.battle.pending_boulder_revives += 1

    def _best_open_rc(self, p: PlayerState, back_row_only: bool = False, prefer_front: bool = True) -> int:
        if back_row_only:
            order = (CIRCLE_BC, CIRCLE_BL, CIRCLE_BR)
            for circ in order:
                if p.circles[circ].card_id < 0:
                    return circ
            for circ in order:
                if p.circles[circ].rested:
                    return circ
            return order[0]

        if prefer_front:
            # 1. Open front-row RC -> 2. Rested front-row RC (enables 4th/5th attacks!)
            for circ in FRONT_RG_CIRCLES:
                if p.circles[circ].card_id < 0:
                    return circ
            for circ in FRONT_RG_CIRCLES:
                if p.circles[circ].rested:
                    return circ
            for circ in BACK_RG_CIRCLES:
                if p.circles[circ].card_id < 0:
                    return circ
            return CIRCLE_FL

        # Prefer back-row (boosters): open back -> rested back -> open front -> rested front
        for circ in (CIRCLE_BC, CIRCLE_BL, CIRCLE_BR):
            if p.circles[circ].card_id < 0:
                return circ
        for circ in (CIRCLE_BC, CIRCLE_BL, CIRCLE_BR):
            if p.circles[circ].rested:
                return circ
        for circ in FRONT_RG_CIRCLES:
            if p.circles[circ].card_id < 0:
                return circ
        for circ in FRONT_RG_CIRCLES:
            if p.circles[circ].rested:
                return circ
        return CIRCLE_BC

    def _place_unit_on_rc(
        self,
        state: GameState,
        pid: int,
        circle: int,
        card_id: int,
        from_drop: bool = False,
        power_bonus: int = 0,
        resume_step: str = "main",
    ) -> None:
        p = state.players[pid]
        slot = p.circles[circle]
        if slot.card_id >= 0:
            p.drop.append(slot.card_id)
        slot.place(card_id, from_drop=from_drop)
        slot.turn_power += power_bonus

        c = self._cards[card_id]
        skills = c.skills
        if not skills:
            return

        # Automatic free/non-choice on-place skills
        if "cadwalla_drop_10k" in skills and from_drop:
            slot.turn_power += 10_000
        if "nobia_drop_cc" in skills and from_drop and len(p.soul) >= 1:
            # Always beneficial if damage is face-down or we want +5k; make optional prompt
            self._queue_skill(
                state,
                PendingSkill(kind="nobia_drop", player=pid, source_circle=circle, resume_step=resume_step),
            )
        if "steam_scara" in skills and len(p.deck) >= 8:
            self._soul_charge(state, pid, 1)
            if state.is_terminal:
                return
        if "sylvan_10k_boost" in skills and len(p.deck) >= 10 and len(p.soul) < 5:
            self._soul_charge(state, pid, 1)
            if state.is_terminal:
                return
        if "twinpulsive" in skills and len(p.soul) >= 1:
            self._queue_skill(
                state,
                PendingSkill(kind="twinpulsive", player=pid, source_circle=circle, resume_step=resume_step),
            )
        if "veidrock" in skills and p.face_up_damage >= 1:
            vg = self._cards[p.circles[CIRCLE_VC].card_id]
            if vg.grade >= 3 and "blangdmire_vc" in vg.skills:
                self._queue_skill(
                    state,
                    PendingSkill(kind="veidrock_place", player=pid, source_circle=circle, resume_step=resume_step),
                )
        if "zero_shade" in skills and p.energy >= 2 and len(p.soul) >= 2:
            self._queue_skill(
                state,
                PendingSkill(kind="zero_shade_place", player=pid, source_circle=circle, resume_step=resume_step),
            )
        if "diantha_revive" in skills and p.face_up_damage >= 1:
            cands = self._get_drop_revive_candidates(p, max_grade=2)
            if cands:
                self._queue_skill(
                    state,
                    PendingSkill(
                        kind="diantha_place",
                        player=pid,
                        source_circle=circle,
                        resume_step=resume_step,
                        revive_candidates=cands,
                        revive_remaining=1,
                    ),
                )

    def _get_drop_revive_candidates(
        self,
        p: PlayerState,
        max_grade: int = 3,
        excluded_grades: Optional[List[int]] = None,
    ) -> List[int]:
        """Return up to 6 distinct valid normal-unit card_ids from Drop Zone (prioritizing high utility)."""
        excl = set(excluded_grades or ())
        seen = set()
        cands: List[int] = []
        # Prefer higher grade / higher power units first so all strategic choices are present
        for cid in p.drop:
            if cid in seen:
                continue
            c = self._cards[cid]
            if c.kind != CardKind.NORMAL_UNIT:
                continue
            if c.grade > max_grade or c.grade in excl:
                continue
            seen.add(cid)
            cands.append(cid)
        cands.sort(key=lambda cid: (self._cards[cid].grade, self._cards[cid].power, cid), reverse=True)
        return cands[:MAX_REVIVE_CANDIDATES]

    # =========================================================================
    # TURN LIFECYCLE
    # =========================================================================

    def _start_turn(self, state: GameState, rng: random.Random) -> None:
        pid = state.turn_player
        p = state.players[pid]

        # 1. Stand Phase
        for slot in p.circles:
            slot.rested = False
            slot.used_act = False
            slot.used_auto = False
        p.used_energy_draw = False
        p.order_played_this_turn = False
        p.swapped_left = False
        p.swapped_right = False
        p.persona_ride_active = False
        p.vg_attacks_this_turn = 0
        p.battles_this_turn = 0
        p.amartinoa_active = False
        p.sentinel_locked = False

        # 2. Draw Phase
        if not self._draw_card(state, pid, 1):
            return

        # 3. Beginning of Ride Phase: Energy Generator Crest (+3 Energy, max 10)
        if p.crest_in_zone:
            p.energy = min(MAX_ENERGY, p.energy + ENERGY_PER_TURN)

        state.phase = Phase.RIDE
        state.decision_player = pid

    def _end_turn(self, state: GameState, rng: random.Random) -> None:
        pid = state.turn_player
        p = state.players[pid]
        opp = state.players[1 - pid]

        # Reset end-of-turn modifiers for both players
        for pl in state.players:
            for slot in pl.circles:
                slot.reset_turn()
        p.persona_ride_active = False
        p.amartinoa_active = False
        # Blangdmire VG nullification lasts until end of the affected player's turn
        p.vg_skills_nullified = False
        # Rezael miracle heal expires at end of opponent's turn
        opp.miracle_heal_active = False
        opp.sentinel_locked = False

        state.turn_player = 1 - pid
        state.turn_number += 1
        self._start_turn(state, rng)

    # =========================================================================
    # PHASE 0: MULLIGAN
    # =========================================================================

    def _step_mulligan(self, state: GameState, action: int, rng: random.Random) -> None:
        pid = state.decision_player
        p = state.players[pid]

        if ACT_MULLIGAN_BASE <= action < ACT_MULLIGAN_BASE + 5:
            idx = action - ACT_MULLIGAN_BASE
            p.mulligan_flags[idx] = True
            return

        if action == ACT_PASS:
            # Bottom selected cards, draw same number, then shuffle deck
            returned: List[int] = []
            kept: List[int] = []
            for i, cid in enumerate(p.hand):
                if i < 5 and p.mulligan_flags[i]:
                    returned.append(cid)
                else:
                    kept.append(cid)
            p.hand = kept
            # Put returned cards at bottom of deck (index 0) before drawing from top (end)
            if returned:
                p.deck = returned + p.deck
                for _ in range(len(returned)):
                    p.add_hand_card(p.deck.pop(), revealed_publicly=False)
                rng.shuffle(p.deck)
            p.mulligan_done = True

            other = 1 - pid
            if not state.players[other].mulligan_done:
                state.decision_player = other
                state.phase = Phase.MULLIGAN
            else:
                self._start_turn(state, rng)

    # =========================================================================
    # PHASE 1: RIDE PHASE
    # =========================================================================

    def _step_ride(self, state: GameState, action: int, rng: random.Random) -> None:
        pid = state.turn_player
        p = state.players[pid]

        if action == ACT_PASS:
            state.phase = Phase.MAIN
            state.decision_player = pid
            return

        old_vg_id = p.circles[CIRCLE_VC].card_id
        old_vg = self._cards[old_vg_id]
        discarded_for_ride_deck: Optional[int] = None

        if ACT_RIDE_DECK_BASE <= action < ACT_RIDE_DECK_BASE + MAX_HAND_SLOTS:
            h = action - ACT_RIDE_DECK_BASE
            discarded_for_ride_deck = p.remove_hand_index(h, revealed_publicly=True)
            p.drop.append(discarded_for_ride_deck)
            new_vg_id = p.ride_deck.pop(0)
            from_hand = False
        elif ACT_RIDE_HAND_BASE <= action < ACT_RIDE_HAND_BASE + MAX_HAND_SLOTS:
            h = action - ACT_RIDE_HAND_BASE
            new_vg_id = p.remove_hand_index(h, revealed_publicly=True)
            from_hand = True
        else:
            state.phase = Phase.MAIN
            return

        # Move old VG to Soul, place new VG on VC
        p.soul.append(old_vg_id)
        p.circles[CIRCLE_VC].place(new_vg_id)
        new_vg = self._cards[new_vg_id]

        # Official Standard Rule: When you ride for the first time, Energy Generator enters Crest Zone
        if not p.crest_in_zone:
            p.crest_in_zone = True
            if p.went_second:
                p.energy = min(MAX_ENERGY, p.energy + ENERGY_GOING_SECOND_BONUS)

        # Persona Ride check (must ride same-name unit with Persona Ride icon from hand!)
        if (
            from_hand
            and new_vg.has_persona_ride
            and old_vg.name == new_vg.name
        ):
            p.persona_ride_active = True
            if not self._draw_card(state, pid, 1):
                return

        # Trigger "when rode upon" abilities on old VG
        if "starter_draw_second" in old_vg.skills and p.went_second:
            if not self._draw_card(state, pid, 1):
                return
        if "varga_g1_ride" in old_vg.skills:
            if not self._soul_charge(state, pid, 1):
                return
        if "rezael_g1_ride" in old_vg.skills:
            if not self._soul_charge(state, pid, 1):
                return
        if "blangdmire_g1_ride" in old_vg.skills:
            if not self._soul_charge(state, pid, 2):
                return
        if "lianorn_g1_ride" in old_vg.skills:
            if not self._soul_charge(state, pid, 1):
                return

        # Trigger Energy Cycler discarded for Ride Deck: EB3 -> Draw 1
        if discarded_for_ride_deck is not None:
            dc = self._cards[discarded_for_ride_deck]
            if "energy_cycler_draw" in dc.skills and p.energy >= 3:
                self._queue_skill(
                    state,
                    PendingSkill(kind="energy_cycler", player=pid, resume_step="main"),
                )

        # Trigger "when placed on VC" abilities on new VG
        if "varga_g2_ride" in new_vg.skills and p.face_up_damage >= 1:
            self._queue_skill(
                state,
                PendingSkill(kind="varga_g2_ride", player=pid, resume_step="main"),
            )
        if "rezael_g2_ride" in new_vg.skills and p.face_up_damage >= 1:
            self._queue_skill(
                state,
                PendingSkill(kind="rezael_g2_ride", player=pid, resume_step="main"),
            )
        if "blangdmire_g2_ride" in new_vg.skills and len(p.soul) >= 2:
            self._bind_from_soul(p, 2)
            if not self._draw_card(state, pid, 1):
                return
        if "lianorn_g2_ride" in new_vg.skills and p.face_up_damage >= 1:
            self._queue_skill(
                state,
                PendingSkill(kind="lianorn_g2_ride", player=pid, resume_step="main"),
            )

        self._dispatch_next_skill_or_resume(state, "main", rng)

    # =========================================================================
    # PHASE 2: MAIN PHASE
    # =========================================================================

    def _can_play_normal_order(self, state: GameState, pid: int, c: CardDef) -> bool:
        p = state.players[pid]
        opp = state.players[1 - pid]
        if "scorching_order" in c.skills:
            return p.energy >= 3 and any(opp.circles[rc].card_id >= 0 for rc in RG_CIRCLES)
        if "miracle_order" in c.skills:
            return p.face_up_damage >= 1
        if "abyssal_order" in c.skills:
            return len(p.deck) >= 3
        if "condensation_order" in c.skills:
            return p.face_up_damage >= 1 and len(self._get_drop_revive_candidates(p, max_grade=3)) > 0
        return False

    def _can_use_unit_act(self, state: GameState, pid: int, circ: int) -> bool:
        p = state.players[pid]
        slot = p.circles[circ]
        if slot.card_id < 0 or slot.used_act:
            return False
        if circ == CIRCLE_VC and p.vg_skills_nullified:
            return False
        c = self._cards[slot.card_id]
        skills = c.skills
        if not skills:
            return False
        opp = state.players[1 - pid]
        opp_vg = self._cards[opp.circles[CIRCLE_VC].card_id]

        if circ == CIRCLE_VC:
            if "rezael_vc" in skills:
                # Divine Skill [ACT](VC): when opp VG is G3+ and not yet used
                if not p.divine_skill_used and opp_vg.grade >= 3:
                    return True
            if "lianorn_vc" in skills:
                if p.face_up_damage >= 1 and len(self._get_drop_revive_candidates(p, max_grade=1)) > 0:
                    return True
        else:
            if "midhat_cc" in skills and len(p.soul) >= 1:
                return True
            if "teithfallt_filter" in skills and p.energy >= 3:
                return True
            if "zamuug_ramp" in skills and len(p.deck) >= 3:
                return True
        return False

    def _step_main(self, state: GameState, action: int, rng: random.Random) -> None:
        pid = state.turn_player
        p = state.players[pid]

        if action == ACT_PASS:
            # Going-first player CANNOT attack on Turn 1!
            if state.turn_number == 1 and pid == state.first_player:
                self._end_turn(state, rng)
            else:
                state.phase = Phase.BATTLE_SELECT
                state.decision_player = pid
            return

        if action == ACT_SWAP_LEFT:
            p.circles[CIRCLE_FL], p.circles[CIRCLE_BL] = p.circles[CIRCLE_BL], p.circles[CIRCLE_FL]
            p.swapped_left = True
            return

        if action == ACT_SWAP_RIGHT:
            p.circles[CIRCLE_FR], p.circles[CIRCLE_BR] = p.circles[CIRCLE_BR], p.circles[CIRCLE_FR]
            p.swapped_right = True
            return

        if action == ACT_ENERGY_DRAW:
            if p.pay_eb(ENERGY_DRAW_COST):
                p.used_energy_draw = True
                self._draw_card(state, pid, 1)
            return

        if ACT_CALL_BASE <= action < ACT_ORDER_BASE:
            h, rc = decode_call_action(action)
            cid = p.remove_hand_index(h, revealed_publicly=True)
            self._place_unit_on_rc(state, pid, rc, cid, from_drop=False, resume_step="main")
            if not state.is_terminal:
                self._dispatch_next_skill_or_resume(state, "main", rng)
            return

        if ACT_ORDER_BASE <= action < ACT_ENERGY_DRAW:
            h = action - ACT_ORDER_BASE
            cid = p.remove_hand_index(h, revealed_publicly=True)
            p.order_played_this_turn = True
            c = self._cards[cid]
            p.drop.append(cid)

            if "scorching_order" in c.skills and p.pay_eb(3):
                self._queue_skill(
                    state,
                    PendingSkill(kind="scorching_retire", player=pid, resume_step="main"),
                )
            elif "miracle_order" in c.skills and p.pay_cb(1):
                if not self._draw_card(state, pid, 1):
                    return
                cands = self._get_drop_revive_candidates(p, max_grade=2)
                if cands:
                    self._queue_skill(
                        state,
                        PendingSkill(
                            kind="revive_pick",
                            player=pid,
                            resume_step="main",
                            revive_candidates=cands,
                            revive_remaining=1,
                            revive_power_bonus=0,
                        ),
                    )
            elif "abyssal_order" in c.skills:
                if not self._soul_charge(state, pid, 1):
                    return
                self._bind_from_soul(p, 2)
                p.circles[CIRCLE_VC].turn_power += 5_000
                if len(p.bind_face_down) >= 4:
                    p.counter_charge(1)
            elif "condensation_order" in c.skills and p.pay_cb(1):
                cands = self._get_drop_revive_candidates(p, max_grade=3)
                if cands:
                    self._queue_skill(
                        state,
                        PendingSkill(
                            kind="revive_pick",
                            player=pid,
                            resume_step="main",
                            revive_candidates=cands,
                            revive_remaining=1,
                            revive_power_bonus=5_000,
                        ),
                    )
            self._dispatch_next_skill_or_resume(state, "main", rng)
            return

        if ACT_UNIT_ACT_BASE <= action < ACT_ATTACK_BASE:
            circ = action - ACT_UNIT_ACT_BASE
            slot = p.circles[circ]
            c = self._cards[slot.card_id]
            slot.used_act = True

            if circ == CIRCLE_VC and "rezael_vc" in c.skills:
                # Rezael Divine Skill: shuffle up to 3 Critical triggers from Drop back into Deck,
                # give front row +5,000, and activate Miracle 6th-damage heal until end of opp turn!
                p.divine_skill_used = True
                returned = 0
                new_drop: List[int] = []
                for dcid in p.drop:
                    if returned < 3 and self._cards[dcid].trigger == TriggerType.CRITICAL:
                        p.deck.append(dcid)
                        returned += 1
                    else:
                        new_drop.append(dcid)
                p.drop = new_drop
                if returned > 0:
                    rng.shuffle(p.deck)
                for fc in FRONT_CIRCLES:
                    if p.circles[fc].card_id >= 0:
                        p.circles[fc].turn_power += 5_000
                p.miracle_heal_active = True

            elif circ == CIRCLE_VC and "lianorn_vc" in c.skills and p.pay_cb(1):
                for bc in BACK_RG_CIRCLES:
                    if p.circles[bc].card_id >= 0:
                        p.circles[bc].turn_power += 2_000
                cands = self._get_drop_revive_candidates(p, max_grade=1)
                if cands:
                    self._queue_skill(
                        state,
                        PendingSkill(
                            kind="revive_pick",
                            player=pid,
                            resume_step="main",
                            revive_candidates=cands,
                            revive_remaining=1,
                            revive_power_bonus=2_000,
                            revive_back_row_only=True,
                        ),
                    )

            elif "midhat_cc" in c.skills and p.pay_sb(1):
                slot.turn_power += 5_000

            elif "teithfallt_filter" in c.skills and p.pay_eb(3):
                if not self._draw_card(state, pid, 1):
                    return
                if p.hand:
                    self._queue_skill(
                        state,
                        PendingSkill(kind="teithfallt_discard", player=pid, resume_step="main"),
                    )

            elif "zamuug_ramp" in c.skills:
                self._retire_circle(state, pid, circ)
                if not self._soul_charge(state, pid, 1):
                    return
                self._bind_from_soul(p, 2)

            self._dispatch_next_skill_or_resume(state, "main", rng)

    # =========================================================================
    # PHASE 3: BATTLE PHASE — ATTACK DECLARATION
    # =========================================================================

    def _step_battle_select(self, state: GameState, action: int, rng: random.Random) -> None:
        if action == ACT_PASS:
            self._end_turn(state, rng)
            return

        atk, tgt, boost = decode_attack_action(action)
        pid = state.turn_player
        p = state.players[pid]
        opp = state.players[1 - pid]
        opp_vg = self._cards[opp.circles[CIRCLE_VC].card_id]

        b = state.battle
        b.clear()
        b.active = True
        b.attacker_circle = atk
        b.target_circle = tgt

        p.battles_this_turn += 1
        if atk == CIRCLE_VC:
            p.vg_attacks_this_turn += 1

        atk_slot = p.circles[atk]
        atk_slot.rested = True
        atk_card = self._cards[atk_slot.card_id]

        if boost == 1:
            behind = BEHIND_CIRCLE[atk]
            p.circles[behind].rested = True
            b.boost_circles.append(behind)
            b_card = self._cards[p.circles[behind].card_id]
            if "painkiller_angel" in b_card.skills:
                b.pending_painkiller_circle = behind
            if "sucuse_boost" in b_card.skills and atk == CIRCLE_VC and p.energy >= 2:
                self._queue_skill(
                    state,
                    PendingSkill(
                        kind="sucuse_boost",
                        player=pid,
                        source_circle=behind,
                        resume_step="guard",
                    ),
                )

        # Queue On-Attack [AUTO] skills
        if atk == CIRCLE_VC and not p.vg_skills_nullified:
            if (
                "varga_vc" in atk_card.skills
                and tgt == CIRCLE_VC
                and not atk_slot.used_auto
                and p.face_up_damage >= 1
            ):
                self._queue_skill(
                    state,
                    PendingSkill(kind="varga_attack", player=pid, source_circle=CIRCLE_VC, resume_step="guard"),
                )

            if (
                "rezael_vc" in atk_card.skills
                and tgt == CIRCLE_VC
                and p.face_up_damage >= 1
                and p.damage_count >= 1
            ):
                cands = self._get_drop_revive_candidates(p, max_grade=min(3, p.damage_count))
                if cands:
                    self._queue_skill(
                        state,
                        PendingSkill(kind="rezael_attack", player=pid, source_circle=CIRCLE_VC, resume_step="guard"),
                    )

            if "blangdmire_vc" in atk_card.skills and tgt == CIRCLE_VC:
                if p.face_up_damage >= 1 and len(p.soul) >= 2:
                    self._queue_skill(
                        state,
                        PendingSkill(kind="blangdmire_attack", player=pid, source_circle=CIRCLE_VC, resume_step="guard"),
                    )
                if (
                    not p.divine_skill_used
                    and opp_vg.grade >= 3
                    and len(p.bind_face_down) >= 8
                ):
                    self._queue_skill(
                        state,
                        PendingSkill(kind="blangdmire_divine", player=pid, source_circle=CIRCLE_VC, resume_step="guard"),
                    )

            if "lianorn_vc" in atk_card.skills and tgt == CIRCLE_VC and boost == 1 and len(p.soul) >= 1:
                other_back = [
                    bc for bc in BACK_RG_CIRCLES
                    if bc not in b.boost_circles
                    and p.circles[bc].card_id >= 0
                    and not p.circles[bc].rested
                    and self._cards[p.circles[bc].card_id].has_boost
                ]
                if other_back:
                    self._queue_skill(
                        state,
                        PendingSkill(kind="lianorn_triple_boost", player=pid, source_circle=CIRCLE_VC, resume_step="guard"),
                    )
        elif atk != CIRCLE_VC:
            if "blazembar" in atk_card.skills and p.energy >= 2:
                self._queue_skill(
                    state,
                    PendingSkill(kind="blazembar", player=pid, source_circle=atk, resume_step="guard"),
                )
            if "sajess_sb_10k" in atk_card.skills and opp_vg.grade >= 3 and len(p.soul) >= 1:
                self._queue_skill(
                    state,
                    PendingSkill(kind="sajess_attack", player=pid, source_circle=atk, resume_step="guard"),
                )
            if (
                "veidrock" in atk_card.skills
                and p.energy >= 3
                and "blangdmire_vc" in self._cards[p.circles[CIRCLE_VC].card_id].skills
                and self.get_unit_crit(state, pid, atk) <= 1
            ):
                self._queue_skill(
                    state,
                    PendingSkill(kind="veidrock_attack", player=pid, source_circle=atk, resume_step="guard"),
                )

        self._dispatch_next_skill_or_resume(state, "guard", rng)

    # =========================================================================
    # PHASE 4 & 5: GUARD STEP
    # =========================================================================

    def _enter_guard_step(self, state: GameState) -> None:
        state.phase = Phase.GUARD
        state.decision_player = 1 - state.turn_player

    def _step_guard(self, state: GameState, action: int, rng: random.Random) -> None:
        def_pid = state.decision_player
        p = state.players[def_pid]
        b = state.battle

        if action == ACT_PASS:
            self._start_drive_checks(state, rng)
            return

        if action == ACT_INTERCEPT_FL or action == ACT_INTERCEPT_FR:
            circ = CIRCLE_FL if action == ACT_INTERCEPT_FL else CIRCLE_FR
            cid = p.circles[circ].card_id
            p.circles[circ].clear()
            b.guard_cards.append(cid)
            b.guard_shield += self.get_card_shield(state, def_pid, cid)
            return

        if ACT_GUARD_HAND_BASE <= action < ACT_DISCARD_HAND_BASE:
            h = action - ACT_GUARD_HAND_BASE
            cid = p.remove_hand_index(h, revealed_publicly=True)
            c = self._cards[cid]

            if "elementaria_sanctitude" in c.skills:
                p.order_played_this_turn = True
                p.removed.append(cid)
                b.perfect_guarded = True
                # Free against Triple Drive (drive >= 3); otherwise discard 1 card from hand
                if self.get_attack_drive(state) < 3 and len(p.hand) > 0:
                    b.pending_discard_is_elem = True
                    state.phase = Phase.GUARD_DISCARD
                    state.decision_player = def_pid
                return

            if "pg_unit" in c.skills:
                b.guard_cards.append(cid)
                b.perfect_guarded = True
                # Standard PG rule: discard 1 card; if hand is now empty, discard is waived!
                if len(p.hand) > 0:
                    b.pending_discard_is_elem = False
                    state.phase = Phase.GUARD_DISCARD
                    state.decision_player = def_pid
                return

            # Normal or Trigger shield guardian
            b.guard_cards.append(cid)
            b.guard_shield += self.get_card_shield(state, def_pid, cid)

    def _step_guard_discard(self, state: GameState, action: int) -> None:
        def_pid = state.decision_player
        p = state.players[def_pid]
        if ACT_DISCARD_HAND_BASE <= action < ACT_INTERCEPT_FL:
            h = action - ACT_DISCARD_HAND_BASE
            if h < len(p.hand):
                dcid = p.remove_hand_index(h, revealed_publicly=True)
                p.drop.append(dcid)
        state.phase = Phase.GUARD
        state.decision_player = def_pid

    # =========================================================================
    # DRIVE CHECKS, TRIGGER RESOLUTION, DAMAGE CHECKS
    # =========================================================================

    def _start_drive_checks(self, state: GameState, rng: random.Random) -> None:
        state.battle.drives_remaining = self.get_attack_drive(state)
        self._resolve_next_drive_check(state, rng)

    def _resolve_next_drive_check(self, state: GameState, rng: random.Random) -> None:
        if state.is_terminal:
            return
        b = state.battle
        if b.drives_remaining <= 0:
            self._resolve_damage_step(state, rng)
            return

        b.drives_remaining -= 1
        atk_pid = state.turn_player
        p = state.players[atk_pid]
        if len(p.deck) == 0:
            self._end_game(state, 1 - atk_pid, "deck_out")
            return

        cid = p.deck.pop()
        if self._check_deck_out(state, atk_pid):
            return

        c = self._cards[cid]
        if c.trigger == TriggerType.NONE:
            p.add_hand_card(cid, revealed_publicly=True)
            self._resolve_next_drive_check(state, rng)
            return

        # Trigger revealed during Drive Check!
        if c.trigger == TriggerType.OVER:
            p.removed.append(cid)
        else:
            p.add_hand_card(cid, revealed_publicly=True)

        self._begin_trigger_resolution(state, atk_pid, cid, is_drive=True, rng=rng)

    def _resolve_damage_step(self, state: GameState, rng: random.Random) -> None:
        if state.is_terminal:
            return
        b = state.battle
        atk_pid = state.turn_player
        def_pid = 1 - atk_pid

        if b.perfect_guarded:
            self._close_battle(state, rng)
            return

        atk_power = self.get_attack_power(state)
        def_power = self.get_unit_power(state, def_pid, b.target_circle) + b.guard_shield

        if atk_power < def_power:
            self._close_battle(state, rng)
            return

        # Attack HITS!
        if b.target_circle != CIRCLE_VC:
            self._retire_circle(state, def_pid, b.target_circle)
            self._close_battle(state, rng)
            return

        # Vanguard hit -> resolve Critical damage checks one by one
        b.damage_remaining = self.get_unit_crit(state, atk_pid, b.attacker_circle)
        self._resolve_next_damage_check(state, rng)

    def _resolve_next_damage_check(self, state: GameState, rng: random.Random) -> None:
        if state.is_terminal:
            return
        b = state.battle
        if b.damage_remaining <= 0:
            self._close_battle(state, rng)
            return

        b.damage_remaining -= 1
        def_pid = 1 - state.turn_player
        p = state.players[def_pid]
        if len(p.deck) == 0:
            self._end_game(state, 1 - def_pid, "deck_out")
            return

        cid = p.deck.pop()
        if self._check_deck_out(state, def_pid):
            return

        c = self._cards[cid]
        if c.trigger == TriggerType.NONE:
            p.damage_cards.append(cid)
            p.damage_face_up.append(True)
            if p.damage_count >= DAMAGE_TO_LOSE:
                self._end_game(state, 1 - def_pid, "six_damage")
                return
            self._resolve_next_damage_check(state, rng)
            return

        # Trigger revealed during Damage Check!
        self._begin_trigger_resolution(state, def_pid, cid, is_drive=False, rng=rng)

    def _heal_one_damage(self, p: PlayerState) -> bool:
        if p.damage_count == 0:
            return False
        # Optimal official choice: heal a face-down damage first if available (preserves CB!)
        heal_idx = -1
        for i, fu in enumerate(p.damage_face_up):
            if not fu:
                heal_idx = i
                break
        if heal_idx < 0:
            heal_idx = len(p.damage_cards) - 1
        healed = p.damage_cards.pop(heal_idx)
        p.damage_face_up.pop(heal_idx)
        p.drop.append(healed)
        return True

    def _begin_trigger_resolution(
        self,
        state: GameState,
        pid: int,
        cid: int,
        is_drive: bool,
        rng: random.Random,
    ) -> None:
        p = state.players[pid]
        opp = state.players[1 - pid]
        b = state.battle
        c = self._cards[cid]

        b.trigger_card_id = cid
        b.trigger_is_drive = is_drive
        b.trigger_player = pid
        b.pending_crit_assign = False
        b.pending_ot_blessfavor_crit = False

        if c.trigger == TriggerType.FRONT:
            for fc in FRONT_CIRCLES:
                if p.circles[fc].card_id >= 0:
                    p.circles[fc].turn_power += TRIGGER_POWER
            self._finish_trigger_resolution(state, rng)
            return

        if c.trigger == TriggerType.DRAW:
            if not self._draw_card(state, pid, 1):
                return

        elif c.trigger == TriggerType.HEAL:
            # Official rule: check damage comparison while trigger is in Trigger Zone (enables 6th dmg heal!)
            if p.damage_count >= opp.damage_count and p.damage_count > 0:
                self._heal_one_damage(p)

        elif c.trigger == TriggerType.CRITICAL:
            # Only grant +1 Crit if this player is the attacker (on defense, crit has no battle effect)
            if is_drive:
                b.pending_crit_assign = True

        elif c.trigger == TriggerType.OVER:
            if not is_drive:
                p.removed.append(cid)
            if not self._draw_card(state, pid, 1):
                return
            if is_drive:
                if c.over_bonus == OverTriggerBonus.DRAGVEDA:
                    p.circles[CIRCLE_VC].rested = False
                elif c.over_bonus == OverTriggerBonus.AMARTINOA:
                    p.amartinoa_active = True
                elif c.over_bonus == OverTriggerBonus.GALLMAGEHELD:
                    p.gallmageheld_active = True
                elif c.over_bonus == OverTriggerBonus.BLESSFAVOR:
                    if not self._draw_card(state, pid, 1):
                        return
                    for fc in FRONT_CIRCLES:
                        if p.circles[fc].card_id >= 0:
                            p.circles[fc].turn_power += TRIGGER_POWER
                    if p.damage_count >= opp.damage_count and p.damage_count > 0:
                        self._heal_one_damage(p)
                    b.pending_ot_blessfavor_crit = True

        # Choose unit to receive +10k (or +100M for OverTrigger)
        occupied = [ci for ci in range(NUM_CIRCLES) if p.circles[ci].card_id >= 0]
        if len(occupied) == 1:
            # Forced single choice (only VC on field) -> auto-apply to avoid trivial 1-action step
            self._apply_trigger_power(state, occupied[0], rng)
        else:
            state.phase = Phase.TRIGGER_POWER
            state.decision_player = pid

    def _apply_trigger_power(self, state: GameState, circle: int, rng: random.Random) -> None:
        b = state.battle
        pid = b.trigger_player
        p = state.players[pid]
        c = self._cards[b.trigger_card_id]
        bonus = OVER_TRIGGER_POWER if c.trigger == TriggerType.OVER else TRIGGER_POWER
        p.circles[circle].turn_power += bonus

        if b.pending_crit_assign or b.pending_ot_blessfavor_crit:
            b.pending_crit_assign = False
            b.pending_ot_blessfavor_crit = False
            occupied = [ci for ci in range(NUM_CIRCLES) if p.circles[ci].card_id >= 0]
            if len(occupied) == 1:
                p.circles[occupied[0]].turn_crit += 1
                self._finish_trigger_resolution(state, rng)
            else:
                state.phase = Phase.TRIGGER_CRIT
                state.decision_player = pid
        else:
            self._finish_trigger_resolution(state, rng)

    def _step_trigger_power(self, state: GameState, action: int, rng: random.Random) -> None:
        circle = action - ACT_TARGET_OWN_BASE
        self._apply_trigger_power(state, circle, rng)

    def _step_trigger_crit(self, state: GameState, action: int, rng: random.Random) -> None:
        circle = action - ACT_TARGET_OWN_BASE
        pid = state.battle.trigger_player
        state.players[pid].circles[circle].turn_crit += 1
        self._finish_trigger_resolution(state, rng)

    def _finish_trigger_resolution(self, state: GameState, rng: random.Random) -> None:
        if state.is_terminal:
            return
        b = state.battle
        if b.trigger_is_drive:
            self._resolve_next_drive_check(state, rng)
            return

        # Damage check trigger finishes: place non-Over trigger face-up in Damage Zone!
        def_pid = b.trigger_player
        p = state.players[def_pid]
        c = self._cards[b.trigger_card_id]
        if c.trigger != TriggerType.OVER:
            p.damage_cards.append(b.trigger_card_id)
            p.damage_face_up.append(True)

        # Check 6th damage (with Rezael Miracle Heal!)
        if p.damage_count >= DAMAGE_TO_LOSE:
            if p.miracle_heal_active and c.trigger == TriggerType.CRITICAL:
                p.miracle_heal_active = False
                self._heal_one_damage(p)
            else:
                self._end_game(state, 1 - def_pid, "six_damage")
                return

        self._resolve_next_damage_check(state, rng)

    # =========================================================================
    # CLOSE BATTLE & END-OF-BATTLE SKILLS
    # =========================================================================

    def _close_battle(self, state: GameState, rng: random.Random) -> None:
        if state.is_terminal:
            return
        b = state.battle
        atk_pid = state.turn_player
        def_pid = 1 - atk_pid
        atk_p = state.players[atk_pid]
        def_p = state.players[def_pid]

        # Move Guardians to defender's Drop Zone
        def_p.drop.extend(b.guard_cards)
        b.guard_cards.clear()

        # Reset per-battle modifiers
        for pl in state.players:
            for slot in pl.circles:
                slot.reset_battle()

        # Varga scheduled end-of-battle stand (mandatory part of already-paid skill!)
        if b.pending_varga_restand:
            b.pending_varga_restand = False
            atk_p.circles[CIRCLE_VC].rested = False
            atk_p.circles[CIRCLE_VC].turn_drive_mod -= 2

        # Queue optional End-of-Battle skills
        # 1. Varga Divine Skill: 3rd VG attack with Drive +2!
        vg_card = self._cards[atk_p.circles[CIRCLE_VC].card_id]
        opp_vg = self._cards[def_p.circles[CIRCLE_VC].card_id]
        if (
            b.attacker_circle == CIRCLE_VC
            and b.target_circle == CIRCLE_VC
            and "varga_vc" in vg_card.skills
            and not atk_p.vg_skills_nullified
            and not atk_p.divine_skill_used
            and opp_vg.grade >= 3
            and def_p.damage_count >= 4
            and atk_p.vg_attacks_this_turn >= 2
            and atk_p.face_up_damage >= 1
        ):
            self._queue_skill(
                state,
                PendingSkill(kind="varga_divine", player=atk_pid, source_circle=CIRCLE_VC, resume_step="battle_select"),
            )

        # 2. Painkiller Angel end-of-boost draw
        if (
            b.pending_painkiller_circle >= 0
            and atk_p.circles[b.pending_painkiller_circle].card_id >= 0
            and len(atk_p.soul) >= 1
        ):
            self._queue_skill(
                state,
                PendingSkill(
                    kind="painkiller",
                    player=atk_pid,
                    source_circle=b.pending_painkiller_circle,
                    resume_step="battle_select",
                ),
            )

        # 3. Rosarium Fairy restand after Triple-Boosted Lianorn attack
        if b.attacker_circle == CIRCLE_VC and b.triple_boosted and atk_p.face_up_damage >= 1:
            for rc in FRONT_RG_CIRCLES:
                sl = atk_p.circles[rc]
                if sl.card_id >= 0 and sl.rested and "rosarium_restand" in self._cards[sl.card_id].skills:
                    self._queue_skill(
                        state,
                        PendingSkill(kind="rosarium", player=atk_pid, source_circle=rc, resume_step="battle_select"),
                    )

        b.clear()
        self._dispatch_next_skill_or_resume(state, "battle_select", rng)

    # =========================================================================
    # SKILL QUEUE & PROMPT RESOLUTION
    # =========================================================================

    def _queue_skill(self, state: GameState, ps: PendingSkill) -> None:
        state.pending_queue.append(ps)

    def _dispatch_next_skill_or_resume(
        self,
        state: GameState,
        default_resume: str,
        rng: random.Random,
    ) -> None:
        if state.is_terminal:
            return

        while state.pending_queue:
            ps = state.pending_queue.pop(0)
            p = state.players[ps.player]
            opp = state.players[1 - ps.player]

            # Re-verify dynamic legality before prompting (costs/targets might have changed)
            if ps.kind == "boulder_axe":
                if p.face_up_damage < 1:
                    continue
                if not any("boulder_axe" in self._cards[cid].skills for cid in p.drop):
                    continue
            elif ps.kind == "rosarium":
                if p.face_up_damage < 1 or p.circles[ps.source_circle].card_id < 0 or not p.circles[ps.source_circle].rested:
                    continue
            elif ps.kind == "painkiller":
                if len(p.soul) < 1 or p.circles[ps.source_circle].card_id < 0:
                    continue
            elif ps.kind == "blangdmire_retire":
                if not any(opp.circles[c].card_id >= 0 for c in FRONT_RG_CIRCLES):
                    continue
            elif ps.kind == "scorching_retire":
                if not any(opp.circles[c].card_id >= 0 for c in RG_CIRCLES):
                    continue
            elif ps.kind == "blazembar_target":
                if not any(c != ps.source_circle and p.circles[c].card_id >= 0 for c in FRONT_RG_CIRCLES):
                    continue
            elif ps.kind == "teithfallt_discard":
                if not p.hand:
                    continue

            state.pending = ps
            state.decision_player = ps.player

            if ps.kind in ("blangdmire_retire", "scorching_retire", "varga_g2_retire"):
                state.phase = Phase.SKILL_TARGET_OPP
            elif ps.kind in ("blazembar_target", "scorching_buff"):
                state.phase = Phase.SKILL_TARGET_OWN
            elif ps.kind == "teithfallt_discard":
                state.phase = Phase.SKILL_DISCARD
            elif ps.kind in ("revive_pick", "rezael_revive_pick"):
                state.phase = Phase.SKILL_REVIVE
            else:
                state.phase = Phase.SKILL_PROMPT
            return

        state.pending = None
        if default_resume == "main":
            state.phase = Phase.MAIN
            state.decision_player = state.turn_player
        elif default_resume == "guard":
            self._enter_guard_step(state)
        elif default_resume == "battle_select":
            state.phase = Phase.BATTLE_SELECT
            state.decision_player = state.turn_player

    def _step_skill_prompt(self, state: GameState, action: int, rng: random.Random) -> None:
        ps = state.pending
        assert ps is not None
        resume = ps.resume_step
        pid = ps.player
        p = state.players[pid]
        opp = state.players[1 - pid]

        if action == ACT_ACCEPT:
            k = ps.kind

            if k == "energy_cycler":
                if p.pay_eb(3):
                    self._draw_card(state, pid, 1)

            elif k == "varga_g2_ride":
                if p.pay_cb(1):
                    if any(opp.circles[rc].card_id >= 0 for rc in RG_CIRCLES):
                        state.pending_queue.insert(
                            0,
                            PendingSkill(kind="varga_g2_retire", player=pid, resume_step=resume),
                        )
                    else:
                        self._draw_card(state, pid, 1)

            elif k == "rezael_g2_ride":
                if p.pay_cb(1):
                    if self._draw_card(state, pid, 1):
                        self._mill_card(state, pid, 1)

            elif k == "lianorn_g2_ride":
                if p.pay_cb(1):
                    if self._draw_card(state, pid, 1):
                        self._soul_charge(state, pid, 1)

            elif k == "nobia_drop":
                if p.pay_sb(1):
                    p.circles[ps.source_circle].turn_power += 5_000
                    p.counter_charge(1)

            elif k == "twinpulsive":
                if p.pay_sb(1):
                    opp_rgs = sum(1 for rc in RG_CIRCLES if opp.circles[rc].card_id >= 0)
                    p.circles[ps.source_circle].turn_power += 10_000 if opp_rgs <= 2 else 5_000

            elif k == "veidrock_place":
                if p.pay_cb(1):
                    if self._soul_charge(state, pid, 2):
                        self._draw_card(state, pid, 1)

            elif k == "zero_shade_place":
                if p.pay_eb(2):
                    self._bind_from_soul(p, 2)
                    p.circles[ps.source_circle].turn_power += 10_000

            elif k == "diantha_place":
                if p.pay_cb(1):
                    cands = self._get_drop_revive_candidates(p, max_grade=2)
                    if cands:
                        state.pending_queue.insert(
                            0,
                            PendingSkill(
                                kind="revive_pick",
                                player=pid,
                                resume_step=resume,
                                revive_candidates=cands,
                                revive_remaining=1,
                            ),
                        )

            elif k == "varga_attack":
                if p.pay_cb(1):
                    p.circles[CIRCLE_VC].used_auto = True
                    p.circles[CIRCLE_VC].turn_power += 10_000
                    state.battle.pending_varga_restand = True
                    state.battle.pending_boulder_revives = 0
                    # Retire all front-row RGs of both players
                    for rc in FRONT_RG_CIRCLES:
                        self._retire_circle(state, pid, rc, by_varga=True)
                        self._retire_circle(state, 1 - pid, rc, by_varga=False)
                    # Queue Boulder Axe revives
                    for _ in range(state.battle.pending_boulder_revives):
                        state.pending_queue.insert(
                            0,
                            PendingSkill(kind="boulder_axe", player=pid, resume_step=resume),
                        )

            elif k == "boulder_axe":
                if p.pay_cb(1):
                    for idx in range(len(p.drop) - 1, -1, -1):
                        if "boulder_axe" in self._cards[p.drop[idx]].skills:
                            bcid = p.drop.pop(idx)
                            rc = self._best_open_rc(p, prefer_front=True)
                            self._place_unit_on_rc(
                                state, pid, rc, bcid, from_drop=True, power_bonus=10_000, resume_step=resume
                            )
                            break

            elif k == "varga_divine":
                if p.pay_cb(1):
                    p.divine_skill_used = True
                    p.circles[CIRCLE_VC].rested = False
                    p.circles[CIRCLE_VC].turn_drive_mod += 2

            elif k == "blazembar":
                if p.pay_eb(2):
                    p.circles[ps.source_circle].turn_power += 5_000
                    other_front = [
                        c for c in FRONT_RG_CIRCLES
                        if c != ps.source_circle and p.circles[c].card_id >= 0
                    ]
                    if len(other_front) == 1:
                        p.circles[other_front[0]].bounce_on_retire = True
                    elif len(other_front) > 1:
                        state.pending_queue.insert(
                            0,
                            PendingSkill(
                                kind="blazembar_target",
                                player=pid,
                                source_circle=ps.source_circle,
                                resume_step=resume,
                            ),
                        )

            elif k == "rezael_attack":
                if p.pay_cb(1):
                    max_sum = p.damage_count
                    cands = self._get_drop_revive_candidates(p, max_grade=min(3, max_sum))
                    if cands:
                        state.pending_queue.insert(
                            0,
                            PendingSkill(
                                kind="rezael_revive_pick",
                                player=pid,
                                resume_step=resume,
                                revive_candidates=cands,
                                revive_remaining=2,
                                revive_max_grade_sum=max_sum,
                                revive_used_grades=[],
                                revive_power_bonus=5_000 if p.persona_ride_active else 0,
                            ),
                        )

            elif k == "sajess_attack":
                if p.pay_sb(1):
                    p.circles[ps.source_circle].battle_power += 10_000

            elif k == "painkiller":
                if p.pay_sb(1):
                    self._retire_circle(state, pid, ps.source_circle)
                    self._draw_card(state, pid, 1)

            elif k == "blangdmire_attack":
                if p.pay_cb(1):
                    self._bind_from_soul(p, 2)
                    if not self._draw_card(state, pid, 1):
                        return
                    bonus = 5_000 * min(5, len(p.bind_face_down) // 2)
                    p.circles[CIRCLE_VC].turn_power += bonus
                    if len(p.bind_face_down) >= 4:
                        for rc in FRONT_RG_CIRCLES:
                            if p.circles[rc].card_id >= 0:
                                p.circles[rc].turn_power += 5_000
                        if any(opp.circles[c].card_id >= 0 for c in FRONT_RG_CIRCLES):
                            state.pending_queue.insert(
                                0,
                                PendingSkill(kind="blangdmire_retire", player=pid, resume_step=resume),
                            )

            elif k == "blangdmire_divine":
                p.divine_skill_used = True
                p.circles[CIRCLE_VC].battle_crit += 1
                opp.sentinel_locked = True
                opp.vg_skills_nullified = True

            elif k == "veidrock_attack":
                if p.pay_eb(3):
                    p.circles[ps.source_circle].battle_power += 5_000
                    p.circles[ps.source_circle].battle_crit += 1

            elif k == "lianorn_triple_boost":
                if p.pay_sb(1):
                    b = state.battle
                    for bc in BACK_RG_CIRCLES:
                        if (
                            bc not in b.boost_circles
                            and p.circles[bc].card_id >= 0
                            and not p.circles[bc].rested
                            and self._cards[p.circles[bc].card_id].has_boost
                        ):
                            p.circles[bc].rested = True
                            b.boost_circles.append(bc)
                    if len(b.boost_circles) == 3:
                        b.triple_boosted = True
                        p.circles[CIRCLE_VC].battle_power += 5_000
                        p.circles[CIRCLE_VC].turn_drive_mod += 1

            elif k == "sucuse_boost":
                if p.pay_eb(2):
                    p.circles[ps.source_circle].battle_power += 5_000
                    self._soul_charge(state, pid, 1)

            elif k == "rosarium":
                if p.pay_cb(1):
                    sl = p.circles[ps.source_circle]
                    sl.rested = False
                    sl.turn_power += 5_000

        self._dispatch_next_skill_or_resume(state, resume, rng)

    def _step_skill_target_own(self, state: GameState, action: int, rng: random.Random) -> None:
        ps = state.pending
        assert ps is not None
        resume = ps.resume_step
        pid = ps.player
        p = state.players[pid]

        if ACT_TARGET_OWN_BASE <= action < ACT_TARGET_OPP_BASE:
            circ = action - ACT_TARGET_OWN_BASE
            if ps.kind == "blazembar_target":
                p.circles[circ].bounce_on_retire = True
            elif ps.kind == "scorching_buff":
                p.circles[circ].turn_power += 5_000

        self._dispatch_next_skill_or_resume(state, resume, rng)

    def _step_skill_target_opp(self, state: GameState, action: int, rng: random.Random) -> None:
        ps = state.pending
        assert ps is not None
        resume = ps.resume_step
        pid = ps.player

        if ACT_TARGET_OPP_BASE <= action < ACT_REVIVE_BASE:
            circ = action - ACT_TARGET_OPP_BASE
            self._retire_circle(state, 1 - pid, circ)
            if ps.kind == "scorching_retire":
                state.pending_queue.insert(
                    0,
                    PendingSkill(kind="scorching_buff", player=pid, resume_step=resume),
                )

        self._dispatch_next_skill_or_resume(state, resume, rng)

    def _step_skill_discard(self, state: GameState, action: int, rng: random.Random) -> None:
        ps = state.pending
        assert ps is not None
        resume = ps.resume_step
        pid = ps.player
        p = state.players[pid]

        if ACT_DISCARD_HAND_BASE <= action < ACT_INTERCEPT_FL:
            h = action - ACT_DISCARD_HAND_BASE
            if h < len(p.hand):
                dcid = p.remove_hand_index(h, revealed_publicly=True)
                p.drop.append(dcid)

        self._dispatch_next_skill_or_resume(state, resume, rng)

    def _step_skill_revive(self, state: GameState, action: int, rng: random.Random) -> None:
        ps = state.pending
        assert ps is not None
        resume = ps.resume_step
        pid = ps.player
        p = state.players[pid]

        if ACT_REVIVE_BASE <= action < ACT_REVIVE_BASE + MAX_REVIVE_CANDIDATES:
            idx = action - ACT_REVIVE_BASE
            if idx < len(ps.revive_candidates):
                chosen_cid = ps.revive_candidates[idx]
                if chosen_cid in p.drop:
                    p.drop.remove(chosen_cid)
                    c = self._cards[chosen_cid]
                    prefer_front = c.grade >= 2
                    rc = self._best_open_rc(
                        p, back_row_only=ps.revive_back_row_only, prefer_front=prefer_front
                    )
                    self._place_unit_on_rc(
                        state,
                        pid,
                        rc,
                        chosen_cid,
                        from_drop=True,
                        power_bonus=ps.revive_power_bonus,
                        resume_step=resume,
                    )

                    # Rezael can revive a 2nd unit with a DIFFERENT grade and remaining grade budget!
                    if ps.kind == "rezael_revive_pick" and ps.revive_remaining > 1:
                        rem_sum = ps.revive_max_grade_sum - c.grade
                        used_grades = ps.revive_used_grades + [c.grade]
                        if rem_sum >= 0:
                            next_cands = self._get_drop_revive_candidates(
                                p, max_grade=min(3, rem_sum), excluded_grades=used_grades
                            )
                            if next_cands:
                                state.pending_queue.insert(
                                    0,
                                    PendingSkill(
                                        kind="rezael_revive_pick",
                                        player=pid,
                                        resume_step=resume,
                                        revive_candidates=next_cands,
                                        revive_remaining=ps.revive_remaining - 1,
                                        revive_max_grade_sum=rem_sum,
                                        revive_used_grades=used_grades,
                                        revive_power_bonus=ps.revive_power_bonus,
                                    ),
                                )

        self._dispatch_next_skill_or_resume(state, resume, rng)

    # =========================================================================
    # HUMAN-READABLE ACTION DESCRIBER (FOR INTERACTIVE PLAY & REPLAYS!)
    # =========================================================================

    def describe_action(self, state: GameState, action: int) -> str:
        pid = state.decision_player
        p = state.players[pid]
        opp = state.players[1 - pid]
        from .constants import CIRCLE_NAMES

        if action == ACT_PASS:
            labels = {
                Phase.MULLIGAN: "Confirm Mulligan",
                Phase.RIDE: "Skip Ride",
                Phase.MAIN: "End Main Phase -> Battle",
                Phase.BATTLE_SELECT: "End Battle Phase -> End Turn",
                Phase.GUARD: "Finish Guarding (No More Guard)",
                Phase.SKILL_PROMPT: f"Decline Skill ({state.pending.kind if state.pending else ''})",
                Phase.SKILL_REVIVE: "Stop Reviving",
            }
            return labels.get(state.phase, "Pass")

        if action == ACT_ACCEPT:
            return f"Activate Skill ({state.pending.kind if state.pending else ''})"
        if action == ACT_SWAP_LEFT:
            return "Swap Left Column (FL <-> BL)"
        if action == ACT_SWAP_RIGHT:
            return "Swap Right Column (FR <-> BR)"
        if ACT_MULLIGAN_BASE <= action < ACT_RIDE_DECK_BASE:
            i = action - ACT_MULLIGAN_BASE
            cname = self._cards[p.hand[i]].name if i < len(p.hand) else "?"
            return f"Mulligan Bottom [{i}] {cname}"
        if ACT_RIDE_DECK_BASE <= action < ACT_RIDE_HAND_BASE:
            h = action - ACT_RIDE_DECK_BASE
            dc = self._cards[p.hand[h]].name if h < len(p.hand) else "?"
            rc = self._cards[p.ride_deck[0]].name if p.ride_deck else "?"
            return f"Ride Deck -> {rc} (Discard [{h}] {dc})"
        if ACT_RIDE_HAND_BASE <= action < ACT_CALL_BASE:
            h = action - ACT_RIDE_HAND_BASE
            cname = self._cards[p.hand[h]].name if h < len(p.hand) else "?"
            return f"Ride from Hand [{h}] {cname}"
        if ACT_CALL_BASE <= action < ACT_ORDER_BASE:
            h, rc = decode_call_action(action)
            cname = self._cards[p.hand[h]].name if h < len(p.hand) else "?"
            return f"Call [{h}] {cname} -> {CIRCLE_NAMES[rc]}"
        if ACT_ORDER_BASE <= action < ACT_ENERGY_DRAW:
            h = action - ACT_ORDER_BASE
            cname = self._cards[p.hand[h]].name if h < len(p.hand) else "?"
            return f"Play Order [{h}] {cname}"
        if action == ACT_ENERGY_DRAW:
            return "Energy Generator [ACT]: EB7 -> Draw 1"
        if ACT_UNIT_ACT_BASE <= action < ACT_ATTACK_BASE:
            c = action - ACT_UNIT_ACT_BASE
            cname = self._cards[p.circles[c].card_id].name if p.circles[c].card_id >= 0 else "?"
            return f"Unit [ACT] {CIRCLE_NAMES[c]} ({cname})"
        if ACT_ATTACK_BASE <= action < ACT_GUARD_HAND_BASE:
            atk, tgt, boost = decode_attack_action(action)
            aname = self._cards[p.circles[atk].card_id].name if p.circles[atk].card_id >= 0 else "?"
            tname = self._cards[opp.circles[tgt].card_id].name if opp.circles[tgt].card_id >= 0 else "?"
            btxt = " + BOOST" if boost else ""
            return f"Attack {CIRCLE_NAMES[atk]}({aname}){btxt} -> Opp {CIRCLE_NAMES[tgt]}({tname})"
        if ACT_GUARD_HAND_BASE <= action < ACT_DISCARD_HAND_BASE:
            h = action - ACT_GUARD_HAND_BASE
            if h < len(p.hand):
                cid = p.hand[h]
                c = self._cards[cid]
                if c.is_sentinel:
                    return f"Guard SENTINEL [{h}] {c.name}"
                sh = self.get_card_shield(state, pid, cid)
                return f"Guard [{h}] {c.name} (+{sh:,} Shield)"
            return f"Guard [{h}]"
        if ACT_DISCARD_HAND_BASE <= action < ACT_INTERCEPT_FL:
            h = action - ACT_DISCARD_HAND_BASE
            cname = self._cards[p.hand[h]].name if h < len(p.hand) else "?"
            return f"Discard [{h}] {cname}"
        if action == ACT_INTERCEPT_FL:
            return "Intercept with FL"
        if action == ACT_INTERCEPT_FR:
            return "Intercept with FR"
        if ACT_TARGET_OWN_BASE <= action < ACT_TARGET_OPP_BASE:
            c = action - ACT_TARGET_OWN_BASE
            cname = self._cards[p.circles[c].card_id].name if p.circles[c].card_id >= 0 else "?"
            return f"Target Own {CIRCLE_NAMES[c]} ({cname})"
        if ACT_TARGET_OPP_BASE <= action < ACT_REVIVE_BASE:
            c = action - ACT_TARGET_OPP_BASE
            cname = self._cards[opp.circles[c].card_id].name if opp.circles[c].card_id >= 0 else "?"
            return f"Target Opp {CIRCLE_NAMES[c]} ({cname})"
        if ACT_REVIVE_BASE <= action < ACTION_SPACE_SIZE:
            idx = action - ACT_REVIVE_BASE
            if state.pending and idx < len(state.pending.revive_candidates):
                cname = self._cards[state.pending.revive_candidates[idx]].name
                return f"Revive [{idx}] {cname}"
            return f"Revive [{idx}]"
        return f"Action({action})"
