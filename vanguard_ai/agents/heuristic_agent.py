"""Strong Competitive Heuristic Bot ('ProBot') with exact guard math, attack sequencing, and deck strategy.

Serves two critical roles:
1. Strong, realistic benchmark opponent for measuring RL Elo progression.
2. High-quality teacher for rapid Behavior Cloning warm-start before pure R-NaD self-play.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

import numpy as np

from vanguard_ai.engine.constants import (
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
    BACK_RG_CIRCLES,
    BEHIND_CIRCLE,
    CIRCLE_BC,
    CIRCLE_BL,
    CIRCLE_BR,
    CIRCLE_FL,
    CIRCLE_FR,
    CIRCLE_VC,
    CardKind,
    FRONT_CIRCLES,
    FRONT_RG_CIRCLES,
    MAX_HAND_SLOTS,
    NUM_CIRCLES,
    Phase,
    RG_CIRCLES,
    TriggerType,
    decode_attack_action,
    encode_attack_action,
    encode_call_action,
)
from vanguard_ai.engine.game import VanguardEngine
from vanguard_ai.engine.state import GameState, PlayerState

from .base import Agent


class HeuristicProAgent(Agent):
    """Rule-based competitive Cardfight!! Vanguard Standard player."""

    def __init__(self, name: str = "ProHeuristic", epsilon: float = 0.0) -> None:
        self.name = name
        self.epsilon = epsilon

    def select_action(
        self,
        engine: VanguardEngine,
        state: GameState,
        rng: Optional[random.Random] = None,
    ) -> int:
        mask = engine.legal_action_mask(state)
        legal = np.flatnonzero(mask)
        if len(legal) == 1:
            return int(legal[0])
        if self.epsilon > 0.0 and rng is not None and rng.random() < self.epsilon:
            return int(rng.choice(legal))

        phase = state.phase
        if phase == Phase.MULLIGAN:
            act = self._choose_mulligan(engine, state, mask)
        elif phase == Phase.RIDE:
            act = self._choose_ride(engine, state, mask)
        elif phase == Phase.MAIN:
            act = self._choose_main(engine, state, mask)
        elif phase == Phase.BATTLE_SELECT:
            act = self._choose_attack(engine, state, mask)
        elif phase == Phase.GUARD:
            act = self._choose_guard(engine, state, mask)
        elif phase in (Phase.GUARD_DISCARD, Phase.SKILL_DISCARD):
            act = self._choose_discard(engine, state, mask)
        elif phase == Phase.TRIGGER_POWER:
            act = self._choose_trigger_power(engine, state, mask)
        elif phase == Phase.TRIGGER_CRIT:
            act = self._choose_trigger_crit(engine, state, mask)
        elif phase == Phase.SKILL_PROMPT:
            act = self._choose_skill_prompt(engine, state, mask)
        elif phase == Phase.SKILL_TARGET_OWN:
            act = self._choose_target_own(engine, state, mask)
        elif phase == Phase.SKILL_TARGET_OPP:
            act = self._choose_target_opp(engine, state, mask)
        elif phase == Phase.SKILL_REVIVE:
            act = self._choose_revive(engine, state, mask)
        else:
            act = int(legal[0])

        return act if mask[act] else int(legal[0])

    # -------------------------------------------------------------------------
    # CARD KEEP/DISCARD VALUE HEURISTIC
    # -------------------------------------------------------------------------

    def _discard_priority(self, engine: VanguardEngine, state: GameState, pid: int, card_id: int) -> float:
        """Higher score = MORE eager to discard this card."""
        p = state.players[pid]
        c = engine.card(card_id)
        vg = engine.card(p.circles[CIRCLE_VC].card_id)

        # Impauldio Ride Phase discard superstars: Croodelio (top-7 G3 search + 10k drop guard) & Brec Zaalt (mill+draw+SC1 + CB-1)!
        if state.phase == Phase.RIDE:
            if "croodelio" in c.skills and p.deck_name == "impauldio":
                return 110.0
            if "brec_zaalt" in c.skills and p.xceed_order_active and len(p.deck) >= 8:
                return 105.0
            if "energy_cycler_draw" in c.skills and p.energy >= 3:
                return 100.0
        # Outside Ride Phase (e.g. Impauldio Divine Skill discard): Brec Zaalt triggers on ANY discard during your turn!
        if state.turn_player == pid and "brec_zaalt" in c.skills and p.xceed_order_active and len(p.deck) >= 8:
            return 95.0
        # Never discard OverTrigger or Sentinels unless forced
        if c.trigger == TriggerType.OVER:
            return -90.0
        if c.is_sentinel:
            return -80.0
        # Keep Persona Ride copy!
        if c.has_persona_ride and c.grade == 3 and (p.deck_name != "impauldio" or "Impauldio" in c.name):
            # Keep at least 1 copy for Persona Ride; extra copies can be discarded if needed
            copies = sum(1 for cid in p.hand if cid == card_id)
            return -65.0 if copies <= 1 else -10.0
        # In Impauldio, stocking Ad Vorefront (for ACT +5k) / Croodelio (+10k guard) / Nebula (Barrage 20k) in Drop is great!
        if p.deck_name == "impauldio":
            if "ad_vorefront" in c.skills and not any("ad_vorefront" in engine.card(d).skills for d in p.drop):
                return 55.0
            if "croodelio" in c.skills and not any("croodelio" in engine.card(d).skills for d in p.drop):
                return 52.0
            if "fluctuate_barrage" in c.skills:
                return -25.0
        # In Rezael, discarding Cadwalla/Nobia into Drop stocks the revive toolbox!
        if p.deck_name == "rezael" and ("cadwalla_drop_10k" in c.skills or "nobia_drop_cc" in c.skills):
            return 55.0
        # In Lianorn, discarding a G1 booster for ACT revive or Diantha is solid
        if p.deck_name == "lianorn" and c.kind == CardKind.NORMAL_UNIT and c.grade == 1:
            return 35.0
        # Grade 3 non-persona units have 0 shield -> good discard fodder
        if c.grade >= 3 and c.shield == 0:
            return 45.0
        # Normal Orders when already played or low value
        if c.kind == CardKind.NORMAL_ORDER:
            return 25.0
        # Normal units with 5k shield
        if c.trigger == TriggerType.NONE:
            return 20.0 + (5.0 if c.grade == 2 else 0.0)
        # Triggers: prefer keeping high shields (Heal/Front/Crit), discard Draw first
        if c.trigger == TriggerType.DRAW:
            return -15.0
        if c.trigger == TriggerType.CRITICAL:
            return -35.0
        if c.trigger == TriggerType.FRONT:
            return -40.0
        if c.trigger == TriggerType.HEAL:
            return -45.0
        return 0.0

    # -------------------------------------------------------------------------
    # MULLIGAN
    # -------------------------------------------------------------------------

    def _choose_mulligan(self, engine: VanguardEngine, state: GameState, mask: np.ndarray) -> int:
        p = state.players[state.decision_player]
        kept_pr = False
        kept_pg = False
        kept_barrage = False
        for i in range(min(5, len(p.hand))):
            if p.mulligan_flags[i]:
                continue
            cid = p.hand[i]
            c = engine.card(cid)
            keep = False
            if c.has_persona_ride and (p.deck_name != "impauldio" or "Impauldio" in c.name) and not kept_pr:
                keep = True
                kept_pr = True
            elif c.is_sentinel and not kept_pg:
                keep = True
                kept_pg = True
            elif "croodelio" in c.skills or "brec_zaalt" in c.skills or "energy_cycler_draw" in c.skills:
                keep = True
            elif "fluctuate_barrage" in c.skills and not kept_barrage:
                keep = True
                kept_barrage = True
            elif c.trigger == TriggerType.NONE and c.kind == CardKind.NORMAL_UNIT and c.grade in (1, 2):
                keep = True
            elif c.kind == CardKind.NORMAL_ORDER and c.grade <= 2:
                keep = True
            if not keep and mask[ACT_MULLIGAN_BASE + i]:
                return ACT_MULLIGAN_BASE + i
        return ACT_PASS

    # -------------------------------------------------------------------------
    # RIDE PHASE
    # -------------------------------------------------------------------------

    def _choose_ride(self, engine: VanguardEngine, state: GameState, mask: np.ndarray) -> int:
        pid = state.decision_player
        p = state.players[pid]
        vg = engine.card(p.circles[CIRCLE_VC].card_id)

        # 1. Always Persona Ride if available!
        for h in range(min(len(p.hand), MAX_HAND_SLOTS)):
            if mask[ACT_RIDE_HAND_BASE + h]:
                c = engine.card(p.hand[h])
                if c.has_persona_ride and c.name == vg.name:
                    return ACT_RIDE_HAND_BASE + h

        # 2. Ride up from Ride Deck (G0->G1->G2->G3) discarding best fodder
        best_rd_act = -1
        best_rd_score = -1e9
        for h in range(min(len(p.hand), MAX_HAND_SLOTS)):
            act = ACT_RIDE_DECK_BASE + h
            if mask[act]:
                sc = self._discard_priority(engine, state, pid, p.hand[h])
                if sc > best_rd_score:
                    best_rd_score = sc
                    best_rd_act = act
        if best_rd_act >= 0:
            return best_rd_act

        # 3. Otherwise skip (don't ride random non-persona cards over G3 boss!)
        return ACT_PASS

    # -------------------------------------------------------------------------
    # MAIN PHASE
    # -------------------------------------------------------------------------

    def _choose_main(self, engine: VanguardEngine, state: GameState, mask: np.ndarray) -> int:
        pid = state.decision_player
        p = state.players[pid]
        opp = state.players[1 - pid]
        vg = engine.card(p.circles[CIRCLE_VC].card_id)

        # 1. Use Energy Generator EB7 Draw whenever available (if safe from deck-out; Impauldio saves EB3 for Headway if needed)
        if mask[ACT_ENERGY_DRAW] and len(p.deck) > 10:
            if p.energy >= 9 or (p.deck_name != "blangdmire" and p.deck_name != "impauldio"):
                return ACT_ENERGY_DRAW

        # 2. Use beneficial Unit [ACT] abilities (Impauldio ACT/Divine, Rezael Divine, Lianorn, Zamuug, Teithfallt, Midhat)
        for circ in range(NUM_CIRCLES):
            act = ACT_UNIT_ACT_BASE + circ
            if not mask[act]:
                continue
            c = engine.card(p.circles[circ].card_id)
            if circ == CIRCLE_VC and "impauldio_vc" in c.skills:
                if not p.impauldio_act_used and len(p.drop) >= 1:
                    return act  # Always use Impauldio normal ACT (gauge + top-5 call + front row buff!)
                # Otherwise Divine Skill (+1 Crit / +2 Drive = Quadruple Drive!)
                if len(p.hand) >= 2 and len(p.deck) >= 8:
                    if opp.damage_count >= 2 or p.persona_ride_active or len(p.automod_gauge) >= 6:
                        return act
            elif circ == CIRCLE_VC and "rezael_vc" in c.skills:
                # Activate Rezael Divine Skill once G3 opp & either >=1 Crit in drop or damage >= 3
                crits_in_drop = sum(1 for d in p.drop if engine.card(d).trigger == TriggerType.CRITICAL)
                if crits_in_drop >= 1 or p.damage_count >= 3:
                    return act
            elif circ == CIRCLE_VC and "lianorn_vc" in c.skills:
                # Revive back-row booster if any back-row slot is open
                if any(p.circles[bc].card_id < 0 for bc in BACK_RG_CIRCLES):
                    return act
            elif "zamuug_ramp" in c.skills:
                if len(p.bind_face_down) < 8 and len(p.deck) > 10:
                    return act
            elif "teithfallt_filter" in c.skills:
                if len(p.hand) >= 3 and len(p.deck) > 10:
                    return act
            elif "midhat_cc" in c.skills:
                if len(p.soul) >= 2 and circ in FRONT_RG_CIRCLES:
                    return act

        # 3. Play Normal Orders when high value (avoid self-deck-out on SC/draw orders)
        for h in range(min(len(p.hand), MAX_HAND_SLOTS)):
            act = ACT_ORDER_BASE + h
            if mask[act]:
                oc = engine.card(p.hand[h])
                if ("abyssal_order" in oc.skills or "miracle_order" in oc.skills) and len(p.deck) <= 10:
                    continue
                if "shroud_darkness" in oc.skills:
                    # Play Shroud in Darkness when free (Persona/non-ride-deck turn) or when open front/back slots need units
                    open_slots = sum(1 for rc in RG_CIRCLES if p.circles[rc].card_id < 0)
                    if open_slots == 0 and p.rode_from_ride_deck_this_turn:
                        continue
                return act

        # 4. Fix misaligned columns (e.g., booster in front row, attacker in back row)
        if mask[ACT_SWAP_LEFT]:
            fl_id = p.circles[CIRCLE_FL].card_id
            bl_id = p.circles[CIRCLE_BL].card_id
            fl_g = engine.card(fl_id).grade if fl_id >= 0 else -1
            bl_g = engine.card(bl_id).grade if bl_id >= 0 else -1
            if bl_g > fl_g and bl_g >= 2:
                return ACT_SWAP_LEFT
        if mask[ACT_SWAP_RIGHT]:
            fr_id = p.circles[CIRCLE_FR].card_id
            br_id = p.circles[CIRCLE_BR].card_id
            fr_g = engine.card(fr_id).grade if fr_id >= 0 else -1
            br_g = engine.card(br_id).grade if br_id >= 0 else -1
            if br_g > fr_g and br_g >= 2:
                return ACT_SWAP_RIGHT

        # 5. Call units from hand to open circles (smartly conserving hand/PGs/triggers/Persona Ride!)
        # Don't overcommit on Turn 1 going first (can't attack!)
        if state.turn_number == 1 and pid == state.first_player:
            return ACT_PASS

        open_front = [c for c in FRONT_RG_CIRCLES if p.circles[c].card_id < 0]
        open_back = [c for c in (CIRCLE_BC, CIRCLE_BL, CIRCLE_BR) if p.circles[c].card_id < 0]

        # Reserve hand shield/defense if at high damage or very small hand
        min_keep_hand = 2 if p.damage_count >= 4 else 1
        if len(p.hand) <= min_keep_hand:
            return ACT_PASS

        # Find best attacker to call to open Front Row
        if open_front:
            best_h = -1
            best_val = -1e9
            for h in range(min(len(p.hand), MAX_HAND_SLOTS)):
                cid = p.hand[h]
                c = engine.card(cid)
                if c.kind != CardKind.NORMAL_UNIT or c.is_sentinel:
                    continue
                if c.has_persona_ride and c.grade == 3 and vg.grade >= 2 and (p.deck_name != "impauldio" or "Impauldio" in c.name):
                    continue  # Save Persona Ride!
                if c.grade < 2 and vg.grade >= 2:
                    continue  # Prefer G2/G3 in front row
                if not mask[encode_call_action(h, open_front[0])]:
                    continue
                val = c.power / 1000.0 + (4.0 if c.grade == 2 else 2.0)
                if "boulder_axe" in c.skills or "blazembar" in c.skills or "rosarium_restand" in c.skills:
                    val += 5.0
                if "veidrock" in c.skills or "zero_shade" in c.skills:
                    val += 5.0
                if "veardol_heady" in c.skills:
                    val += 9.0
                if "nebula_invoke" in c.skills:
                    val += 6.0 if len(p.automod_gauge) >= 5 else 3.0
                if "vindschtar" in c.skills:
                    val += 8.0 if len(p.automod_gauge) >= 4 else 1.0
                if val > best_val:
                    best_val = val
                    best_h = h
            if best_h >= 0:
                return encode_call_action(best_h, open_front[0])

        # Find best Grade 1 booster to call to open Back Row
        if open_back:
            # Prioritize BC (behind VG) first, or behind occupied front row
            target_back = CIRCLE_BC if CIRCLE_BC in open_back else open_back[0]
            if CIRCLE_BL in open_back and p.circles[CIRCLE_FL].card_id >= 0 and target_back != CIRCLE_BC:
                target_back = CIRCLE_BL
            elif CIRCLE_BR in open_back and p.circles[CIRCLE_FR].card_id >= 0 and target_back != CIRCLE_BC:
                target_back = CIRCLE_BR

            best_h = -1
            best_val = -1e9
            for h in range(min(len(p.hand), MAX_HAND_SLOTS)):
                cid = p.hand[h]
                c = engine.card(cid)
                if c.kind != CardKind.NORMAL_UNIT or c.is_sentinel or not c.has_boost:
                    continue
                if not mask[encode_call_action(h, target_back)]:
                    continue
                val = c.power / 1000.0
                if "vg_booster_5k" in c.skills and target_back == CIRCLE_BC:
                    val += 8.0
                if "sucuse_boost" in c.skills and target_back == CIRCLE_BC:
                    val += 7.0
                if "sylvan_10k_boost" in c.skills or "steam_scara" in c.skills or "painkiller_angel" in c.skills:
                    val += 5.0
                if "zamuug_ramp" in c.skills:
                    val += 6.0
                if "headway_router" in c.skills:
                    val += 10.0 if (len(p.automod_gauge) >= 1 and p.energy >= 3) else 4.0
                if "ad_vorefront" in c.skills:
                    val += 7.0 if p.xceed_order_active else 3.0
                if val > best_val:
                    best_val = val
                    best_h = h
            if best_h >= 0:
                return encode_call_action(best_h, target_back)

        return ACT_PASS

    # -------------------------------------------------------------------------
    # BATTLE PHASE — ATTACK SEQUENCING
    # -------------------------------------------------------------------------

    def _choose_attack(self, engine: VanguardEngine, state: GameState, mask: np.ndarray) -> int:
        pid = state.decision_player
        p = state.players[pid]
        opp = state.players[1 - pid]
        vg = engine.card(p.circles[CIRCLE_VC].card_id)
        opp_vg = engine.card(opp.circles[CIRCLE_VC].card_id)
        opp_vg_pow = engine.get_unit_power(state, 1 - pid, CIRCLE_VC)

        # Impauldio 4-attack combo: if Veardol Heady is standing on 1st battle of turn vs G3+ VG & CB>=1,
        # attack FIRST with Veardol Heady UNBOOSTED -> CB1 Stand!
        if (
            p.xceed_order_active
            and p.battles_this_turn == 0
            and opp_vg.grade >= 3
            and p.face_up_damage >= 1
        ):
            for rc in FRONT_RG_CIRCLES:
                sl = p.circles[rc]
                if sl.card_id >= 0 and not sl.rested and "veardol_heady" in engine.card(sl.card_id).skills:
                    act = encode_attack_action(rc, CIRCLE_VC, 0)
                    if mask[act] and engine.get_unit_power(state, pid, rc) >= opp_vg_pow:
                        return act

        # Decide whether Front-Row RGs MUST attack before VG!
        # Varga wipes own front row, Rezael calls over rested front row, Lianorn restands Rosarium!
        rg_first = False
        if "varga_vc" in vg.skills and not p.circles[CIRCLE_VC].used_auto and p.face_up_damage >= 1:
            rg_first = True
        elif "rezael_vc" in vg.skills and p.face_up_damage >= 1 and p.damage_count >= 1:
            rg_first = True
        elif "lianorn_vc" in vg.skills:
            # Swing with Rosarium Fairy before Lianorn if standing
            for rc in FRONT_RG_CIRCLES:
                sl = p.circles[rc]
                if sl.card_id >= 0 and not sl.rested and "rosarium_restand" in engine.card(sl.card_id).skills:
                    rg_first = True

        # Check all available attacks and score them
        best_act = ACT_PASS
        best_score = -1e9

        for atk in FRONT_CIRCLES:
            slot = p.circles[atk]
            if slot.card_id < 0 or slot.rested:
                continue
            behind = BEHIND_CIRCLE[atk]
            b_slot = p.circles[behind]

            # Decide whether to boost (save back-row side boosters for Lianorn Triple Boost!)
            prefer_boost = True
            if (
                atk != CIRCLE_VC
                and "lianorn_vc" in vg.skills
                and not p.circles[CIRCLE_VC].rested
                and len(p.soul) >= 1
            ):
                prefer_boost = False  # Save BL/BR boosters for Lianorn Triple Boost!

            for boost in (1, 0):
                for tgt in FRONT_CIRCLES:
                    act = encode_attack_action(atk, tgt, boost)
                    if not mask[act]:
                        continue
                    atk_pow = engine.get_unit_power(state, pid, atk)
                    if boost == 1 and b_slot.card_id >= 0:
                        atk_pow += engine.get_unit_power(
                            state, pid, behind, is_boosting_vg=(atk == CIRCLE_VC), is_boosting=True
                        )
                    tgt_pow = engine.get_unit_power(state, 1 - pid, tgt)

                    # Skip hopeless RG attacks that can't even hit without triggers (unless VG with drive checks or Vindschtar!)
                    is_vind = atk != CIRCLE_VC and "vindschtar" in engine.card(slot.card_id).skills and len(p.automod_gauge) >= 4
                    if atk != CIRCLE_VC and not is_vind and atk_pow < tgt_pow:
                        continue

                    score = 0.0
                    if tgt == CIRCLE_VC:
                        score += 30.0
                    else:
                        # Attacking an opp RG is useful if we can't hit VG or want to clear key threat
                        score += 8.0 if atk_pow >= opp_vg_pow else 18.0
                        # Damage deny slightly if opp is at 4 dmg with 0 CB and we have weak RG poke
                        if opp.face_up_damage == 0 and opp.damage_count <= 2 and atk != CIRCLE_VC:
                            score += 5.0

                    # Sequencing preference
                    if atk == CIRCLE_VC:
                        score += (-15.0 if rg_first else 12.0)
                    else:
                        score += (15.0 if rg_first else 0.0)
                        # In Varga, attack with Blazembar before other RG so bounce protection triggers
                        if "blazembar" in engine.card(slot.card_id).skills:
                            score += 6.0
                        # In Impauldio, swing Vindschtar before final RG so its drive checks feed the last RG!
                        if is_vind:
                            score += 5.0

                    # Boost preference
                    if boost == 1:
                        score += 8.0 if prefer_boost else -10.0
                    else:
                        score += 0.0 if prefer_boost else 6.0

                    score += (atk_pow - tgt_pow) / 20000.0
                    if score > best_score:
                        best_score = score
                        best_act = act

        return best_act

    # -------------------------------------------------------------------------
    # GUARD STEP — EXACT SHIELD & PERFECT GUARD MATHEMATICS
    # -------------------------------------------------------------------------

    def _fluctuate_effective_shield(self, engine: VanguardEngine, state: GameState, def_pid: int) -> int:
        """Compute exact total defensive value of Fluctuate Buster Barrage (+10k + top 2 diff-name G2+ from Drop)."""
        p = state.players[def_pid]
        seen_names = set()
        sh_list: List[int] = []
        for dcid in p.drop:
            dc = engine.card(dcid)
            if dc.kind in (CardKind.NORMAL_UNIT, CardKind.TRIGGER_UNIT) and dc.grade >= 2:
                if dc.name not in seen_names:
                    sh = engine.get_card_shield(state, def_pid, dcid)
                    if sh > 0:
                        seen_names.add(dc.name)
                        sh_list.append(sh)
        sh_list.sort(reverse=True)
        return 10_000 + sum(sh_list[:2])

    def _choose_guard(self, engine: VanguardEngine, state: GameState, mask: np.ndarray) -> int:
        def_pid = state.decision_player
        atk_pid = 1 - def_pid
        p = state.players[def_pid]
        b = state.battle

        if b.perfect_guarded:
            return ACT_PASS

        atk_pow = engine.get_attack_power(state)
        def_base = engine.get_unit_power(state, def_pid, b.target_circle)
        cur_def = def_base + b.guard_shield
        atk_crit = engine.get_unit_crit(state, atk_pid, b.attacker_circle)
        atk_drive = engine.get_attack_drive(state)

        # Don't guard rear-guard targets unless cheap intercept saves a super critical unit
        if b.target_circle != CIRCLE_VC:
            return ACT_PASS

        lethal = (p.damage_count + atk_crit) >= 6

        # Target guard threshold based on drives:
        if atk_drive == 0:
            desired_def = atk_pow + 5_000
        elif atk_drive == 1:
            desired_def = atk_pow + 15_000 if lethal else atk_pow + 5_000
        elif atk_drive == 2:
            desired_def = atk_pow + 25_000 if lethal else atk_pow + 15_000
        else:
            desired_def = atk_pow + 25_000

        # Already safely guarded!
        if cur_def >= desired_def:
            return ACT_PASS

        # Early-game damage taking for CB & Impauldio AutoMOD Gauge!
        if not lethal and b.guard_shield == 0:
            if p.damage_count <= 2 and atk_crit == 1:
                if atk_pow >= def_base + 15_000 or p.face_up_damage == 0 or (
                    p.xceed_order_active and len(p.automod_gauge) < 4 and len(p.drop) >= 1
                ):
                    return ACT_PASS
            if p.damage_count == 3 and atk_crit == 1 and atk_drive == 0 and (atk_pow - def_base) >= 20_000:
                return ACT_PASS

        needed_shield = desired_def - cur_def

        # Check if we should use a Sentinel / Perfect Guard (Elementaria first vs Triple/Quad Drive!)
        pg_actions: List[Tuple[float, int]] = []
        for h in range(min(len(p.hand), MAX_HAND_SLOTS)):
            act = ACT_GUARD_HAND_BASE + h
            if mask[act]:
                c = engine.card(p.hand[h])
                if c.is_sentinel:
                    prio = 10.0 if ("elementaria_sanctitude" in c.skills and atk_drive >= 3) else 5.0
                    pg_actions.append((prio, act))

        if pg_actions and b.guard_shield == 0:
            use_pg = False
            if atk_drive >= 3:
                use_pg = True
            elif needed_shield >= 35_000:
                use_pg = True
            elif lethal and (needed_shield >= 25_000 or atk_drive >= 2):
                use_pg = True
            elif atk_crit >= 2 and (p.damage_count >= 3 or needed_shield >= 25_000):
                use_pg = True
            if use_pg:
                pg_actions.sort(reverse=True)
                return pg_actions[0][1]

        # Gather all non-sentinel shield options (Intercepts + Fluctuate Buster Barrage + Hand Shields)
        shield_opts: List[Tuple[int, float, int]] = []  # (shield_val, cost_penalty, action)
        if mask[ACT_INTERCEPT_FL]:
            sh = engine.get_card_shield(state, def_pid, p.circles[CIRCLE_FL].card_id)
            shield_opts.append((sh, 0.5, ACT_INTERCEPT_FL))
        if mask[ACT_INTERCEPT_FR]:
            sh = engine.get_card_shield(state, def_pid, p.circles[CIRCLE_FR].card_id)
            shield_opts.append((sh, 0.5, ACT_INTERCEPT_FR))

        for h in range(min(len(p.hand), MAX_HAND_SLOTS)):
            act = ACT_GUARD_HAND_BASE + h
            if not mask[act]:
                continue
            cid = p.hand[h]
            c = engine.card(cid)
            if c.is_sentinel:
                continue
            if "fluctuate_barrage" in c.skills:
                sh = self._fluctuate_effective_shield(engine, state, def_pid)
                shield_opts.append((sh, 0.65, act))
                continue
            sh = engine.get_card_shield(state, def_pid, cid)
            if sh <= 0:
                continue
            # Penalty: avoid burning OverTrigger (50k) unless huge/lethal, prefer spending 15k/20k triggers over key attackers
            pen = 1.0
            if c.trigger == TriggerType.OVER:
                pen = 5.0 if not lethal else 1.5
            elif c.trigger != TriggerType.NONE:
                pen = 0.8
            elif "nebula_invoke" in c.skills and sh >= 20_000:
                pen = 0.75  # 20k shield Nebula Invoke Dragon!
            else:
                pen = 1.2
            shield_opts.append((sh, pen, act))

        total_avail = sum(s for s, _, _ in shield_opts)
        # Can we reach at least minimum guard (atk_pow + 5000)?
        min_needed = (atk_pow + 5_000) - cur_def
        if not shield_opts or total_avail < min_needed:
            # If lethal and we still have a PG, emergency PG!
            if lethal and pg_actions and cur_def < atk_pow + 5_000:
                return pg_actions[0][1]
            # Otherwise don't throw away cards on an unguardable attack!
            return ACT_PASS
        if cur_def >= atk_pow + 5_000 and total_avail < needed_shield:
            return ACT_PASS

        # If not lethal and total needed would wipe our entire hand for 1 damage, take the hit
        if not lethal and b.guard_shield == 0 and needed_shield > 25_000 and atk_crit == 1 and len(p.hand) <= 4:
            return ACT_PASS

        # Pick the best single guard card to step toward `needed_shield`:
        # Prefer smallest card >= needed_shield (minimal overkill), else largest efficient shield!
        exact_or_above = [opt for opt in shield_opts if opt[0] >= needed_shield]
        if exact_or_above:
            # Minimize (overkill, cost_penalty)
            exact_or_above.sort(key=lambda x: (x[0] - needed_shield, x[1]))
            return exact_or_above[0][2]

        # Otherwise step down with highest shield/penalty ratio (never spend OT unless >=30k needed)
        non_ot = [opt for opt in shield_opts if opt[0] < 50_000]
        pool = non_ot if non_ot else shield_opts
        pool.sort(key=lambda x: (-x[0], x[1]))
        return pool[0][2]

    # -------------------------------------------------------------------------
    # DISCARD, TRIGGERS, SKILLS, REVIVE
    # -------------------------------------------------------------------------

    def _choose_discard(self, engine: VanguardEngine, state: GameState, mask: np.ndarray) -> int:
        pid = state.decision_player
        p = state.players[pid]
        best_act = ACT_PASS
        best_sc = -1e9
        for h in range(min(len(p.hand), MAX_HAND_SLOTS)):
            act = ACT_DISCARD_HAND_BASE + h
            if mask[act]:
                sc = self._discard_priority(engine, state, pid, p.hand[h])
                if sc > best_sc:
                    best_sc = sc
                    best_act = act
        return best_act

    def _choose_trigger_power(self, engine: VanguardEngine, state: GameState, mask: np.ndarray) -> int:
        pid = state.decision_player
        p = state.players[pid]
        b = state.battle

        # On defense (Damage Check): ALWAYS pump Vanguard so all remaining attacks are harder to hit!
        if not b.trigger_is_drive:
            if mask[ACT_TARGET_OWN_BASE + CIRCLE_VC]:
                return ACT_TARGET_OWN_BASE + CIRCLE_VC

        # On offense (Drive Check):
        standing_front = [c for c in FRONT_RG_CIRCLES if p.circles[c].card_id >= 0 and not p.circles[c].rested]
        # If VG attack is Perfect Guarded, give +10k to a standing RG!
        if b.perfect_guarded and standing_front:
            return ACT_TARGET_OWN_BASE + standing_front[0]
        # If VG is currently behind defender guard, pump VG to break through!
        atk_pow = engine.get_attack_power(state)
        def_pow = engine.get_unit_power(state, 1 - pid, b.target_circle) + b.guard_shield
        if atk_pow < def_pow and mask[ACT_TARGET_OWN_BASE + b.attacker_circle]:
            return ACT_TARGET_OWN_BASE + b.attacker_circle
        # If VG already beats guard (or Varga will restand!), pump standing RG or VG!
        if b.pending_varga_restand and mask[ACT_TARGET_OWN_BASE + CIRCLE_VC]:
            return ACT_TARGET_OWN_BASE + CIRCLE_VC
        if standing_front:
            return ACT_TARGET_OWN_BASE + standing_front[0]
        return ACT_TARGET_OWN_BASE + CIRCLE_VC

    def _choose_trigger_crit(self, engine: VanguardEngine, state: GameState, mask: np.ndarray) -> int:
        pid = state.decision_player
        p = state.players[pid]
        b = state.battle
        standing_front = [c for c in FRONT_RG_CIRCLES if p.circles[c].card_id >= 0 and not p.circles[c].rested]
        # If VG is Perfect Guarded, put Crit on a standing RG (or VG if restanding!)
        if b.perfect_guarded:
            if standing_front:
                return ACT_TARGET_OWN_BASE + standing_front[0]
            if b.pending_varga_restand and mask[ACT_TARGET_OWN_BASE + CIRCLE_VC]:
                return ACT_TARGET_OWN_BASE + CIRCLE_VC
        if mask[ACT_TARGET_OWN_BASE + b.attacker_circle]:
            return ACT_TARGET_OWN_BASE + b.attacker_circle
        return ACT_TARGET_OWN_BASE + CIRCLE_VC

    def _choose_skill_prompt(self, engine: VanguardEngine, state: GameState, mask: np.ndarray) -> int:
        ps = state.pending
        if ps is None:
            return ACT_PASS
        p = state.players[ps.player]
        k = ps.kind
        # Avoid self-deck-out on draw/SC skills when deck is very low
        if k in (
            "veidrock_place", "sucuse_boost", "energy_cycler", "painkiller",
            "brec_zaalt_discard", "veardol_place", "ad_vorefront_boost",
        ) and len(p.deck) <= 10:
            return ACT_PASS
        if k in ("brec_zaalt_act_normal", "brec_zaalt_act_divine"):
            # Use Brec Zaalt from Drop for free; only remove from AutoMOD gauge if CB is scarce or gauge is odd!
            in_drop = any("brec_zaalt" in engine.card(cid).skills for cid in p.drop)
            if in_drop or p.face_up_damage <= 1 or (len(p.automod_gauge) % 2 == 1 and len(p.automod_gauge) >= 5):
                return ACT_ACCEPT
            return ACT_PASS
        if k == "croodelio_drop_guard":
            # Bind Croodelio from Drop for free +10k VG shield against real threats (or when not taking early dmg)
            b = state.battle
            atk_pow = engine.get_attack_power(state)
            def_pow = engine.get_unit_power(state, ps.player, CIRCLE_VC)
            atk_crit = engine.get_unit_crit(state, 1 - ps.player, b.attacker_circle)
            if p.damage_count >= 3 or atk_crit >= 2 or (atk_pow - def_pow) >= 10_000:
                return ACT_ACCEPT
            return ACT_PASS
        if k == "mateyna_soul":
            return ACT_ACCEPT if (len(p.drop) >= 2 or len(p.soul) < 3) else ACT_PASS
        if k == "headway_boost":
            return ACT_ACCEPT if len(p.soul) >= 2 or state.players[1 - ps.player].damage_count >= 4 else ACT_PASS
        if k == "nebula_attack":
            return ACT_ACCEPT if (len(p.automod_gauge) >= 5 or len(p.soul) >= 2) else ACT_PASS
        if k == "veardol_place":
            return ACT_ACCEPT if len(p.soul) >= 2 else ACT_PASS
        if k in (
            "varga_attack", "varga_divine", "boulder_axe", "rezael_attack",
            "blangdmire_attack", "blangdmire_divine", "lianorn_triple_boost",
            "rosarium", "energy_cycler", "veidrock_place", "veidrock_attack",
            "zero_shade_place", "nobia_drop", "diantha_place", "sucuse_boost",
            "varga_g2_ride", "rezael_g2_ride", "lianorn_g2_ride", "blazembar",
            "brec_zaalt_discard", "headway_place", "veardol_restand",
            "vindschtar_attack", "ad_vorefront_boost", "dekarcop_soul",
        ):
            return ACT_ACCEPT
        if k == "painkiller":
            return ACT_ACCEPT if len(p.soul) >= 1 and len(p.hand) <= 7 else ACT_PASS
        if k in ("twinpulsive", "sajess_attack"):
            return ACT_ACCEPT if len(p.soul) >= 2 or state.players[1 - ps.player].damage_count >= 4 else ACT_PASS
        return ACT_ACCEPT

    def _choose_target_own(self, engine: VanguardEngine, state: GameState, mask: np.ndarray) -> int:
        pid = state.decision_player
        p = state.players[pid]
        # Prefer standing front row unit
        for c in (CIRCLE_FL, CIRCLE_FR, CIRCLE_VC, CIRCLE_BL, CIRCLE_BC, CIRCLE_BR):
            if mask[ACT_TARGET_OWN_BASE + c] and not p.circles[c].rested:
                return ACT_TARGET_OWN_BASE + c
        for c in range(NUM_CIRCLES):
            if mask[ACT_TARGET_OWN_BASE + c]:
                return ACT_TARGET_OWN_BASE + c
        return ACT_PASS

    def _choose_target_opp(self, engine: VanguardEngine, state: GameState, mask: np.ndarray) -> int:
        opp_id = 1 - state.decision_player
        # Retire highest-power opponent RG (preferring front-row attackers/intercepts!)
        best_act = ACT_PASS
        best_val = -1e9
        for c in RG_CIRCLES:
            act = ACT_TARGET_OPP_BASE + c
            if mask[act]:
                val = engine.get_unit_power(state, opp_id, c) + (5000 if c in FRONT_RG_CIRCLES else 0)
                if val > best_val:
                    best_val = val
                    best_act = act
        return best_act

    def _choose_revive(self, engine: VanguardEngine, state: GameState, mask: np.ndarray) -> int:
        ps = state.pending
        if ps is None or not ps.revive_candidates:
            return ACT_PASS
        p = state.players[ps.player]

        # Dras Evolia: take from AutoMOD gauge ONLY for high-value hand pieces (Persona Ride Impauldio, PG, Veardol)!
        if ps.kind == "dras_evolia_take":
            best_act = ACT_PASS
            best_val = 0.0
            for i, cid in enumerate(ps.revive_candidates):
                act = ACT_REVIVE_BASE + i
                if not mask[act]:
                    continue
                c = engine.card(cid)
                val = -5.0
                if c.has_persona_ride and "Impauldio" in c.name:
                    val = 25.0
                elif c.is_sentinel:
                    val = 18.0
                elif "veardol_heady" in c.skills and len(p.automod_gauge) >= 2:
                    val = 12.0
                if val > best_val:
                    best_val = val
                    best_act = act
            return best_act

        # Croodelio Top-7: always take Persona Ride Impauldio first, else Vindschtar!
        if ps.kind == "croodelio_top7":
            for i, cid in enumerate(ps.revive_candidates):
                act = ACT_REVIVE_BASE + i
                if mask[act] and "Impauldio" in engine.card(cid).name:
                    return act
            for i in range(len(ps.revive_candidates)):
                if mask[ACT_REVIVE_BASE + i]:
                    return ACT_REVIVE_BASE + i
            return ACT_PASS

        # Top-5 call (Impauldio / Headway) or Drop revive (Rezael / Lianorn / Shroud in Darkness)
        best_act = ACT_PASS
        best_val = -1e9
        for i, cid in enumerate(ps.revive_candidates):
            act = ACT_REVIVE_BASE + i
            if not mask[act]:
                continue
            c = engine.card(cid)
            # Don't call Sentinels or Triggers from Top-5 unless board is completely empty
            if ps.kind in ("impauldio_top5_call", "headway_top5_call"):
                if c.is_sentinel or c.trigger != TriggerType.NONE:
                    continue
                if c.has_persona_ride and "Impauldio" in c.name:
                    val = 5.0  # Prefer calling dedicated RGs over calling Impauldio
                else:
                    val = c.power / 1000.0 + c.grade * 3.0
            else:
                val = c.power / 1000.0 + c.grade * 3.0
            if "cadwalla_drop_10k" in c.skills:
                val += 15.0
            if "nobia_drop_cc" in c.skills:
                val += 10.0
            if "veardol_heady" in c.skills:
                val += 14.0
            if "headway_router" in c.skills:
                val += 12.0 if p.energy >= 3 else 5.0
            if "nebula_invoke" in c.skills:
                val += 11.0 if len(p.automod_gauge) >= 4 else 6.0
            if "vindschtar" in c.skills:
                val += 13.0 if len(p.automod_gauge) >= 4 else 3.0
            if "ad_vorefront" in c.skills:
                val += 8.0
            if "rosarium_restand" in c.skills or "boulder_axe" in c.skills:
                val += 8.0
            if val > best_val:
                best_val = val
                best_act = act
        return best_act
