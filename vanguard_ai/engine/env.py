"""Observation encoder, privileged oracle critic features, belief targets, and RL environment."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .cards import CARD_FEAT_DIM, CardRegistry, DEFAULT_REGISTRY
from .constants import (
    ACTION_SPACE_SIZE,
    CIRCLE_VC,
    CardKind,
    MAX_HAND_SLOTS,
    MAX_REVIVE_CANDIDATES,
    NUM_CIRCLES,
    Phase,
    TriggerType,
)
from .decks import DECK_NAMES, DEFAULT_DECKS, DeckSpec
from .game import VanguardEngine
from .state import GameState, PlayerState

# Entity layout:
# 0..17  (18): Own hand
# 18..23 (6):  Own circles (VC, FL, FR, BL, BC, BR)
# 24..29 (6):  Opp circles (VC, FL, FR, BL, BC, BR)
# 30..39 (10): Opp publicly known hand cards
# 40..45 (6):  Revive candidates (during SKILL_REVIVE)
MAX_OPP_KNOWN_SLOTS = 10
NUM_ENTITIES = MAX_HAND_SLOTS + NUM_CIRCLES + NUM_CIRCLES + MAX_OPP_KNOWN_SLOTS + MAX_REVIVE_CANDIDATES  # 46
ENTITY_EXTRA_DIM = 16
ENTITY_FEAT_DIM = CARD_FEAT_DIM + ENTITY_EXTRA_DIM  # 61

GLOBAL_FEAT_DIM = 112
PRIV_FEAT_DIM = 24
BELIEF_DIM = 6

# Deterministic mapping of skill prompt kinds to bucket index for global feature encoding
SKILL_KIND_LIST: Tuple[str, ...] = (
    "",
    "energy_cycler",
    "varga_g2_ride",
    "rezael_g2_ride",
    "lianorn_g2_ride",
    "nobia_drop",
    "twinpulsive",
    "veidrock_place",
    "zero_shade_place",
    "diantha_place",
    "varga_attack",
    "boulder_axe",
    "varga_divine",
    "blazembar",
    "blazembar_target",
    "rezael_attack",
    "rezael_revive_pick",
    "sajess_attack",
    "painkiller",
    "blangdmire_attack",
    "blangdmire_divine",
    "blangdmire_retire",
    "veidrock_attack",
    "lianorn_triple_boost",
    "sucuse_boost",
    "rosarium",
    "scorching_retire",
    "scorching_buff",
    "varga_g2_retire",
    "teithfallt_discard",
    "revive_pick",
    # Impauldio archetype prompts
    "dras_evolia_take",
    "impauldio_top5_call",
    "impauldio_divine_discard",
    "brec_zaalt_discard",
    "brec_zaalt_act_normal",
    "brec_zaalt_act_divine",
    "croodelio_top7",
    "croodelio_drop_guard",
    "headway_place",
    "headway_top5_call",
    "headway_boost",
    "veardol_place",
    "veardol_restand",
    "nebula_attack",
    "vindschtar_attack",
    "ad_vorefront_boost",
    "dekarcop_soul",
    "mateyna_soul",
    "shroud_revive_pick",
)
SKILL_KIND_TO_ID: Dict[str, int] = {k: i for i, k in enumerate(SKILL_KIND_LIST)}


@dataclass
class EncodedObs:
    entity_ids: np.ndarray     # int64[NUM_ENTITIES]
    entity_feats: np.ndarray   # float32[NUM_ENTITIES, ENTITY_FEAT_DIM]
    entity_mask: np.ndarray    # bool[NUM_ENTITIES]
    global_feats: np.ndarray   # float32[GLOBAL_FEAT_DIM]
    legal_mask: np.ndarray     # bool[ACTION_SPACE_SIZE]
    priv_feats: np.ndarray     # float32[PRIV_FEAT_DIM]
    belief_targets: np.ndarray # float32[BELIEF_DIM]


def _count_triggers_in_list(engine: VanguardEngine, card_ids: List[int]) -> Tuple[int, int, int, int, int, int]:
    """Return (crit, draw, front, heal, over, sentinel) counts in card_ids."""
    crit = drw = frt = heal = ovr = sent = 0
    cards = engine._cards
    for cid in card_ids:
        c = cards[cid]
        if c.is_sentinel:
            sent += 1
        t = c.trigger
        if t == TriggerType.CRITICAL:
            crit += 1
        elif t == TriggerType.DRAW:
            drw += 1
        elif t == TriggerType.FRONT:
            frt += 1
        elif t == TriggerType.HEAL:
            heal += 1
        elif t == TriggerType.OVER:
            ovr += 1
    return crit, drw, frt, heal, ovr, sent


def encode_observation(
    engine: VanguardEngine,
    state: GameState,
    pid: Optional[int] = None,
    include_privileged: bool = True,
) -> EncodedObs:
    """Encode exact information state for `pid` (ZERO hidden opponent/order leakage!)."""
    if pid is None:
        pid = state.decision_player
    opp_id = 1 - pid
    p = state.players[pid]
    opp = state.players[opp_id]
    reg = engine.registry
    feat_mat = reg.feature_matrix
    pad_id = len(reg)
    cards = engine._cards

    entity_ids = np.full(NUM_ENTITIES, pad_id, dtype=np.int64)
    entity_feats = np.zeros((NUM_ENTITIES, ENTITY_FEAT_DIM), dtype=np.float32)
    entity_mask = np.zeros(NUM_ENTITIES, dtype=np.bool_)

    my_vg = cards[p.circles[CIRCLE_VC].card_id]

    # Public guard-math thresholds if currently guarding (100% observable!)
    in_guard = state.phase == Phase.GUARD and state.battle.active and state.decision_player == pid
    guard_min_need = 0
    guard_2pass_need = 0
    if in_guard:
        atk_pow_g = engine.get_attack_power(state)
        cur_def_g = engine.get_unit_power(state, pid, state.battle.target_circle) + state.battle.guard_shield
        guard_min_need = max(0, atk_pow_g + 5_000 - cur_def_g)
        guard_2pass_need = max(0, atk_pow_g + 15_000 - cur_def_g)

    # 1. Own Hand (slots 0..17)
    for h in range(min(len(p.hand), MAX_HAND_SLOTS)):
        cid = p.hand[h]
        c = cards[cid]
        sh = engine.get_card_shield(state, pid, cid)
        entity_ids[h] = cid
        entity_mask[h] = True
        entity_feats[h, :CARD_FEAT_DIM] = feat_mat[cid]
        ex = entity_feats[h, CARD_FEAT_DIM:]
        ex[0] = 1.0  # zone: own_hand
        ex[5] = h / float(MAX_HAND_SLOTS)
        ex[6] = c.power / 30000.0
        ex[7] = c.critical / 3.0
        ex[8] = sh / 20000.0
        ex[11] = 1.0 if (c.has_persona_ride and c.name == my_vg.name) else 0.0
        ex[12] = 1.0 if (state.phase == Phase.MULLIGAN and h < 5 and p.mulligan_flags[h]) else 0.0
        if in_guard:
            ex[13] = 1.0 if (sh > 0 and sh >= guard_min_need) else 0.0
            ex[14] = 1.0 if (sh > 0 and sh >= guard_2pass_need) else 0.0
        ex[15] = 1.0  # occupied

    # 2. Own Circles (slots 18..23) — ALWAYS active tokens so empty RCs attend cleanly!
    base_own = MAX_HAND_SLOTS
    for circ in range(NUM_CIRCLES):
        sl = p.circles[circ]
        idx = base_own + circ
        entity_mask[idx] = True
        ex = entity_feats[idx, CARD_FEAT_DIM:]
        ex[1] = 1.0  # zone: own_board
        ex[5] = circ / 5.0
        if sl.card_id < 0:
            ex[15] = 0.0  # empty circle!
            continue
        cid = sl.card_id
        entity_ids[idx] = cid
        entity_feats[idx, :CARD_FEAT_DIM] = feat_mat[cid]
        ex[6] = min(10.0, engine.get_unit_power(state, pid, circ) / 30000.0)
        ex[7] = engine.get_unit_crit(state, pid, circ) / 3.0
        ex[8] = engine.get_card_shield(state, pid, cid) / 20000.0
        ex[9] = 1.0 if sl.rested else 0.0
        if state.battle.active and state.turn_player == pid:
            if circ == state.battle.attacker_circle or circ in state.battle.boost_circles:
                ex[10] = 1.0
        elif state.battle.active and state.turn_player != pid and circ == state.battle.target_circle:
            ex[10] = 1.0
        ex[13] = 1.0 if sl.bounce_on_retire else 0.0
        ex[14] = 1.0 if sl.called_from_drop else 0.0
        ex[15] = 1.0  # occupied

    # 3. Opponent Circles (slots 24..29) — ALWAYS active tokens!
    base_opp = base_own + NUM_CIRCLES
    for circ in range(NUM_CIRCLES):
        sl = opp.circles[circ]
        idx = base_opp + circ
        entity_mask[idx] = True
        ex = entity_feats[idx, CARD_FEAT_DIM:]
        ex[2] = 1.0  # zone: opp_board
        ex[5] = circ / 5.0
        if sl.card_id < 0:
            ex[15] = 0.0  # empty circle!
            continue
        cid = sl.card_id
        entity_ids[idx] = cid
        entity_feats[idx, :CARD_FEAT_DIM] = feat_mat[cid]
        ex[6] = min(10.0, engine.get_unit_power(state, opp_id, circ) / 30000.0)
        ex[7] = engine.get_unit_crit(state, opp_id, circ) / 3.0
        ex[8] = engine.get_card_shield(state, opp_id, cid) / 20000.0
        ex[9] = 1.0 if sl.rested else 0.0
        if state.battle.active and state.turn_player == opp_id:
            if circ == state.battle.attacker_circle or circ in state.battle.boost_circles:
                ex[10] = 1.0
        elif state.battle.active and state.turn_player == pid and circ == state.battle.target_circle:
            ex[10] = 1.0
        ex[13] = 1.0 if sl.bounce_on_retire else 0.0
        ex[14] = 1.0 if sl.called_from_drop else 0.0
        ex[15] = 1.0  # occupied

    # 4. Opponent Publicly Known Hand Cards (slots 30..39)
    base_known = base_opp + NUM_CIRCLES
    for k in range(min(len(opp.known_hand_cards), MAX_OPP_KNOWN_SLOTS)):
        cid = opp.known_hand_cards[k]
        idx = base_known + k
        entity_ids[idx] = cid
        entity_mask[idx] = True
        entity_feats[idx, :CARD_FEAT_DIM] = feat_mat[cid]
        ex = entity_feats[idx, CARD_FEAT_DIM:]
        ex[3] = 1.0  # zone: opp_known_hand
        ex[5] = k / float(MAX_OPP_KNOWN_SLOTS)
        ex[8] = engine.get_card_shield(state, opp_id, cid) / 20000.0
        ex[15] = 1.0

    # 5. Revive Candidates (slots 40..45)
    base_rev = base_known + MAX_OPP_KNOWN_SLOTS
    if state.phase == Phase.SKILL_REVIVE and state.pending is not None and state.pending.player == pid:
        for r_i, cid in enumerate(state.pending.revive_candidates[:MAX_REVIVE_CANDIDATES]):
            idx = base_rev + r_i
            entity_ids[idx] = cid
            entity_mask[idx] = True
            entity_feats[idx, :CARD_FEAT_DIM] = feat_mat[cid]
            ex = entity_feats[idx, CARD_FEAT_DIM:]
            ex[4] = 1.0  # zone: revive_candidate
            ex[5] = r_i / float(MAX_REVIVE_CANDIDATES)
            ex[6] = cards[cid].power / 30000.0
            ex[15] = 1.0

    # =========================================================================
    # GLOBAL FEATURES (96 dims — 100% legally observable!)
    # =========================================================================
    g = np.zeros(GLOBAL_FEAT_DIM, dtype=np.float32)

    # Phase one-hot (0..13)
    g[int(state.phase)] = 1.0
    g[14] = min(2.0, state.turn_number / 12.0)
    g[15] = 1.0 if state.turn_player == pid else 0.0
    g[16] = 1.0 if p.went_second else 0.0
    g[17] = 1.0 if (state.turn_number == 1 and state.turn_player == state.first_player) else 0.0

    # Own resources (18..39)
    g[18] = p.damage_count / 6.0
    g[19] = p.face_up_damage / 6.0
    g[20] = (p.damage_count - p.face_up_damage) / 6.0
    g[21] = p.energy / 10.0
    g[22] = 1.0 if p.crest_in_zone else 0.0
    g[23] = 1.0 if p.used_energy_draw else 0.0
    g[24] = min(2.0, len(p.soul) / 10.0)
    g[25] = min(2.0, len(p.drop) / 25.0)
    g[26] = min(2.0, len(p.bind_face_down) / 10.0)
    g[27] = min(2.0, len(p.hand) / 10.0)
    g[28] = len(p.deck) / 50.0
    g[29] = len(p.ride_deck) / 3.0
    g[30] = 1.0 if p.persona_ride_active else 0.0
    g[31] = 1.0 if p.order_played_this_turn else 0.0
    g[32] = 1.0 if p.divine_skill_used else 0.0
    g[33] = p.vg_attacks_this_turn / 3.0
    g[34] = p.battles_this_turn / 5.0
    g[35] = 1.0 if p.gallmageheld_active else 0.0
    g[36] = 1.0 if p.amartinoa_active else 0.0
    g[37] = 1.0 if p.miracle_heal_active else 0.0
    g[38] = 1.0 if p.vg_skills_nullified else 0.0
    g[39] = 1.0 if p.sentinel_locked else 0.0

    # Opponent observable resources (40..58)
    g[40] = opp.damage_count / 6.0
    g[41] = opp.face_up_damage / 6.0
    g[42] = (opp.damage_count - opp.face_up_damage) / 6.0
    g[43] = opp.energy / 10.0
    g[44] = min(2.0, len(opp.soul) / 10.0)
    g[45] = min(2.0, len(opp.drop) / 25.0)
    g[46] = min(2.0, len(opp.bind_face_down) / 10.0)
    g[47] = min(2.0, len(opp.hand) / 10.0)
    g[48] = len(opp.known_hand_cards) / 10.0
    g[49] = len(opp.deck) / 50.0
    g[50] = len(opp.ride_deck) / 3.0
    g[51] = 1.0 if opp.persona_ride_active else 0.0
    g[52] = 1.0 if opp.order_played_this_turn else 0.0
    g[53] = 1.0 if opp.divine_skill_used else 0.0
    g[54] = 1.0 if opp.gallmageheld_active else 0.0
    g[55] = 1.0 if opp.amartinoa_active else 0.0
    g[56] = 1.0 if opp.miracle_heal_active else 0.0
    g[57] = 1.0 if opp.vg_skills_nullified else 0.0
    g[58] = 1.0 if opp.sentinel_locked else 0.0

    # Own Exact Remaining Deck Composition (unordered counts -> 100% legal deck counting!) (59..70)
    oc, od, of, oh, oot, osent = _count_triggers_in_list(engine, p.deck)
    own_deck_n = max(1, len(p.deck))
    own_rem_trig = oc + od + of + oh + oot
    g[59] = oc / 8.0
    g[60] = od / 8.0
    g[61] = of / 8.0
    g[62] = oh / 4.0
    g[63] = float(oot)
    g[64] = own_rem_trig / 16.0
    g[65] = own_rem_trig / own_deck_n       # Exact next-card trigger probability!
    g[66] = oc / own_deck_n                 # Exact next-card crit probability!
    g[67] = oh / own_deck_n                 # Exact next-card heal probability!
    g[68] = oot / own_deck_n                # Exact next-card OT probability!
    g[69] = osent / 4.0                     # Remaining sentinels in own deck
    rem_pr = sum(1 for cid in p.deck if cards[cid].has_persona_ride and cards[cid].name == my_vg.name)
    g[70] = rem_pr / 3.0

    # Opponent Publicly Seen Trigger/Sentinel Counting (ONLY public zones!) (71..78)
    opp_public: List[int] = []
    opp_public.extend(opp.drop)
    opp_public.extend(opp.damage_cards)
    opp_public.extend(opp.removed)
    opp_public.extend(opp.automod_gauge)  # Face-up public in Order Zone!
    opp_public.extend(opp.known_hand_cards)
    for sl in opp.circles:
        if sl.card_id >= 0:
            opp_public.append(sl.card_id)
    sc, sd, sf, sh, sot, ssent = _count_triggers_in_list(engine, opp_public)
    opp_seen_trig = sc + sd + sf + sh + sot
    opp_hidden_pool = max(1, len(opp.deck) + max(0, len(opp.hand) - len(opp.known_hand_cards)))
    g[71] = sc / 8.0
    g[72] = sd / 8.0
    g[73] = sf / 8.0
    g[74] = sh / 4.0
    g[75] = float(sot)
    g[76] = opp_seen_trig / 16.0
    g[77] = max(0.0, 16.0 - opp_seen_trig) / opp_hidden_pool  # Estimated opp trigger density!
    g[78] = ssent / 4.0

    # Active Battle & Exact Guard Math (79..93)
    b = state.battle
    if b.active:
        g[79] = 1.0
        atk_pid = state.turn_player
        def_pid = 1 - atk_pid
        atk_pow = engine.get_attack_power(state)
        def_base = engine.get_unit_power(state, def_pid, b.target_circle)
        def_tot = def_base + b.guard_shield
        atk_crit = engine.get_unit_crit(state, atk_pid, b.attacker_circle)
        atk_drv = engine.get_attack_drive(state)
        g[80] = b.attacker_circle / 2.0
        g[81] = b.target_circle / 2.0
        g[82] = min(5.0, atk_pow / 50000.0)
        g[83] = min(5.0, def_base / 30000.0)
        g[84] = min(5.0, b.guard_shield / 50000.0)
        # Signed shield gaps for no-pass (0 triggers), 1-to-pass, 2-to-pass!
        g[85] = np.clip((atk_pow - def_tot + 5000) / 50000.0, -2.0, 3.0)
        g[86] = np.clip((atk_pow + 10000 - def_tot + 5000) / 50000.0, -2.0, 3.0)
        g[87] = np.clip((atk_pow + 20000 - def_tot + 5000) / 50000.0, -2.0, 3.0)
        g[88] = atk_crit / 4.0
        g[89] = atk_drv / 3.0
        g[90] = b.drives_remaining / 3.0
        g[91] = 1.0 if b.perfect_guarded else 0.0
        g[92] = 1.0 if b.triple_boosted else 0.0

    # Pending skill indicator + nation indicators (93..95)
    if state.pending is not None:
        g[93] = SKILL_KIND_TO_ID.get(state.pending.kind, 0) / float(len(SKILL_KIND_LIST))
    g[94] = p.nation / 6.0
    g[95] = opp.nation / 6.0

    # Own Total Guard Economy & Lethal Awareness (96..101 — 100% legal self-knowledge!)
    my_tot_shield = 0
    my_pg_cnt = 0
    for cid in p.hand:
        c = cards[cid]
        if c.is_sentinel:
            my_pg_cnt += 1
        elif c.grade <= my_vg.grade:
            my_tot_shield += engine.get_card_shield(state, pid, cid)
    for ic in (1, 2):  # FL, FR intercepts
        ic_id = p.circles[ic].card_id
        if ic_id >= 0 and cards[ic_id].has_intercept:
            my_tot_shield += engine.get_card_shield(state, pid, ic_id)
    g[96] = min(3.0, my_tot_shield / 60000.0)
    g[97] = my_pg_cnt / 4.0
    if b.active and state.turn_player != pid:
        atk_pow_g = engine.get_attack_power(state)
        def_tot_g = engine.get_unit_power(state, pid, b.target_circle) + b.guard_shield
        atk_crit_g = engine.get_unit_crit(state, state.turn_player, b.attacker_circle)
        min_gap = max(0, atk_pow_g + 5_000 - def_tot_g)
        pass2_gap = max(0, atk_pow_g + 15_000 - def_tot_g)
        g[98] = 1.0 if (b.target_circle == CIRCLE_VC and p.damage_count + atk_crit_g >= 6) else 0.0
        g[99] = 1.0 if my_tot_shield >= min_gap else 0.0
        g[100] = 1.0 if my_tot_shield >= pass2_gap else 0.0
        g[101] = 1.0 if def_tot_g >= atk_pow_g + 15_000 else 0.0

    # Impauldio / AutoMOD Gauge Public State (102..111 — 100% public Order/Drop zones!)
    own_g = len(p.automod_gauge)
    g[102] = 1.0 if p.xceed_order_active else 0.0
    g[103] = min(2.0, own_g / 8.0)
    g[104] = 1.0 if own_g >= 4 else 0.0
    g[105] = 1.0 if own_g >= 5 else 0.0
    g[106] = 1.0 if own_g >= 8 else 0.0
    g[107] = 1.0 if p.impauldio_front_buff_active else 0.0
    g[108] = 1.0 if engine._has_brec_zaalt_discount(p) else 0.0
    g[109] = 1.0 if (
        not p.croodelio_guard_used and any("croodelio" in cards[cid].skills for cid in p.drop)
    ) else 0.0
    g[110] = 1.0 if opp.xceed_order_active else 0.0
    g[111] = min(2.0, len(opp.automod_gauge) / 8.0)

    legal_mask = engine.legal_action_mask(state)

    # =========================================================================
    # PRIVILEGED ORACLE CRITIC FEATURES & BELIEF TARGETS (TRAINING ONLY!)
    # =========================================================================
    priv = np.zeros(PRIV_FEAT_DIM, dtype=np.float32)
    belief = np.zeros(BELIEF_DIM, dtype=np.float32)

    if include_privileged:
        oh_c, oh_d, oh_f, oh_h, oh_ot, oh_sent = _count_triggers_in_list(engine, opp.hand)
        opp_vg = cards[opp.circles[CIRCLE_VC].card_id]
        opp_hand_shield = 0
        opp_hand_pr = 0
        g_counts = [0, 0, 0, 0]
        for cid in opp.hand:
            c = cards[cid]
            opp_hand_shield += engine.get_card_shield(state, opp_id, cid)
            if c.has_persona_ride and c.name == opp_vg.name:
                opp_hand_pr += 1
            g_counts[min(3, c.grade)] += 1

        od_c, od_d, od_f, od_h, od_ot, _ = _count_triggers_in_list(engine, opp.deck)
        od_tot = od_c + od_d + od_f + od_h + od_ot

        priv[0] = oh_sent / 4.0
        priv[1] = min(3.0, opp_hand_shield / 60000.0)
        priv[2] = opp_hand_pr / 3.0
        priv[3] = g_counts[0] / 6.0
        priv[4] = g_counts[1] / 6.0
        priv[5] = g_counts[2] / 6.0
        priv[6] = g_counts[3] / 6.0
        priv[7] = oh_c / 4.0
        priv[8] = oh_d / 4.0
        priv[9] = oh_f / 4.0
        priv[10] = oh_h / 4.0
        priv[11] = float(oh_ot)
        priv[12] = od_tot / 16.0
        priv[13] = od_c / 8.0
        priv[14] = od_h / 4.0
        priv[15] = float(od_ot)

        # Top-2 of own deck & opp deck trigger indicators (variance reduction for Critic!)
        if len(p.deck) >= 1:
            t1 = cards[p.deck[-1]].trigger
            priv[16] = 1.0 if t1 != TriggerType.NONE else 0.0
            priv[17] = 1.0 if t1 == TriggerType.CRITICAL else 0.0
            priv[18] = 1.0 if t1 in (TriggerType.HEAL, TriggerType.OVER) else 0.0
        if len(p.deck) >= 2:
            t2 = cards[p.deck[-2]].trigger
            priv[19] = 1.0 if t2 != TriggerType.NONE else 0.0
            priv[20] = 1.0 if t2 == TriggerType.CRITICAL else 0.0
            priv[21] = 1.0 if t2 in (TriggerType.HEAL, TriggerType.OVER) else 0.0
        if len(opp.deck) >= 1:
            priv[22] = 1.0 if cards[opp.deck[-1]].trigger != TriggerType.NONE else 0.0
        if len(opp.deck) >= 2:
            priv[23] = 1.0 if cards[opp.deck[-2]].trigger != TriggerType.NONE else 0.0

        # Auxiliary Belief Head Targets (predicting opponent hidden state from observable info!)
        belief[0] = min(1.0, oh_sent / 4.0)
        belief[1] = min(2.0, opp_hand_shield / 60000.0)
        belief[2] = min(1.0, opp_hand_pr / 3.0)
        belief[3] = min(1.5, (oh_c + oh_d + oh_f + oh_h + oh_ot) / 6.0)
        belief[4] = min(1.5, (g_counts[2] + g_counts[3]) / 6.0)
        belief[5] = 1.0 if (od_ot + oh_ot) > 0 else 0.0

    return EncodedObs(
        entity_ids=entity_ids,
        entity_feats=entity_feats,
        entity_mask=entity_mask,
        global_feats=g,
        legal_mask=legal_mask,
        priv_feats=priv,
        belief_targets=belief,
    )


class VanguardEnv:
    """Two-player turn-based RL environment wrapper over VanguardEngine."""

    def __init__(
        self,
        deck_pool: Optional[List[str]] = None,
        registry: CardRegistry = DEFAULT_REGISTRY,
        seed: Optional[int] = None,
    ) -> None:
        self.registry = registry
        self.engine = VanguardEngine(registry)
        self.deck_pool: List[str] = list(deck_pool) if deck_pool is not None else list(DECK_NAMES)
        self.rng = random.Random(seed)
        self.state: Optional[GameState] = None

    def reset(
        self,
        deck0: Optional[DeckSpec | str] = None,
        deck1: Optional[DeckSpec | str] = None,
        first_player: Optional[int] = None,
    ) -> Tuple[GameState, EncodedObs]:
        if deck0 is None:
            deck0 = self.rng.choice(self.deck_pool)
        if deck1 is None:
            deck1 = self.rng.choice(self.deck_pool)
        self.state = self.engine.new_game(deck0, deck1, rng=self.rng, first_player=first_player)
        obs = encode_observation(self.engine, self.state, self.state.decision_player)
        return self.state, obs

    def step(self, action: int) -> Tuple[GameState, EncodedObs, bool]:
        assert self.state is not None
        self.engine.step(self.state, action, rng=self.rng)
        done = self.state.is_terminal
        obs = encode_observation(self.engine, self.state, self.state.decision_player)
        return self.state, obs, done

    def outcome_for(self, pid: int) -> float:
        assert self.state is not None and self.state.is_terminal
        if self.state.winner == pid:
            return 1.0
        if self.state.winner == 1 - pid:
            return -1.0
        return 0.0
