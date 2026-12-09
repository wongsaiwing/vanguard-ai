"""Exhaustive unit tests for official Cardfight!! Vanguard Standard (DivineZ) Rules Engine."""

from __future__ import annotations

import random

from vanguard_ai.engine.cards import DEFAULT_REGISTRY
from vanguard_ai.engine.constants import (
    ACT_ACCEPT,
    ACT_DISCARD_HAND_BASE,
    ACT_ENERGY_DRAW,
    ACT_GUARD_HAND_BASE,
    ACT_INTERCEPT_FL,
    ACT_MULLIGAN_BASE,
    ACT_PASS,
    ACT_RIDE_DECK_BASE,
    ACT_RIDE_HAND_BASE,
    ACT_TARGET_OWN_BASE,
    ACT_UNIT_ACT_BASE,
    CIRCLE_BC,
    CIRCLE_BL,
    CIRCLE_BR,
    CIRCLE_FL,
    CIRCLE_FR,
    CIRCLE_VC,
    Phase,
    encode_attack_action,
)
from vanguard_ai.engine.game import VanguardEngine


def _finish_both_mulligans(eng: VanguardEngine, st, rng: random.Random) -> None:
    assert st.phase == Phase.MULLIGAN
    eng.step(st, ACT_PASS, rng)
    assert st.phase == Phase.MULLIGAN
    eng.step(st, ACT_PASS, rng)
    assert st.phase == Phase.RIDE


def test_mulligan_turn1_no_attack_energy_generator_and_going_second_bonus() -> None:
    eng = VanguardEngine()
    rng = random.Random(101)
    st = eng.new_game("varga_dragres", "rezael", rng=rng, first_player=0)

    # Opening hands = 5, decks = 45
    assert len(st.players[0].hand) == 5
    assert len(st.players[0].deck) == 45
    assert len(st.players[1].hand) == 5

    # P0 mulligans slots 0 and 2 -> must remain 5 cards, deck 45
    eng.step(st, ACT_MULLIGAN_BASE + 0, rng)
    eng.step(st, ACT_MULLIGAN_BASE + 2, rng)
    eng.step(st, ACT_PASS, rng)
    assert len(st.players[0].hand) == 5
    assert len(st.players[0].deck) == 45

    # P1 keeps all
    eng.step(st, ACT_PASS, rng)
    assert st.turn_number == 1 and st.turn_player == 0 and st.phase == Phase.RIDE
    # Draw phase drew 1 card -> P0 has 6 cards in hand
    assert len(st.players[0].hand) == 6

    # P0 rides G1 from Ride Deck discarding hand[0] -> Crest enters zone, going 1st gets 0 Energy
    eng.step(st, ACT_RIDE_DECK_BASE + 0, rng)
    assert st.players[0].crest_in_zone is True
    assert st.players[0].energy == 0
    assert eng.card(st.players[0].circles[CIRCLE_VC].card_id).grade == 1

    # Turn 1 going-first player ends Main Phase -> skips Battle Phase directly to Turn 2 (P1)!
    eng.step(st, ACT_PASS, rng)
    assert st.turn_number == 2 and st.turn_player == 1 and st.phase == Phase.RIDE

    # P1 rides G1 from Ride Deck -> goes 2nd: gets +3 Energy AND starter draw +1!
    p1_hand_before = len(st.players[1].hand)  # 6 (5 + draw phase)
    eng.step(st, ACT_RIDE_DECK_BASE + 0, rng)
    assert st.players[1].crest_in_zone is True
    assert st.players[1].energy == 3
    # Discarded 1, drew 1 from starter -> still p1_hand_before!
    assert len(st.players[1].hand) == p1_hand_before

    # P1 CAN attack on Turn 2!
    eng.step(st, ACT_PASS, rng)
    assert st.phase == Phase.BATTLE_SELECT
    mask = eng.legal_action_mask(st)
    assert mask[encode_attack_action(CIRCLE_VC, CIRCLE_VC, 0)]


def test_persona_ride_dynamic_front_row_buff_and_draw() -> None:
    eng = VanguardEngine()
    rng = random.Random(202)
    st = eng.new_game("varga_dragres", "rezael", rng=rng, first_player=0)
    _finish_both_mulligans(eng, st, rng)

    p0 = st.players[0]
    varga_id = DEFAULT_REGISTRY.by_code("DE_VARGA_G3").card_id
    boulder_id = DEFAULT_REGISTRY.by_code("DE_BOULDER").card_id
    p0.circles[CIRCLE_VC].place(varga_id)
    p0.circles[CIRCLE_FL].place(boulder_id)
    p0.hand = [varga_id]
    p0.ride_deck = []

    st.phase = Phase.RIDE
    st.turn_player = 0
    st.decision_player = 0
    hand_before = len(p0.hand)

    eng.step(st, ACT_RIDE_HAND_BASE + 0, rng)
    assert p0.persona_ride_active is True
    assert len(p0.hand) == hand_before  # -1 ridden +1 drawn
    # Front row gets +10,000 dynamically!
    assert eng.get_unit_power(st, 0, CIRCLE_VC) == 23_000
    assert eng.get_unit_power(st, 0, CIRCLE_FL) == 20_000


def test_energy_generator_charge_and_eb7_draw() -> None:
    eng = VanguardEngine()
    rng = random.Random(303)
    st = eng.new_game("varga_dragres", "rezael", rng=rng, first_player=0)
    _finish_both_mulligans(eng, st, rng)
    p0 = st.players[0]
    p0.crest_in_zone = True
    p0.energy = 8
    st.phase = Phase.MAIN
    hand_before = len(p0.hand)

    mask = eng.legal_action_mask(st)
    assert mask[ACT_ENERGY_DRAW]
    eng.step(st, ACT_ENERGY_DRAW, rng)
    assert p0.energy == 1
    assert p0.used_energy_draw is True
    assert len(p0.hand) == hand_before + 1
    assert not eng.legal_action_mask(st)[ACT_ENERGY_DRAW]


def test_perfect_guard_intercept_and_6th_damage_heal() -> None:
    eng = VanguardEngine()
    rng = random.Random(404)
    st = eng.new_game("varga_dragres", "rezael", rng=rng, first_player=0)
    _finish_both_mulligans(eng, st, rng)

    p0, p1 = st.players[0], st.players[1]
    varga_id = DEFAULT_REGISTRY.by_code("DE_VARGA_G3").card_id
    rez_id = DEFAULT_REGISTRY.by_code("KS_REZ_G3").card_id
    pg_id = DEFAULT_REGISTRY.by_code("KS_PG").card_id
    heal_id = DEFAULT_REGISTRY.by_code("KS_HEAL").card_id
    crit_id = DEFAULT_REGISTRY.by_code("DE_CRIT_1").card_id

    p0.circles[CIRCLE_VC].place(varga_id)
    p1.circles[CIRCLE_VC].place(rez_id)
    # Give P1 5 damage, P0 5 damage -> Heal on 6th damage check must save P1!
    p0.damage_cards = [crit_id] * 5
    p0.damage_face_up = [True] * 5
    p1.damage_cards = [heal_id] * 5
    p1.damage_face_up = [False, True, True, True, True]  # 1 face-down damage!
    # Stack P0 top 2 cards as non-triggers, P1 top card as Heal Trigger!
    normal_de = DEFAULT_REGISTRY.by_code("DE_BOULDER").card_id
    p0.deck.extend([normal_de, normal_de])
    p1.deck.append(heal_id)

    st.turn_number = 5
    st.turn_player = 0
    st.decision_player = 0
    st.phase = Phase.BATTLE_SELECT
    p0.circles[CIRCLE_VC].used_auto = True  # Skip Varga prompt for clean damage test

    eng.step(st, encode_attack_action(CIRCLE_VC, CIRCLE_VC, 0), rng)
    assert st.phase == Phase.GUARD and st.decision_player == 1
    # Defender takes attack (no guard) -> P0 twin drives 2 non-triggers (now KNOWN in P0 hand!), P1 hits 6th damage Heal!
    eng.step(st, ACT_PASS, rng)
    assert not st.is_terminal, "6th damage Heal Trigger must save P1 at 5 vs 5 damage!"
    assert p1.damage_count == 5
    # Verify Heal optimally healed the face-down damage first -> all 5 damage now face-up!
    assert p1.face_up_damage == 5
    # Verify Opponent Hand Tracking recorded both drive-checked cards!
    assert p0.known_hand_cards.count(normal_de) >= 2

    # Now test Perfect Guard blocking +100M OverTrigger attack!
    p1.hand = [pg_id, heal_id]
    p0.circles[CIRCLE_VC].rested = False
    p0.circles[CIRCLE_VC].turn_power = 100_000_000
    st.phase = Phase.BATTLE_SELECT
    st.decision_player = 0
    eng.step(st, encode_attack_action(CIRCLE_VC, CIRCLE_VC, 0), rng)
    assert st.phase == Phase.GUARD
    eng.step(st, ACT_GUARD_HAND_BASE + 0, rng)  # Play PG
    assert st.phase == Phase.GUARD_DISCARD
    eng.step(st, ACT_DISCARD_HAND_BASE + 0, rng)  # Discard heal_id
    assert st.battle.perfect_guarded is True
    # Only PASS is legal once PG is active
    assert eng.legal_actions(st) == [ACT_PASS]
    eng.step(st, ACT_PASS, rng)
    assert not st.is_terminal
    assert p1.damage_count == 5


def test_varga_triple_vg_attack_divine_skill_and_boulder_axe() -> None:
    eng = VanguardEngine()
    rng = random.Random(505)
    st = eng.new_game("varga_dragres", "rezael", rng=rng, first_player=0)
    _finish_both_mulligans(eng, st, rng)

    p0, p1 = st.players[0], st.players[1]
    varga_id = DEFAULT_REGISTRY.by_code("DE_VARGA_G3").card_id
    boulder_id = DEFAULT_REGISTRY.by_code("DE_BOULDER").card_id
    rez_id = DEFAULT_REGISTRY.by_code("KS_REZ_G3").card_id
    normal_de = DEFAULT_REGISTRY.by_code("DE_TWINPULSIVE").card_id

    p0.circles[CIRCLE_VC].place(varga_id)
    p0.circles[CIRCLE_FL].place(boulder_id)
    p1.circles[CIRCLE_VC].place(rez_id)
    p1.circles[CIRCLE_FL].place(DEFAULT_REGISTRY.by_code("KS_CADWALLA").card_id)
    p0.damage_cards = [normal_de] * 3
    p0.damage_face_up = [True, True, True]
    p1.damage_cards = [rez_id] * 4
    p1.damage_face_up = [True] * 4
    # Give P1 plenty of shields so P1 survives until 3rd attack, stack non-triggers
    p0.deck.extend([normal_de] * 6)
    p1.deck.extend([rez_id] * 6)
    p1.hand = [DEFAULT_REGISTRY.by_code("KS_PG").card_id] * 2 + [rez_id] * 2

    st.turn_number = 6
    st.turn_player = 0
    st.decision_player = 0
    st.phase = Phase.BATTLE_SELECT

    # 1st VG attack: accept Varga retire + restand, accept Boulder Axe revive!
    eng.step(st, encode_attack_action(CIRCLE_VC, CIRCLE_VC, 0), rng)
    assert st.phase == Phase.SKILL_PROMPT and st.pending.kind == "varga_attack"
    eng.step(st, ACT_ACCEPT, rng)
    assert p1.circles[CIRCLE_FL].card_id == -1  # Opp front RG retired!
    assert st.phase == Phase.SKILL_PROMPT and st.pending.kind == "boulder_axe"
    eng.step(st, ACT_ACCEPT, rng)
    assert p0.circles[CIRCLE_FL].card_id == boulder_id  # Revived standing +10k!
    assert eng.get_unit_power(st, 0, CIRCLE_FL) == 20_000

    # P1 PGs 1st VG swing
    assert st.phase == Phase.GUARD
    eng.step(st, ACT_GUARD_HAND_BASE + 0, rng)
    eng.step(st, ACT_DISCARD_HAND_BASE + 1, rng)
    eng.step(st, ACT_PASS, rng)

    # Varga stood at end of battle with Drive -2 (now 0 drives)!
    assert st.phase == Phase.BATTLE_SELECT
    assert not p0.circles[CIRCLE_VC].rested
    assert p0.circles[CIRCLE_VC].turn_drive_mod == -2

    # 2nd VG attack (0 drives) -> P1 PGs -> Varga Divine Skill triggers!
    eng.step(st, encode_attack_action(CIRCLE_VC, CIRCLE_VC, 0), rng)
    assert st.phase == Phase.GUARD
    eng.step(st, ACT_GUARD_HAND_BASE + 0, rng)
    eng.step(st, ACT_DISCARD_HAND_BASE + 0, rng)
    eng.step(st, ACT_PASS, rng)
    assert st.phase == Phase.SKILL_PROMPT and st.pending.kind == "varga_divine"
    eng.step(st, ACT_ACCEPT, rng)

    # Varga stood a 3rd time with Drive +2 (back to Twin Drive!!), Divine Skill marked used!
    assert st.phase == Phase.BATTLE_SELECT
    assert not p0.circles[CIRCLE_VC].rested
    assert p0.divine_skill_used is True
    assert p0.circles[CIRCLE_VC].turn_drive_mod == 0


def test_blangdmire_divine_skill_sentinel_lock_and_nullify() -> None:
    eng = VanguardEngine()
    rng = random.Random(606)
    st = eng.new_game("blangdmire", "varga_dragres", rng=rng, first_player=0)
    _finish_both_mulligans(eng, st, rng)

    p0, p1 = st.players[0], st.players[1]
    blang_id = DEFAULT_REGISTRY.by_code("DS_BLANG_G3").card_id
    varga_id = DEFAULT_REGISTRY.by_code("DE_VARGA_G3").card_id
    pg_id = DEFAULT_REGISTRY.by_code("DE_PG").card_id
    elem_id = DEFAULT_REGISTRY.by_code("GEN_ELEM").card_id
    crit_id = DEFAULT_REGISTRY.by_code("DE_CRIT_1").card_id

    p0.circles[CIRCLE_VC].place(blang_id)
    p1.circles[CIRCLE_VC].place(varga_id)
    p0.bind_face_down = [blang_id] * 8  # 8 face-down bound cards!
    p1.hand = [pg_id, elem_id, crit_id]
    p0.damage_cards = []  # Skip CB1 skill to go straight to Divine Skill

    st.turn_number = 7
    st.turn_player = 0
    st.decision_player = 0
    st.phase = Phase.BATTLE_SELECT

    eng.step(st, encode_attack_action(CIRCLE_VC, CIRCLE_VC, 0), rng)
    assert st.phase == Phase.SKILL_PROMPT and st.pending.kind == "blangdmire_divine"
    eng.step(st, ACT_ACCEPT, rng)

    assert st.phase == Phase.GUARD and st.decision_player == 1
    assert p1.sentinel_locked is True
    assert p1.vg_skills_nullified is True
    assert eng.get_unit_crit(st, 0, CIRCLE_VC) == 2

    # Verify P1 CANNOT play PG (hand[0]) or Elementaria Sanctitude (hand[1]), CAN guard with Crit (hand[2])!
    mask = eng.legal_action_mask(st)
    assert not mask[ACT_GUARD_HAND_BASE + 0]
    assert not mask[ACT_GUARD_HAND_BASE + 1]
    assert mask[ACT_GUARD_HAND_BASE + 2]


def test_lianorn_triple_boost_and_free_elementaria_sanctitude() -> None:
    eng = VanguardEngine()
    rng = random.Random(707)
    st = eng.new_game("lianorn", "varga_dragres", rng=rng, first_player=0)
    _finish_both_mulligans(eng, st, rng)

    p0, p1 = st.players[0], st.players[1]
    lia_id = DEFAULT_REGISTRY.by_code("ST_LIA_G3").card_id
    sylv_id = DEFAULT_REGISTRY.by_code("ST_SYLVAN").card_id
    varga_id = DEFAULT_REGISTRY.by_code("DE_VARGA_G3").card_id
    elem_id = DEFAULT_REGISTRY.by_code("GEN_ELEM").card_id

    p0.circles[CIRCLE_VC].place(lia_id)
    for bc in (CIRCLE_BL, CIRCLE_BC, CIRCLE_BR):
        p0.circles[bc].place(sylv_id)
    p0.soul = [sylv_id, sylv_id]
    p1.circles[CIRCLE_VC].place(varga_id)
    # Give P1 ONLY Elementaria Sanctitude in hand (0 other cards to discard -> MUST be free vs Triple Drive!)
    p1.hand = [elem_id]

    st.turn_number = 6
    st.turn_player = 0
    st.decision_player = 0
    st.phase = Phase.BATTLE_SELECT

    eng.step(st, encode_attack_action(CIRCLE_VC, CIRCLE_VC, 1), rng)
    assert st.phase == Phase.SKILL_PROMPT and st.pending.kind == "lianorn_triple_boost"
    eng.step(st, ACT_ACCEPT, rng)

    assert st.battle.triple_boosted is True
    assert eng.get_attack_drive(st) == 3
    # 13k VG + 5k TripleBoost + 3 x (8k+2k Sylvan) = 48,000 attack power!
    assert eng.get_attack_power(st) == 48_000
    assert st.phase == Phase.GUARD and st.decision_player == 1
    # Elementaria Sanctitude is legal EVEN with 0 other cards because attacker has Triple Drive!
    assert eng.legal_action_mask(st)[ACT_GUARD_HAND_BASE + 0]
    eng.step(st, ACT_GUARD_HAND_BASE + 0, rng)
    assert st.phase == Phase.GUARD  # No discard step required!
    assert st.battle.perfect_guarded is True
