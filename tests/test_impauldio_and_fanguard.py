"""Comprehensive tests for Brandt Gate Impauldio (DZ-SS23) mechanics, specialist training, and FanGuard web bridge."""

from __future__ import annotations

import json
import random
import threading
import urllib.request
from pathlib import Path

from vanguard_ai.agents.heuristic_agent import HeuristicProAgent
from vanguard_ai.agents.neural_agent import NeuralAgent
from vanguard_ai.engine.cards import DEFAULT_REGISTRY
from vanguard_ai.engine.constants import (
    ACT_ACCEPT,
    ACT_GUARD_HAND_BASE,
    ACT_ORDER_BASE,
    ACT_PASS,
    ACT_REVIVE_BASE,
    ACT_RIDE_DECK_BASE,
    ACT_RIDE_HAND_BASE,
    ACT_UNIT_ACT_BASE,
    CIRCLE_FL,
    CIRCLE_VC,
    Phase,
    encode_attack_action,
    encode_call_action,
)
from vanguard_ai.engine.decks import DEFAULT_DECKS, validate_deck
from vanguard_ai.engine.env import GLOBAL_FEAT_DIM, encode_observation
from vanguard_ai.engine.game import VanguardEngine
from vanguard_ai.fanguard.card_map import (
    CIRCLE_TO_FG_SLOT,
    FG_SLOT_TO_CIRCLE,
    IMPAULDIO_FANGUARD_DECK_PATH,
    load_impauldio_fanguard_deck_json,
    resolve_fanguard_card_id,
)
from vanguard_ai.fanguard.server import create_server
from vanguard_ai.fanguard.state_bridge import FanGuardBridge, FanGuardSnapshot
from vanguard_ai.models.config import ModelConfig
from vanguard_ai.models.network import VanguardTransformerNet
from vanguard_ai.training.trainer import TrainConfig, VanguardTrainer


def test_impauldio_deck_and_fanguard_json_1to1_match() -> None:
    """Every card in decks/impauldio_fanguard.json must resolve 1-to-1 to DEFAULT_DECKS['impauldio']."""
    spec = DEFAULT_DECKS["impauldio"]
    validate_deck(spec, DEFAULT_REGISTRY)

    fg_json = load_impauldio_fanguard_deck_json()
    assert IMPAULDIO_FANGUARD_DECK_PATH.exists()
    assert fg_json["crest"] == "energy-generator"
    assert len(fg_json["ride"]) == 4
    assert len(fg_json["main"]) == 50

    fg_ride_ids = tuple(resolve_fanguard_card_id(cid) for cid in fg_json["ride"])
    assert fg_ride_ids == spec.ride_deck_ids

    fg_main_sorted = sorted(resolve_fanguard_card_id(cid) for cid in fg_json["main"])
    spec_main_sorted = sorted(spec.main_deck_ids)
    assert fg_main_sorted == spec_main_sorted

    # Verify slot mapping is an exact bijection
    assert set(FG_SLOT_TO_CIRCLE.keys()) == set(range(6))
    assert set(FG_SLOT_TO_CIRCLE.values()) == set(range(6))
    for fg_s, c in FG_SLOT_TO_CIRCLE.items():
        assert CIRCLE_TO_FG_SLOT[c] == fg_s


def test_impauldio_xceed_automod_divine_veardol_nebula_and_croodelio() -> None:
    """Test core Impauldio rules: X-ceed ride lock & damage gauge, Impauldio ACT/Divine, Veardol restand, Nebula 20k, Fluctuate Barrage, Croodelio."""
    eng = VanguardEngine(DEFAULT_REGISTRY)
    reg = DEFAULT_REGISTRY
    rng = random.Random(7)
    st = eng.new_game("impauldio", "varga_dragres", rng=rng, first_player=0)

    # Confirm mulligan for both players
    eng.step(st, ACT_PASS, rng=rng)
    eng.step(st, ACT_PASS, rng=rng)
    assert st.phase == Phase.RIDE
    p0 = st.players[0]
    p1 = st.players[1]

    # Put Croodelio & Vindschtar in hand, ride G1 Inno Progrett by discarding Croodelio!
    crood_id = reg.by_code("BG_CROODELIO").card_id
    vind_id = reg.by_code("BG_VINDSCHTAR").card_id
    imp_g3_id = reg.by_code("BG_IMP_G3").card_id
    adv_id = reg.by_code("BG_AD_VOREFRONT").card_id
    neb_id = reg.by_code("BG_NEBULA").card_id
    veard_id = reg.by_code("BG_VEARDOL").card_id
    barrage_id = reg.by_code("BG_FLUCTUATE").card_id
    brec_id = reg.by_code("BG_BREC_ZAALT").card_id

    p0.hand = [crood_id, vind_id, adv_id, veard_id, barrage_id]
    # Ensure Impauldio G3 is in top 7 of deck so Croodelio finds it!
    p0.deck.append(imp_g3_id)

    # Ride G1 Inno Progrett discarding Croodelio (hand[0])
    eng.step(st, ACT_RIDE_DECK_BASE + 0, rng=rng)
    assert p0.xceed_order_active is True
    # Croodelio Top-7 prompt should fire!
    assert st.phase == Phase.SKILL_REVIVE
    assert st.pending is not None and st.pending.kind == "croodelio_top7"
    eng.step(st, ACT_REVIVE_BASE + 0, rng=rng)  # Take Impauldio to hand!
    assert imp_g3_id in p0.hand
    assert st.phase == Phase.MAIN

    # Verify X-ceed ride lock: set VG to G2 Dras Evolia and confirm Vindschtar (G3 non-Impauldio) CANNOT be ridden from hand!
    p0.circles[CIRCLE_VC].place(reg.by_code("BG_IMP_G2").card_id)
    st.phase = Phase.RIDE
    mask_ride = eng.legal_action_mask(st)
    vind_idx = p0.hand.index(vind_id)
    assert not mask_ride[ACT_RIDE_HAND_BASE + vind_idx]
    imp_idx = p0.hand.index(imp_g3_id)
    assert mask_ride[ACT_RIDE_HAND_BASE + imp_idx]

    # Put G3 Impauldio on VC, G3 opp VG, 4 AutoMOD gauges, Ad Vorefront & Brec Zaalt in Drop, 0 face-up damage!
    p0.circles[CIRCLE_VC].place(imp_g3_id)
    p1.circles[CIRCLE_VC].place(reg.by_code("DE_VARGA_G3").card_id)
    p0.automod_gauge = [reg.by_code("BG_CRIT_CLUSTER").card_id] * 4
    p0.drop = [adv_id, brec_id, crood_id, neb_id]
    p0.damage_cards = [reg.by_code("BG_CRIT_CLUSTER").card_id]
    p0.damage_face_up = [False]  # 0 CB face-up -> Brec Zaalt discount must enable Impauldio ACT!
    st.phase = Phase.MAIN

    # Nebula Invoke Dragon must have 20,000 shield at >=4 AutoMOD gauges!
    assert eng.get_card_shield(st, 0, neb_id) == 20_000

    # Activate Impauldio normal [ACT](VC) at 0 CB using Brec Zaalt from Drop!
    mask_main = eng.legal_action_mask(st)
    assert mask_main[ACT_UNIT_ACT_BASE + CIRCLE_VC]
    eng.step(st, ACT_UNIT_ACT_BASE + CIRCLE_VC, rng=rng)
    assert p0.brec_zaalt_act_used is True
    assert p0.impauldio_act_used is True
    assert p0.impauldio_front_buff_active is True
    assert len(p0.automod_gauge) == 5  # Ad Vorefront moved from Drop -> AutoMOD gauge!
    assert adv_id in p0.automod_gauge
    # Finish top-5 call picker if triggered
    if st.phase == Phase.SKILL_REVIVE:
        eng.step(st, ACT_PASS, rng=rng)
    assert st.phase == Phase.MAIN

    # Front-row buff must add +10,000 (5 gauges // 2 * 5k) + Ad Vorefront +5,000 on VC!
    vc_pow = eng.get_unit_power(st, 0, CIRCLE_VC)
    assert vc_pow == 13_000 + 10_000 + 5_000

    # Now give 1 face-up damage and activate Impauldio Divine Skill (Quadruple Drive +1 Crit!)
    p0.damage_face_up[0] = True
    assert eng.legal_action_mask(st)[ACT_UNIT_ACT_BASE + CIRCLE_VC]
    eng.step(st, ACT_UNIT_ACT_BASE + CIRCLE_VC, rng=rng)
    assert p0.divine_skill_used is True
    assert st.phase == Phase.SKILL_DISCARD
    eng.step(st, eng.legal_actions(st)[0], rng=rng)
    assert p0.circles[CIRCLE_VC].turn_crit == 1
    assert p0.circles[CIRCLE_VC].turn_drive_mod == 2

    # Place Veardol Heady on FL and attack opp G3 VG unboosted as 1st battle -> CB1 Stand!
    p0.circles[CIRCLE_FL].place(veard_id)
    p0.damage_cards.append(reg.by_code("BG_CRIT_CLUSTER").card_id)
    p0.damage_face_up.append(True)
    st.phase = Phase.BATTLE_SELECT
    p0.battles_this_turn = 0
    eng.step(st, encode_attack_action(CIRCLE_FL, CIRCLE_VC, 0), rng=rng)
    # Defender passes guard
    while st.phase == Phase.GUARD:
        eng.step(st, ACT_PASS, rng=rng)
    # Resolve trigger choices if any
    while st.phase in (Phase.TRIGGER_POWER, Phase.TRIGGER_CRIT):
        eng.step(st, eng.legal_actions(st)[0], rng=rng)
    # Veardol Heady restand prompt fires!
    assert st.phase == Phase.SKILL_PROMPT
    assert st.pending is not None and st.pending.kind == "veardol_restand"
    eng.step(st, ACT_ACCEPT, rng=rng)
    assert p0.circles[CIRCLE_FL].rested is False  # Stood back up for 4th attack!

    # Verify Global Features include all 112 dims (AutoMOD gauge public state!)
    obs = encode_observation(eng, st, 0, include_privileged=False)
    assert obs.global_feats.shape == (GLOBAL_FEAT_DIM,)
    assert obs.global_feats[102] == 1.0  # xceed_order_active
    assert obs.global_feats[104] == 1.0  # >=4 gauges
    assert obs.global_feats[105] == 1.0  # >=5 gauges


def test_impauldio_focus_deck_specialist_training_smoke(tmp_path: Path) -> None:
    """Verify focus_deck='impauldio' runs end-to-end BC + R-NaD RL + eval cleanly."""
    cfg = TrainConfig(
        model_preset="tiny",
        focus_deck="impauldio",
        bc_games=10,
        bc_epochs=2,
        bc_batch_size=64,
        total_iterations=2,
        num_parallel_envs=4,
        episodes_per_iter=4,
        ppo_epochs=2,
        minibatch_size=64,
        snapshot_interval=2,
        eval_interval=2,
        eval_games=6,
        checkpoint_dir=str(tmp_path / "imp_smoke"),
        use_amp=False,
    )
    trainer = VanguardTrainer(cfg, device="cpu")
    history = trainer.train(resume=False, verbose=False)
    assert len(history) == 3  # BC + 2 RL iters
    assert (tmp_path / "imp_smoke" / "best_model.pt").exists()


def test_fanguard_bridge_and_local_http_server() -> None:
    """Verify FanGuardBridge decisions across key phases AND live HTTP JSON server responses."""
    model = VanguardTransformerNet(ModelConfig.from_preset("tiny"))
    agent = NeuralAgent(model, device="cpu", temperature=0.0, name="TinyImpauldio")
    bridge = FanGuardBridge(agent=agent, deck_name="impauldio")

    # 1. Sample Main Phase snapshot with Impauldio VC, 4 AutoMOD gauges, Veardol Heady in hand
    sample_main = {
        "in_game": True,
        "game_over": False,
        "my_seat": 0,
        "turn_number": 5,
        "turn_owner": 0,
        "phase_name": "main",
        "phase_steps_enabled": ["battle", "end"],
        "my_player": {
            "seat": 0,
            "circles": [
                {"fg_slot": 0, "occupied": False},
                {
                    "fg_slot": 1, "occupied": True, "fg_id": "DZ-BT04/008", "uid": "u_vg",
                    "name": "Destined One of Exceedance, Impauldio", "grade": 3, "power": 13000,
                    "crit": 1, "drive": 2, "has_ability": True,
                },
                {"fg_slot": 2, "occupied": False},
                {"fg_slot": 3, "occupied": False},
                {"fg_slot": 4, "occupied": False},
                {"fg_slot": 5, "occupied": False},
            ],
            "energy": 6,
            "crest_active": True,
            "energy_draw_ready": False,
            "damage_fg_ids": ["D-SS05/044", "D-BT03/042"],
            "damage_face_up": [True, True],
            "soul_count": 3,
            "deck_count": 30,
            "ride_deck_count": 0,
            "drop_count": 4,
            "drop_fg_ids": ["DZ-BT11/029", "DZ-SS23/016"],
            "xceed_active": True,
            "automod_gauge_count": 4,
        },
        "opp_player": {
            "seat": 1,
            "circles": [
                {"fg_slot": 1, "occupied": True, "fg_id": "UNSEEN-CARD/999", "name": "Unknown G3 Boss", "grade": 3, "power": 13000, "crit": 1, "drive": 2},
            ],
            "energy": 6,
            "crest_active": True,
            "damage_fg_ids": ["UNSEEN/1", "UNSEEN/2", "UNSEEN/3"],
            "damage_face_up": [True, True, True],
            "deck_count": 31,
            "hand_count": 6,
        },
        "hand": [
            {"index": 0, "uid": "h0", "fg_id": "DZ-BT10/007", "name": "Veardol Heady", "grade": 2},
            {"index": 1, "uid": "h1", "fg_id": "DZ-BT05/009", "name": "Headway Router Dragon", "grade": 1},
            {"index": 2, "uid": "h2", "fg_id": "D-BT06/047", "name": "Planet Wall Dragon", "grade": 1},
        ],
    }

    dec = bridge.decide(FanGuardSnapshot.from_dict(sample_main))
    assert dec.command in ("unit_act", "call", "play_order", "energy_draw", "advance_phase")
    assert 0.0 <= dec.win_prob <= 1.0
    assert "opp_est_sentinels" in dec.belief_summary

    # 2. Deck click takes immediate priority
    sample_deck_click = json.loads(json.dumps(sample_main))
    sample_deck_click["my_player"]["deck_click_needed"] = True
    dec_click = bridge.decide(FanGuardSnapshot.from_dict(sample_deck_click))
    assert dec_click.command == "click_deck"

    # 2b. Trigger candidate circle routes to trigger_assign
    sample_trig = json.loads(json.dumps(sample_main))
    sample_trig["phase_name"] = "battle"
    sample_trig["my_player"]["circles"][1]["trigger_candidate"] = True
    dec_trig = bridge.decide(FanGuardSnapshot.from_dict(sample_trig))
    assert dec_trig.command == "trigger_assign"
    assert dec_trig.params["fg_slot"] == 1

    # 2c. Glowing hand card discard cost (e.g. Elementaria Sanctitude) routes to pick_hand_effect_target
    sample_hand_cost = json.loads(json.dumps(sample_main))
    sample_hand_cost["hand"][0]["effect_target"] = True
    sample_hand_cost["hand"][1]["effect_target"] = True
    dec_hc = bridge.decide(FanGuardSnapshot.from_dict(sample_hand_cost))
    assert dec_hc.command == "pick_hand_effect_target"

    # 2d. EB7 dialog matches exact button[value='energy']
    sample_eb7 = json.loads(json.dumps(sample_main))
    sample_eb7["dialog_open"] = True
    sample_eb7["dialog_kind"] = "eb7"
    sample_eb7["dialog_title"] = "Energy Generator"
    sample_eb7["dialog_options"] = [
        {"value": "energy", "label": "Spend 7 energy · draw"},
        {"value": "cancel", "label": "Cancel"},
    ]
    dec_eb7 = bridge.decide(FanGuardSnapshot.from_dict(sample_eb7))
    assert dec_eb7.command == "dialog_click"
    assert dec_eb7.params["value"] == "energy"

    # 3. Local HTTP Server round-trip test (ephemeral port)
    server, _ = create_server(HeuristicProAgent(name="ProTest"), host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["deck"] == "impauldio"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/decide",
            data=json.dumps(sample_main).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            resp = json.loads(r.read().decode("utf-8"))
            assert resp["command"] == "unit_act"  # ProHeuristic always activates Impauldio ACT first!
            assert resp["params"]["fg_slot"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_fanguard_load_fast_checkpoint_and_batched_ismcts(tmp_path: Path) -> None:
    """Verify playwright_bot.load_agent_from_args loads fast FP16 checkpoints cleanly for instant & ISMCTS modes."""
    import torch
    from vanguard_ai.fanguard.playwright_bot import load_agent_from_args
    from vanguard_ai.models.fast_export import export_compact_fp16_checkpoint

    # 1. None fallback -> ProHeuristic
    fallback_agent = load_agent_from_args(None, mcts_sims=8, mcts_dets=4, time_budget_ms=120.0)
    assert isinstance(fallback_agent, HeuristicProAgent)

    # 2. Fast FP16 checkpoint -> instant policy & batched 120ms ISMCTS
    cfg = ModelConfig.from_preset("fast")
    model = VanguardTransformerNet(cfg)
    raw_ckpt = tmp_path / "best_model.pt"
    fast_ckpt = tmp_path / "best_model_fast.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "model_config": cfg.to_dict(), "iteration": 10, "learner_elo": 1520.0},
        raw_ckpt,
    )
    export_compact_fp16_checkpoint(raw_ckpt, fast_ckpt)

    instant_agent = load_agent_from_args(str(fast_ckpt), mcts_sims=0, mcts_dets=1, time_budget_ms=50.0, device="cpu")
    assert isinstance(instant_agent, NeuralAgent)

    ismcts_agent = load_agent_from_args(str(fast_ckpt), mcts_sims=8, mcts_dets=4, time_budget_ms=120.0, device="cpu")
    eng = VanguardEngine()
    st = eng.new_game("impauldio", "varga_dragres", rng=random.Random(7))
    act = ismcts_agent.select_action(eng, st, random.Random(7))
    assert act in eng.legal_actions(st)

