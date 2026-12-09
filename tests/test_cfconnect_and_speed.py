"""Tests for Fast Specialist Model Preset, INT8/FP16 Export, Batched ISMCTS, and Cardfight Connect Windows Bridge."""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from vanguard_ai.agents.ismcts import BeliefISMCTSAgent
from vanguard_ai.agents.neural_agent import NeuralAgent
from vanguard_ai.cfconnect.bridge import CFCBridge, inspect_cfcr_replay, load_fast_cfc_agent
from vanguard_ai.cfconnect.controller import CFCWindowsController
from vanguard_ai.cfconnect.layout import CFCBoardLayout, WindowRect
from vanguard_ai.cfconnect.vision import CFCCardRecognizer, detect_occupied_and_rested
from vanguard_ai.engine.cards import DEFAULT_REGISTRY
from vanguard_ai.engine.constants import ACT_PASS, CIRCLE_VC, Phase
from vanguard_ai.engine.game import VanguardEngine
from vanguard_ai.models.config import ModelConfig
from vanguard_ai.models.fast_export import export_compact_fp16_checkpoint, load_fast_inference_model
from vanguard_ai.models.network import VanguardTransformerNet


def test_fast_preset_fp16_export_and_int8_loading(tmp_path: Path) -> None:
    """Verify 'fast' preset size, compact FP16 export compression, and INT8 CPU inference."""
    cfg = ModelConfig.from_preset("fast")
    model = VanguardTransformerNet(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert 350_000 <= n_params <= 950_000, f"Unexpected 'fast' param count: {n_params}"

    # Save simulated training checkpoint with dummy optimizer-like payload
    src = tmp_path / "best_model.pt"
    torch.save(
        {
            "model_config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "iteration": 120,
            "learner_elo": 1620.0,
            "best_vs_heuristic": 0.72,
            "focus_deck": "impauldio",
        },
        src,
    )
    dst = tmp_path / "best_model_fast.pt"
    info = export_compact_fp16_checkpoint(src, dst)
    assert dst.exists()
    assert info["dst_mb"] < info["src_mb"]
    assert info["compression_ratio"] >= 1.5

    opt_model, meta, _is_q = load_fast_inference_model(dst, device="cpu", quantize_cpu_int8=True)
    assert meta["focus_deck"] == "impauldio"

    eng = VanguardEngine(DEFAULT_REGISTRY)
    st = eng.new_game("impauldio", "varga_dragres", rng=random.Random(7))
    agent = NeuralAgent(opt_model, device="cpu", temperature=0.0)
    t0 = time.perf_counter()
    analysis = agent.analyze(eng, st, top_k=3)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert analysis.action in eng.legal_actions(st)
    assert 0.0 <= analysis.win_prob <= 1.0
    assert elapsed_ms < 250.0  # Sanity upper bound on CPU


def test_batched_lockstep_ismcts_with_time_budget() -> None:
    """Verify batched multi-determinization ISMCTS returns legal actions fast within time_budget_ms."""
    cfg = ModelConfig.from_preset("fast")
    model = VanguardTransformerNet(cfg)
    eng = VanguardEngine(DEFAULT_REGISTRY)
    st = eng.new_game("impauldio", "rezael", rng=random.Random(11))
    # Advance past Mulligan into Ride/Main so multiple legal actions exist
    rng = random.Random(11)
    for _ in range(12):
        if st.phase == Phase.MAIN and st.decision_player == 0:
            break
        eng.step(st, eng.legal_actions(st)[0], rng=rng)

    agent = BeliefISMCTSAgent(
        model,
        device="cpu",
        num_determinizations=4,
        sims_per_det=16,
        confident_prior_threshold=0.99,  # Force actual batched tree search
        time_budget_ms=90.0,
    )
    t0 = time.perf_counter()
    act = agent.select_action(eng, st, rng=rng)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert act in eng.legal_actions(st)
    assert dt_ms < 600.0  # Generous CI cap while verifying time_budget_ms breaks early


def test_cfc_layout_calibration_and_vision_matching(tmp_path: Path) -> None:
    """Verify 6-click calibration math, save/load, and upright/rotated 90° perceptual card matching."""
    win = WindowRect(100, 50, 1280, 720)
    layout = CFCBoardLayout.calibrate_from_6_points(
        win=win,
        vc_xy=(740, 520),
        fl_xy=(560, 520),
        hand_left_xy=(400, 720),
        hand_right_xy=(1080, 720),
        deck_xy=(1160, 440),
        gc_xy=(740, 410),
    )
    assert layout.calibrated is True
    assert layout.point("VC", win) == (740, 520)
    assert layout.point("FR", win)[0] > layout.point("VC", win)[0]

    saved = layout.save(tmp_path / "cfc_layout.json")
    loaded = CFCBoardLayout.load(saved)
    assert loaded.calibrated is True
    assert loaded.point("GC", win) == (740, 410)

    # Synthetic distinct card artwork templates for Impauldio vs Veardol Heady
    rec = CFCCardRecognizer(DEFAULT_REGISTRY)
    im1 = Image.new("RGB", (140, 200), (20, 40, 160))
    ImageDraw.Draw(im1).rectangle([25, 35, 115, 125], fill=(240, 210, 40))
    im2 = Image.new("RGB", (140, 200), (160, 30, 30))
    ImageDraw.Draw(im2).ellipse([30, 40, 110, 120], fill=(40, 230, 190))

    imp_id = DEFAULT_REGISTRY.by_code("BG_IMP_G3").card_id
    vea_id = DEFAULT_REGISTRY.by_code("BG_VEARDOL").card_id
    rec.add_template(im1, imp_id, "Impauldio")
    rec.add_template(im2, vea_id, "Veardol Heady")

    # Match upright & 90°-rotated (Rested!) crops accurately
    cid_up, _, sim_up = rec.identify(im1)
    assert cid_up == imp_id and sim_up > 0.95

    cid_rot, _, sim_rot = rec.identify(im2.rotate(90, expand=True))
    assert cid_rot == vea_id and sim_rot > 0.85

    # Empty uniform playmat circle should be detected as unoccupied
    empty_crop = Image.new("RGB", (90, 120), (82, 95, 108))
    occ_empty, _ = detect_occupied_and_rested(empty_crop)
    assert occ_empty is False


def test_cfc_bridge_and_dry_run_controller(tmp_path: Path) -> None:
    """Verify CFCBridge recommendations, Guard calculation, dry-run shortcuts, and .cfcr inspection."""
    cfg = ModelConfig.from_preset("fast")
    model = VanguardTransformerNet(cfg)
    ckpt = tmp_path / "fast.pt"
    torch.save({"model_config": cfg.to_dict(), "model_state_dict": model.state_dict()}, ckpt)

    agent, tag = load_fast_cfc_agent(str(ckpt), mcts_sims=4, mcts_dets=2, time_budget_ms=60.0)
    assert "fast" in tag
    bridge = CFCBridge(agent=agent, deck_name="impauldio")
    ctrl = CFCWindowsController(CFCBoardLayout(), WindowRect(0, 0, 1280, 720), dry_run=True)

    # Test Guard calculation emits valid CFC defense steps (G key / Blitz Order / No Guard)
    bridge.adjust_automod_gauge(4)
    bridge.setup_guard_calculation(opp_attack_power=28000, opp_attack_crit=2, target_circle=CIRCLE_VC)
    rec = bridge.recommend()
    assert rec.latency_ms < 500.0
    assert 0.0 <= rec.win_prob <= 1.0
    if rec.steps and not rec.requires_manual_confirm:
        assert ctrl.execute_steps(rec.steps) is True
        assert len(ctrl.executed_log) >= 1

    # Verify deck text & .cfcr replay inspector
    deck_txt = bridge.format_impauldio_decklist_text()
    assert "Destined One of Exceedance, Impauldio" in deck_txt
    assert "Veardol Heady" in deck_txt

    cfcr = tmp_path / "_lastReplay.cfcr"
    cfcr.write_text('{"format":"D","actions":[{"t":1,"op":"ride"}]}', encoding="utf-8")
    r_info = inspect_cfcr_replay(cfcr)
    assert r_info["exists"] is True
    assert r_info["event_count"] == 1


def test_cfc_autonomous_dedicated_pc_host() -> None:
    """Verify dedicated-PC online CFC host bot parses human chat calls and plays autonomous turns & guards."""
    from vanguard_ai.cfconnect.autonomous_host import CFCAutonomousHostBot, parse_cfc_chat_event
    from vanguard_ai.engine.constants import CIRCLE_FL

    ev1 = parse_cfc_chat_event("Player1: 38k c2")
    assert ev1.kind == "opp_attack" and ev1.power == 38000 and ev1.crit == 2 and ev1.target_circle == CIRCLE_VC

    ev2 = parse_cfc_chat_event("Player1: 23k fl")
    assert ev2.kind == "opp_attack" and ev2.power == 23000 and ev2.target_circle == CIRCLE_FL

    ev3 = parse_cfc_chat_event("Player1: 100m crit 2")
    assert ev3.kind == "opp_attack" and ev3.power == 100_000_000 and ev3.crit == 2

    assert parse_cfc_chat_event("Player1: ng").kind == "opp_no_guard"
    assert parse_cfc_chat_event("Player1: pg").kind == "opp_pg"
    assert parse_cfc_chat_event("Player1: guard 35k").shield == 35000
    assert parse_cfc_chat_event("Player1: end").kind == "opp_end_turn"
    assert parse_cfc_chat_event("[Impauldio-AI] Attack VC: 28,000").kind == "unknown"  # Ignores self!

    agent, _ = load_fast_cfc_agent(checkpoint=None)
    bridge = CFCBridge(agent=agent, deck_name="impauldio")
    host = CFCAutonomousHostBot(bridge=bridge, layout=CFCBoardLayout(), dry_run=True)

    # Human ends turn -> AI takes turn autonomously and announces in chat!
    host.handle_chat_event(parse_cfc_chat_event("Human: end"))
    assert len(host.chat_outbox) >= 1
    if host.waiting_for_opp_guard:
        host.handle_chat_event(parse_cfc_chat_event("Human: ng"))

    # Human attacks for 28k Crit 2 -> AI responds with optimal guard or No Guard + X-ceed!
    prev_msgs = len(host.chat_outbox)
    host.handle_chat_event(parse_cfc_chat_event("Human: 28k c2"))
    assert len(host.chat_outbox) > prev_msgs


def test_cfc_cloud_deck_install_hand_sync_and_room_code_ocr(tmp_path: Path) -> None:
    """Verify bundled 54-card Impauldio CFC JSON, installer, room code OCR parser, and hand sync."""
    import json
    from vanguard_ai.cfconnect.cloud_bot import (
        IMPAULDIO_CFC_DECK_PATH,
        extract_room_code_from_text,
        install_impauldio_cfc_deck,
    )

    assert IMPAULDIO_CFC_DECK_PATH.exists()
    deck = json.loads(IMPAULDIO_CFC_DECK_PATH.read_text(encoding="utf-8"))
    assert deck["regulation"] == 0
    assert deck["hasRide"] is True
    assert deck["rideCrest"] == 1
    assert len(deck["rideDeck"]) == 4
    assert len(deck["mainDeck"]) == 50

    installed = install_impauldio_cfc_deck("impauldio_test", decks_dir=tmp_path)
    assert installed.exists() and installed.name == "impauldio_test.json"

    assert extract_room_code_from_text("Game version: 1.40 Room code: 2239\nPrerelease") == "2239"
    assert extract_room_code_from_text("Game version: 1.40 Room code: B3D0\nPrerelease") == "B3D0"
    assert extract_room_code_from_text("Room code 9081") == "9081"
    assert extract_room_code_from_text("No lobby here") is None

    # Verified 1280x720 5-card hand spacing matches live Cardfight Connect v1.40!
    layout = CFCBoardLayout()
    win = WindowRect(0, 0, 1280, 720)
    xs = [layout.hand_card_point(i, 5, win)[0] for i in range(5)]
    assert xs == [602, 702, 802, 902, 1002]

    # Sync real OCR'd hand titles (including CFC's 'X-CeeDaNCe, Brec Zault' spelling!)
    agent, _ = load_fast_cfc_agent(checkpoint=None)
    bridge = CFCBridge(agent=agent, deck_name="impauldio")
    resolved = bridge.sync_hand_from_names(
        [
            "Sky-leap Conversion, Vindschtar",
            "X-CeeDaNCe, Brec Zault",
            "Disciple of Stern, Croodelio",
            "Veardol Heady",
            "Elementaria Sanctitude",
        ]
    )
    assert len(resolved) == 5
    assert len(bridge.state.players[0].hand) == 5


