"""Tests for HeuristicProAgent, NeuralAgent, determinization consistency, and BeliefISMCTSAgent."""

from __future__ import annotations

import random
from collections import Counter

from vanguard_ai.agents import BeliefISMCTSAgent, HeuristicProAgent, NeuralAgent, RandomAgent, determinize_state
from vanguard_ai.engine.game import VanguardEngine
from vanguard_ai.models import ModelConfig, VanguardTransformerNet
from vanguard_ai.training.evaluator import evaluate_match


def test_heuristic_crushes_random() -> None:
    stats = evaluate_match(
        HeuristicProAgent("Pro"),
        RandomAgent("Rnd"),
        num_games=12,
        seed=77,
    )
    assert stats.winrate_a >= 0.90


def test_determinize_state_preserves_multiset_and_known_hand() -> None:
    eng = VanguardEngine()
    rng = random.Random(42)
    st = eng.new_game("varga_dragres", "rezael", rng=rng, first_player=0)
    # Mark one card in P1's hand as publicly known
    known_cid = st.players[1].hand[0]
    st.players[1].known_hand_cards.append(known_cid)

    det = determinize_state(eng, st, observer_pid=0, rng=rng)
    # Observer's own hand untouched, own deck exact same multiset
    assert det.players[0].hand == st.players[0].hand
    assert Counter(det.players[0].deck) == Counter(st.players[0].deck)
    # Opponent's known hand card is preserved, hand size & deck size preserved, combined hidden multiset preserved!
    assert known_cid in det.players[1].hand
    assert len(det.players[1].hand) == len(st.players[1].hand)
    assert len(det.players[1].deck) == len(st.players[1].deck)
    assert Counter(det.players[1].hand + det.players[1].deck) == Counter(st.players[1].hand + st.players[1].deck)


def test_neural_agent_and_ismcts_play_complete_legal_game() -> None:
    eng = VanguardEngine()
    rng = random.Random(123)
    model = VanguardTransformerNet(ModelConfig.from_preset("tiny"))
    neural = NeuralAgent(model, device="cpu", temperature=0.0, name="TinyNet")
    ismcts = BeliefISMCTSAgent(
        model,
        device="cpu",
        num_determinizations=2,
        sims_per_det=8,
        max_depth=14,
        confident_prior_threshold=1.0,
        name="TinyISMCTS",
    )

    st = eng.new_game("varga_dragres", "lianorn", rng=rng, first_player=0)
    # Run ISMCTS on 15 decisions spanning mulligan, ride, main, and battle!
    ismcts_moves = 0
    while not st.is_terminal:
        legal = eng.legal_actions(st)
        if st.decision_player == 0 and ismcts_moves < 15:
            act = ismcts.select_action(eng, st, rng=rng)
            ismcts_moves += 1
        else:
            act = neural.select_action(eng, st, rng=rng)
        assert act in legal
        eng.step(st, act, rng=rng)

    assert st.is_terminal and st.winner in (0, 1, 2)
    # Also test NeuralAgent.analyze readout on a fresh state
    st2 = eng.new_game("rezael", "blangdmire", rng=rng, first_player=0)
    analysis = neural.analyze(eng, st2, top_k=3)
    assert 0.0 <= analysis.win_prob <= 1.0
    assert len(analysis.top_actions) >= 1
    assert "opp_est_sentinels" in analysis.belief_summary
