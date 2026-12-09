"""Tests for zero-leakage observation encoding, privileged critic inputs, belief targets, and Transformer forward/backward."""

from __future__ import annotations

import random

import numpy as np
import torch

from vanguard_ai.engine.constants import ACTION_SPACE_SIZE
from vanguard_ai.engine.env import (
    BELIEF_DIM,
    ENTITY_FEAT_DIM,
    GLOBAL_FEAT_DIM,
    NUM_ENTITIES,
    PRIV_FEAT_DIM,
    encode_observation,
)
from vanguard_ai.engine.game import VanguardEngine
from vanguard_ai.models.config import ModelConfig
from vanguard_ai.models.network import VanguardTransformerNet


def test_strict_zero_information_leakage() -> None:
    """Actor observations MUST be 100% invariant to opponent hidden hand & deck order permutations!"""
    eng = VanguardEngine()
    rng = random.Random(1234)
    st = eng.new_game("varga_dragres", "blangdmire", rng=rng, first_player=0)

    # Advance 15 steps into mid-game
    for _ in range(15):
        if st.is_terminal:
            break
        acts = eng.legal_actions(st)
        eng.step(st, rng.choice(acts), rng)

    pid = st.decision_player
    opp_id = 1 - pid
    obs_before = encode_observation(eng, st, pid, include_privileged=True)

    # Mutate ONLY hidden information:
    # 1. Reverse/shuffle own deck order (same multiset!)
    # 2. Reverse/shuffle opp deck order
    # 3. Swap opp's unknown hand cards with cards from opp's deck (preserving hand size & known hand!)
    st2 = st.clone()
    st2.players[pid].deck.reverse()
    opp2 = st2.players[opp_id]
    opp2.deck.reverse()
    if len(opp2.hand) > len(opp2.known_hand_cards) and len(opp2.deck) >= 2:
        # Find an unknown card index in opp hand and swap with opp deck top
        known_copy = list(opp2.known_hand_cards)
        for i, cid in enumerate(opp2.hand):
            if cid in known_copy:
                known_copy.remove(cid)
            else:
                opp2.hand[i], opp2.deck[-1] = opp2.deck[-1], opp2.hand[i]
                break

    obs_after = encode_observation(eng, st2, pid, include_privileged=True)

    # ALL Actor inputs MUST be bit-for-bit identical!
    assert np.array_equal(obs_before.entity_ids, obs_after.entity_ids)
    assert np.array_equal(obs_before.entity_feats, obs_after.entity_feats)
    assert np.array_equal(obs_before.entity_mask, obs_after.entity_mask)
    assert np.array_equal(obs_before.global_feats, obs_after.global_feats)
    assert np.array_equal(obs_before.legal_mask, obs_after.legal_mask)


def test_transformer_forward_backward_and_legal_masking() -> None:
    eng = VanguardEngine()
    rng = random.Random(99)
    st = eng.new_game("rezael", "lianorn", rng=rng, first_player=0)
    obs = encode_observation(eng, st, st.decision_player, include_privileged=True)

    assert obs.entity_ids.shape == (NUM_ENTITIES,)
    assert obs.entity_feats.shape == (NUM_ENTITIES, ENTITY_FEAT_DIM)
    assert obs.entity_mask.shape == (NUM_ENTITIES,)
    assert obs.global_feats.shape == (GLOBAL_FEAT_DIM,)
    assert obs.legal_mask.shape == (ACTION_SPACE_SIZE,)
    assert obs.priv_feats.shape == (PRIV_FEAT_DIM,)
    assert obs.belief_targets.shape == (BELIEF_DIM,)

    cfg = ModelConfig.from_preset("tiny")
    net = VanguardTransformerNet(cfg)
    assert net.count_parameters() > 50_000

    # Batch size 4
    B = 4
    e_ids = torch.from_numpy(obs.entity_ids).unsqueeze(0).repeat(B, 1)
    e_feats = torch.from_numpy(obs.entity_feats).unsqueeze(0).repeat(B, 1, 1)
    e_mask = torch.from_numpy(obs.entity_mask).unsqueeze(0).repeat(B, 1)
    g_feats = torch.from_numpy(obs.global_feats).unsqueeze(0).repeat(B, 1)
    l_mask = torch.from_numpy(obs.legal_mask).unsqueeze(0).repeat(B, 1)
    p_feats = torch.from_numpy(obs.priv_feats).unsqueeze(0).repeat(B, 1)

    out = net(e_ids, e_feats, e_mask, g_feats, l_mask, priv_feats=p_feats)
    assert out.logits.shape == (B, ACTION_SPACE_SIZE)
    assert out.info_value.shape == (B,)
    assert out.oracle_value is not None and out.oracle_value.shape == (B,)
    assert out.belief_pred.shape == (B, BELIEF_DIM)

    # Illegal actions must have ~0 probability after softmax
    probs = torch.softmax(out.logits, dim=-1)
    illegal_mass = probs[~l_mask].sum().item()
    assert illegal_mass < 1e-6

    # Verify clean gradient flow to every branch
    loss = out.logits[l_mask].mean() + out.info_value.pow(2).mean() + out.oracle_value.pow(2).mean() + out.belief_pred.pow(2).mean()
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in net.parameters() if p.grad is not None]
    assert len(grad_norms) > 20
    assert all(np.isfinite(g) for g in grad_norms)
