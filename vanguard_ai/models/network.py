"""Card-Entity Transformer + Entity-Pointer Policy + Asymmetric Oracle Critic + Belief Network."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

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
    ACTION_SPACE_SIZE,
    CIRCLE_FL,
    CIRCLE_FR,
    MAX_HAND_SLOTS,
    MAX_REVIVE_CANDIDATES,
    NUM_CIRCLES,
)
from vanguard_ai.engine.env import MAX_OPP_KNOWN_SLOTS, NUM_ENTITIES

from .config import ModelConfig


@dataclass
class NetworkOutput:
    logits: torch.Tensor                # [B, ACTION_SPACE_SIZE] (float32, masked)
    info_value: torch.Tensor            # [B] in [-1, 1] (observable-only value)
    belief_pred: torch.Tensor           # [B, BELIEF_DIM] (predicted opponent hidden state)
    oracle_value: Optional[torch.Tensor] = None  # [B] in [-1, 1] (training-only privileged critic)


class TransformerBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention block with GELU FFN."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model)
        hidden = d_model * ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class VanguardTransformerNet(nn.Module):
    """Superhuman-targeted Card-Entity Transformer for Cardfight!! Vanguard.

    Key architectural strengths:
    - Permutation-equivariant Entity-Pointer Policy Head over hand cards, board circles,
      opponent circles, attack pairs, and drop revival candidates.
    - Dual-Critic design: Info-Value Head (for inference & ISMCTS) + Asymmetric Oracle Critic
      (training-only, sees hidden opponent hand & deck triggers to slash advantage variance!).
    - Auxiliary Opponent-Hand Belief Head forcing explicit Bayesian tracking of hidden PGs,
      shields, persona rides, triggers, and OverTrigger availability.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        pad_id = config.num_cards

        # Card entity input encoder
        self.card_embed = nn.Embedding(config.num_cards + 1, config.card_embed_dim, padding_idx=pad_id)
        self.entity_proj = nn.Sequential(
            nn.Linear(config.card_embed_dim + config.entity_feat_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.slot_pos_embed = nn.Parameter(torch.randn(1, NUM_ENTITIES, d) * 0.02)

        # Global game context -> CLS token
        self.global_proj = nn.Sequential(
            nn.Linear(config.global_feat_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # Transformer Encoder stack
        self.layers = nn.ModuleList(
            [
                TransformerBlock(d, config.n_heads, config.ffn_mult, config.dropout)
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)

        # Trunk fusion: [CLS, mean-pooled active entities] -> summary vector (2*d -> d)
        self.summary_proj = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )

        # =====================================================================
        # ENTITY-POINTER + GLOBAL POLICY HEADS (exact 234 actions)
        # =====================================================================
        # Hand-slot heads (take concat[entity_h, summary] -> 2*d -> scalar(s))
        self.hand_mulligan_head = nn.Linear(2 * d, 1)
        self.hand_ride_deck_head = nn.Linear(2 * d, 1)
        self.hand_ride_hand_head = nn.Linear(2 * d, 1)
        # Pairwise Factorized Hand x RC Call Head (directly attends to open/occupied RC tokens!)
        self._call_dim = max(32, d // 2)
        self.hand_call_q = nn.Linear(2 * d, self._call_dim)
        self.rc_call_k = nn.Linear(2 * d, self._call_dim)
        self.hand_call_bias = nn.Linear(2 * d, 1)
        self.rc_call_bias = nn.Linear(2 * d, 1)
        self.hand_order_head = nn.Linear(2 * d, 1)
        self.hand_guard_head = nn.Linear(2 * d, 1)
        self.hand_discard_head = nn.Linear(2 * d, 1)

        # Board-circle heads
        self.own_unit_act_head = nn.Linear(2 * d, 1)
        self.own_target_head = nn.Linear(2 * d, 1)
        self.opp_target_head = nn.Linear(2 * d, 1)
        self.revive_head = nn.Linear(2 * d, 1)

        # Pairwise Attack Head: (own_front[a], opp_front[t], summary) -> 2 logits (no_boost, boost)
        self.attack_pair_head = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.SiLU(),
            nn.Linear(d, 2),
        )

        # Global control & intercept logits:
        # [ACT_PASS, ACT_ACCEPT, ACT_SWAP_LEFT, ACT_SWAP_RIGHT, ACT_ENERGY_DRAW, INTERCEPT_FL, INTERCEPT_FR]
        self.global_action_head = nn.Linear(d, 7)

        # =====================================================================
        # VALUE & BELIEF HEADS
        # =====================================================================
        # 1. Observable-only Info-State Value Head (used at inference & ISMCTS!)
        self.info_value_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )

        # 2. Auxiliary Opponent-Hand Belief Head (6 targets)
        self.belief_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, config.belief_dim),
        )

        # 3. Training-only Asymmetric Oracle Critic Head (sees privileged hidden info!)
        self.priv_encoder = nn.Sequential(
            nn.Linear(config.priv_feat_dim, d // 2),
            nn.LayerNorm(d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, d // 2),
            nn.SiLU(),
        )
        self.oracle_value_head = nn.Sequential(
            nn.Linear(d + d // 2, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Small initial policy/value output scale for smooth RL exploration
        for head in (
            self.hand_mulligan_head,
            self.hand_ride_deck_head,
            self.hand_ride_hand_head,
            self.hand_call_bias,
            self.rc_call_bias,
            self.hand_order_head,
            self.hand_guard_head,
            self.hand_discard_head,
            self.own_unit_act_head,
            self.own_target_head,
            self.opp_target_head,
            self.revive_head,
            self.global_action_head,
        ):
            nn.init.orthogonal_(head.weight, gain=0.05)

    def forward(
        self,
        entity_ids: torch.Tensor,
        entity_feats: torch.Tensor,
        entity_mask: torch.Tensor,
        global_feats: torch.Tensor,
        legal_mask: torch.Tensor,
        priv_feats: Optional[torch.Tensor] = None,
    ) -> NetworkOutput:
        B = entity_ids.shape[0]
        device = entity_ids.device

        # Optional card-ID dropout during training to force structured-feature generalization
        ids = entity_ids
        if self.training and self.config.card_id_dropout > 0.0:
            drop_mask = torch.rand_like(ids.float()) < self.config.card_id_dropout
            ids = torch.where(drop_mask, torch.full_like(ids, self.config.num_cards), ids)

        c_emb = self.card_embed(ids)  # [B, 46, card_embed_dim]
        ent = self.entity_proj(torch.cat([c_emb, entity_feats], dim=-1)) + self.slot_pos_embed
        cls_tok = self.global_proj(global_feats).unsqueeze(1)  # [B, 1, d]

        tokens = torch.cat([cls_tok, ent], dim=1)  # [B, 47, d]
        # key_padding_mask: True means IGNORE token! CLS (index 0) is never ignored.
        cls_pad = torch.zeros((B, 1), dtype=torch.bool, device=device)
        kpm = torch.cat([cls_pad, ~entity_mask], dim=1)

        for layer in self.layers:
            tokens = layer(tokens, key_padding_mask=kpm)
        tokens = self.final_norm(tokens)

        cls_out = tokens[:, 0, :]      # [B, d]
        ent_out = tokens[:, 1:, :]     # [B, 46, d]

        # Masked mean pooling over active entities
        m_float = entity_mask.float().unsqueeze(-1)  # [B, 46, 1]
        pooled = (ent_out * m_float).sum(dim=1) / m_float.sum(dim=1).clamp(min=1.0)
        summary = self.summary_proj(torch.cat([cls_out, pooled], dim=-1))  # [B, d]

        # Slice entity groups
        hand_out = ent_out[:, :MAX_HAND_SLOTS, :]                                   # [B, 18, d]
        own_base = MAX_HAND_SLOTS
        own_out = ent_out[:, own_base : own_base + NUM_CIRCLES, :]                  # [B, 6, d]
        opp_base = own_base + NUM_CIRCLES
        opp_out = ent_out[:, opp_base : opp_base + NUM_CIRCLES, :]                  # [B, 6, d]
        rev_base = opp_base + NUM_CIRCLES + MAX_OPP_KNOWN_SLOTS
        rev_out = ent_out[:, rev_base : rev_base + MAX_REVIVE_CANDIDATES, :]        # [B, 6, d]

        # Fuse summary with each entity group
        sum_hand = summary.unsqueeze(1).expand(-1, MAX_HAND_SLOTS, -1)
        hand_ctx = torch.cat([hand_out, sum_hand], dim=-1)  # [B, 18, 2d]

        sum_6 = summary.unsqueeze(1).expand(-1, NUM_CIRCLES, -1)
        own_ctx = torch.cat([own_out, sum_6], dim=-1)       # [B, 6, 2d]
        opp_ctx = torch.cat([opp_out, sum_6], dim=-1)       # [B, 6, 2d]
        rev_ctx = torch.cat([rev_out, sum_6], dim=-1)       # [B, 6, 2d]

        # Compute full 234 action logits in float32 for AMP numerical safety
        logits = torch.zeros((B, ACTION_SPACE_SIZE), dtype=torch.float32, device=device)

        g_acts = self.global_action_head(summary).float()  # [B, 7]
        logits[:, ACT_PASS] = g_acts[:, 0]
        logits[:, ACT_ACCEPT] = g_acts[:, 1]
        logits[:, ACT_SWAP_LEFT] = g_acts[:, 2]
        logits[:, ACT_SWAP_RIGHT] = g_acts[:, 3]
        logits[:, ACT_ENERGY_DRAW] = g_acts[:, 4]
        logits[:, ACT_INTERCEPT_FL] = g_acts[:, 5] + self.own_target_head(own_ctx[:, CIRCLE_FL, :]).squeeze(-1).float() * 0.2
        logits[:, ACT_INTERCEPT_FR] = g_acts[:, 6] + self.own_target_head(own_ctx[:, CIRCLE_FR, :]).squeeze(-1).float() * 0.2

        # Mulligan (first 5 hand slots)
        logits[:, ACT_MULLIGAN_BASE : ACT_MULLIGAN_BASE + 5] = (
            self.hand_mulligan_head(hand_ctx[:, :5, :]).squeeze(-1).float()
        )
        # Ride Deck discard & Hand Ride
        logits[:, ACT_RIDE_DECK_BASE : ACT_RIDE_DECK_BASE + MAX_HAND_SLOTS] = (
            self.hand_ride_deck_head(hand_ctx).squeeze(-1).float()
        )
        logits[:, ACT_RIDE_HAND_BASE : ACT_RIDE_HAND_BASE + MAX_HAND_SLOTS] = (
            self.hand_ride_hand_head(hand_ctx).squeeze(-1).float()
        )
        # Pairwise Call hand[h] -> RC 1..5 (directly inspecting open/occupied RC tokens!)
        rc_ctx = own_ctx[:, 1:6, :]  # [B, 5, 2d] for FL, FR, BL, BC, BR
        q_h = self.hand_call_q(hand_ctx).float()               # [B, 18, c]
        k_r = self.rc_call_k(rc_ctx).float()                   # [B, 5, c]
        b_h = self.hand_call_bias(hand_ctx).float()            # [B, 18, 1]
        b_r = self.rc_call_bias(rc_ctx).float().transpose(1, 2)  # [B, 1, 5]
        call_logits = (
            torch.bmm(q_h, k_r.transpose(1, 2)) / (self._call_dim ** 0.5) + b_h + b_r
        ).reshape(B, MAX_HAND_SLOTS * 5)
        logits[:, ACT_CALL_BASE : ACT_CALL_BASE + MAX_HAND_SLOTS * 5] = call_logits
        # Play Order, Guard, Discard
        logits[:, ACT_ORDER_BASE : ACT_ORDER_BASE + MAX_HAND_SLOTS] = (
            self.hand_order_head(hand_ctx).squeeze(-1).float()
        )
        logits[:, ACT_GUARD_HAND_BASE : ACT_GUARD_HAND_BASE + MAX_HAND_SLOTS] = (
            self.hand_guard_head(hand_ctx).squeeze(-1).float()
        )
        logits[:, ACT_DISCARD_HAND_BASE : ACT_DISCARD_HAND_BASE + MAX_HAND_SLOTS] = (
            self.hand_discard_head(hand_ctx).squeeze(-1).float()
        )

        # Unit [ACT], Target Own, Target Opp, Revive
        logits[:, ACT_UNIT_ACT_BASE : ACT_UNIT_ACT_BASE + NUM_CIRCLES] = (
            self.own_unit_act_head(own_ctx).squeeze(-1).float()
        )
        logits[:, ACT_TARGET_OWN_BASE : ACT_TARGET_OWN_BASE + NUM_CIRCLES] = (
            self.own_target_head(own_ctx).squeeze(-1).float()
        )
        logits[:, ACT_TARGET_OPP_BASE : ACT_TARGET_OPP_BASE + NUM_CIRCLES] = (
            self.opp_target_head(opp_ctx).squeeze(-1).float()
        )
        logits[:, ACT_REVIVE_BASE : ACT_REVIVE_BASE + MAX_REVIVE_CANDIDATES] = (
            self.revive_head(rev_ctx).squeeze(-1).float()
        )

        # Pairwise Attack Head (3 own front x 3 opp front x 2 boost = 18)
        own_front = own_out[:, :3, :]  # [B, 3, d]
        opp_front = opp_out[:, :3, :]  # [B, 3, d]
        a_exp = own_front.unsqueeze(2).expand(-1, 3, 3, -1)           # [B, 3, 3, d]
        t_exp = opp_front.unsqueeze(1).expand(-1, 3, 3, -1)           # [B, 3, 3, d]
        s_exp = summary.unsqueeze(1).unsqueeze(2).expand(-1, 3, 3, -1)
        atk_pair = torch.cat([a_exp, t_exp, s_exp], dim=-1)           # [B, 3, 3, 3d]
        atk_logits = self.attack_pair_head(atk_pair).float().reshape(B, 18)
        logits[:, ACT_ATTACK_BASE : ACT_ATTACK_BASE + 18] = atk_logits

        # Exact legal action masking in float32
        masked_logits = logits.masked_fill(~legal_mask, -1e9)

        # Value & Belief outputs
        info_value = torch.tanh(self.info_value_head(summary).squeeze(-1).float())
        belief_pred = self.belief_head(summary).float()

        oracle_value = None
        if priv_feats is not None:
            p_emb = self.priv_encoder(priv_feats)
            oracle_value = torch.tanh(
                self.oracle_value_head(torch.cat([summary, p_emb], dim=-1)).squeeze(-1).float()
            )

        return NetworkOutput(
            logits=masked_logits,
            info_value=info_value,
            belief_pred=belief_pred,
            oracle_value=oracle_value,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
