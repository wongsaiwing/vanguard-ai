"""Neural policy agent wrapper with win-rate evaluation and opponent-hand belief inspection."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from vanguard_ai.engine.env import encode_observation
from vanguard_ai.engine.game import VanguardEngine
from vanguard_ai.engine.state import GameState
from vanguard_ai.models.network import VanguardTransformerNet

from .base import Agent


@dataclass
class NeuralAnalysis:
    action: int
    win_prob: float                    # Estimated win probability in [0, 1]
    value: float                       # Info-state value in [-1, 1]
    top_actions: List[Tuple[int, float, str]]  # (action_id, prob, description)
    belief_summary: Dict[str, float]   # Predicted opponent hidden hand stats


class NeuralAgent(Agent):
    """Wraps a VanguardTransformerNet for fast inference (CPU or CUDA GPU)."""

    def __init__(
        self,
        model: VanguardTransformerNet,
        device: str | torch.device = "cpu",
        temperature: float = 0.0,
        name: str = "NeuralAI",
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.temperature = temperature
        self.name = name

    @torch.inference_mode()
    def evaluate_state(
        self,
        engine: VanguardEngine,
        state: GameState,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        """Return (action_probs[234], info_value in [-1,1], belief_pred[6]) with ZERO hidden info."""
        self.model.eval()
        obs = encode_observation(engine, state, state.decision_player, include_privileged=False)
        g_dim = self.model.config.global_feat_dim
        g_vec = obs.global_feats[:g_dim] if obs.global_feats.shape[0] >= g_dim else np.pad(
            obs.global_feats, (0, g_dim - obs.global_feats.shape[0])
        )
        max_cid = self.model.config.num_cards
        e_ids = np.minimum(obs.entity_ids, max_cid)
        out = self.model(
            entity_ids=torch.from_numpy(e_ids).unsqueeze(0).to(self.device),
            entity_feats=torch.from_numpy(obs.entity_feats).unsqueeze(0).to(self.device),
            entity_mask=torch.from_numpy(obs.entity_mask).unsqueeze(0).to(self.device),
            global_feats=torch.from_numpy(g_vec).unsqueeze(0).to(self.device),
            legal_mask=torch.from_numpy(obs.legal_mask).unsqueeze(0).to(self.device),
            priv_feats=None,
        )
        logits = out.logits.squeeze(0)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        val = float(out.info_value.item())
        belief = out.belief_pred.squeeze(0).cpu().numpy()
        return probs, val, belief

    @torch.inference_mode()
    def select_action(
        self,
        engine: VanguardEngine,
        state: GameState,
        rng: Optional[random.Random] = None,
    ) -> int:
        legal = engine.legal_actions(state)
        if len(legal) == 1:
            return legal[0]

        probs, _, _ = self.evaluate_state(engine, state)
        if self.temperature <= 1e-6:
            return int(legal[int(np.argmax(probs[legal]))])

        # Temperature-scaled sampling strictly over legal actions
        p_leg = np.maximum(probs[legal], 1e-12)
        logits_leg = np.log(p_leg) / self.temperature
        logits_leg -= logits_leg.max()
        exp_p = np.exp(logits_leg)
        exp_p /= exp_p.sum()
        if rng is not None:
            r = rng.random()
            cum = 0.0
            for idx, pr in zip(legal, exp_p):
                cum += float(pr)
                if r <= cum:
                    return int(idx)
            return int(legal[-1])
        return int(np.random.choice(legal, p=exp_p))

    def analyze(self, engine: VanguardEngine, state: GameState, top_k: int = 5) -> NeuralAnalysis:
        """Full rich readout of AI's top moves, win-rate estimate, and opponent hand belief."""
        probs, val, belief = self.evaluate_state(engine, state)
        legal = engine.legal_actions(state)
        ranked = sorted(legal, key=lambda a: float(probs[a]), reverse=True)
        top_actions = [
            (a, float(probs[a]), engine.describe_action(state, a))
            for a in ranked[:top_k]
        ]
        belief_summary = {
            "opp_est_sentinels": float(np.clip(belief[0] * 4.0, 0.0, 4.0)),
            "opp_est_hand_shield": float(max(0.0, belief[1] * 60000.0)),
            "opp_est_persona_rides": float(np.clip(belief[2] * 3.0, 0.0, 3.0)),
            "opp_est_hand_triggers": float(max(0.0, belief[3] * 6.0)),
            "opp_est_attackers": float(max(0.0, belief[4] * 6.0)),
            "opp_overtrigger_live_prob": float(np.clip(belief[5], 0.0, 1.0)),
        }
        return NeuralAnalysis(
            action=ranked[0],
            win_prob=0.5 * (val + 1.0),
            value=val,
            top_actions=top_actions,
            belief_summary=belief_summary,
        )
