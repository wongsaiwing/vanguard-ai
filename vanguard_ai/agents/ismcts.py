"""Belief-Guided Determinized Information-Set MCTS (PIMC-PUCT) for test-time World-Champion search.

Strictly respects imperfect information:
- Never reads true opponent hidden hand or true deck order during search.
- Re-samples plausible opponent hidden hands & reshuffles both decks consistent with
  publicly visible zones and opponent's known (drive-checked/revealed) hand cards,
  weighted toward the neural network's Opponent-Hand Belief prediction!
- Aggregates PUCT root visit counts across multiple independent determinizations.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from vanguard_ai.engine.constants import TriggerType
from vanguard_ai.engine.env import encode_observation
from vanguard_ai.engine.game import VanguardEngine
from vanguard_ai.engine.state import GameState
from vanguard_ai.models.network import VanguardTransformerNet

from .base import Agent


class _MCTSNode:
    __slots__ = ("player", "prior", "visits", "value_sum", "eval_val", "children", "expanded")

    def __init__(self, player: int, prior: float = 1.0) -> None:
        self.player: int = player
        self.prior: float = prior
        self.visits: int = 0
        self.value_sum: float = 0.0
        self.eval_val: float = 0.0
        self.children: Dict[int, _MCTSNode] = {}
        self.expanded: bool = False

    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else self.eval_val


def determinize_state(
    engine: VanguardEngine,
    state: GameState,
    observer_pid: int,
    rng: random.Random,
    belief_pred: Optional[np.ndarray] = None,
    belief_candidates: int = 4,
) -> GameState:
    """Create a 100% information-consistent determinized clone for `observer_pid`.

    - Own deck order is randomly reshuffled (preserves exact known multiset, hides order).
    - Opponent's unknown hand cards + opponent's deck are pooled and re-sampled
      consistent with `opp.known_hand_cards` and optionally guided by `belief_pred`.
    """
    det = state.clone()
    own = det.players[observer_pid]
    opp = det.players[1 - observer_pid]

    # 1. Reshuffle observer's own deck (exact multiset, unknown order)
    rng.shuffle(own.deck)

    # 2. Identify opponent's exact hidden pool (unknown hand cards + opponent deck)
    known = list(opp.known_hand_cards)
    rem_hand = list(opp.hand)
    kept_known: List[int] = []
    for kcid in known:
        try:
            rem_hand.remove(kcid)
            kept_known.append(kcid)
        except ValueError:
            pass
    num_unknown_hand = len(rem_hand)
    hidden_pool = rem_hand + list(opp.deck)

    if num_unknown_hand == 0:
        opp.hand = kept_known
        opp.deck = hidden_pool
        rng.shuffle(opp.deck)
        return det

    # 3. Sample candidate hidden hand splits & pick best match to belief_pred (if provided)
    best_split: Optional[Tuple[List[int], List[int]]] = None
    best_dist = float("inf")
    n_tries = belief_candidates if belief_pred is not None else 1

    for _ in range(n_tries):
        pool_copy = hidden_pool.copy()
        rng.shuffle(pool_copy)
        unk_hand = pool_copy[:num_unknown_hand]
        new_deck = pool_copy[num_unknown_hand:]

        if belief_pred is None:
            best_split = (unk_hand, new_deck)
            break

        cand_hand = kept_known + unk_hand
        sent = 0
        shield = 0
        trigs = 0
        for cid in cand_hand:
            c = engine.card(cid)
            if c.is_sentinel:
                sent += 1
            if c.trigger != TriggerType.NONE:
                trigs += 1
            shield += c.shield
        dist = (
            abs(sent / 4.0 - float(belief_pred[0])) * 2.0
            + abs(min(2.0, shield / 60000.0) - float(belief_pred[1]))
            + abs(min(1.5, trigs / 6.0) - float(belief_pred[3]))
        )
        if dist < best_dist:
            best_dist = dist
            best_split = (unk_hand, new_deck)

    assert best_split is not None
    opp.hand = kept_known + best_split[0]
    opp.deck = best_split[1]
    return det


class BeliefISMCTSAgent(Agent):
    """Belief-Guided Determinized ISMCTS combining Neural Policy Prior, Info-Value, and Belief Sampling."""

    def __init__(
        self,
        model: VanguardTransformerNet,
        device: str | torch.device = "cpu",
        num_determinizations: int = 4,
        sims_per_det: int = 16,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.15,
        max_depth: int = 24,
        use_belief_guidance: bool = True,
        confident_prior_threshold: float = 0.94,
        name: str = "VanguardISMCTS",
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.num_determinizations = num_determinizations
        self.sims_per_det = sims_per_det
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.max_depth = max_depth
        self.use_belief_guidance = use_belief_guidance
        self.confident_prior_threshold = confident_prior_threshold
        self.name = name

    @torch.inference_mode()
    def _eval_net(
        self,
        engine: VanguardEngine,
        state: GameState,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        self.model.eval()
        obs = encode_observation(engine, state, state.decision_player, include_privileged=False)
        out = self.model(
            entity_ids=torch.from_numpy(obs.entity_ids).unsqueeze(0).to(self.device),
            entity_feats=torch.from_numpy(obs.entity_feats).unsqueeze(0).to(self.device),
            entity_mask=torch.from_numpy(obs.entity_mask).unsqueeze(0).to(self.device),
            global_feats=torch.from_numpy(obs.global_feats).unsqueeze(0).to(self.device),
            legal_mask=torch.from_numpy(obs.legal_mask).unsqueeze(0).to(self.device),
            priv_feats=None,
        )
        probs = torch.softmax(out.logits.squeeze(0), dim=-1).cpu().numpy()
        val = float(out.info_value.item())
        belief = out.belief_pred.squeeze(0).cpu().numpy()
        return probs, val, belief

    def _expand(
        self,
        engine: VanguardEngine,
        state: GameState,
        node: _MCTSNode,
    ) -> float:
        """Expand leaf node using neural policy priors and return value for `state.decision_player`."""
        probs, val, _ = self._eval_net(engine, state)
        node.eval_val = val
        legal = engine.legal_actions(state)
        p_sum = sum(float(probs[a]) for a in legal)
        inv = 1.0 / p_sum if p_sum > 1e-8 else 1.0 / max(1, len(legal))
        for a in legal:
            prior = float(probs[a]) * inv if p_sum > 1e-8 else inv
            node.children[a] = _MCTSNode(player=state.decision_player, prior=prior)
        node.expanded = True
        return val

    def _select_child(
        self, node: _MCTSNode, cur_legal: List[int]
    ) -> Tuple[int, _MCTSNode]:
        sqrt_n = math.sqrt(max(1, node.visits))
        # First Play Urgency (KataGo / LeelaZero standard): unvisited children inherit
        # parent's value minus fpu_reduction (never hardcoded 0.0!)
        fpu = node.eval_val - self.fpu_reduction
        best_a = -1
        best_child: Optional[_MCTSNode] = None
        best_ucb = -1e18
        fallback_prior = 1.0 / max(1, len(cur_legal))
        for a in cur_legal:
            ch = node.children.get(a)
            if ch is None:
                ch = _MCTSNode(player=node.player, prior=fallback_prior)
                node.children[a] = ch
            q = (ch.value_sum / ch.visits) if ch.visits > 0 else fpu
            u = q + self.c_puct * ch.prior * sqrt_n / (1.0 + ch.visits)
            if u > best_ucb:
                best_ucb = u
                best_a = a
                best_child = ch
        assert best_child is not None
        return best_a, best_child

    def select_action(
        self,
        engine: VanguardEngine,
        state: GameState,
        rng: Optional[random.Random] = None,
    ) -> int:
        legal = engine.legal_actions(state)
        if len(legal) == 1:
            return legal[0]
        if rng is None:
            rng = random.Random()

        root_pid = state.decision_player
        root_probs, root_val, root_belief = self._eval_net(engine, state)
        best_prior_a = max(legal, key=lambda a: float(root_probs[a]))
        if float(root_probs[best_prior_a]) >= self.confident_prior_threshold:
            return int(best_prior_a)
        belief_for_det = root_belief if self.use_belief_guidance else None

        # Aggregate visit counts & value sums across all determinizations
        total_visits: Dict[int, int] = {a: 0 for a in legal}
        total_values: Dict[int, float] = {a: 0.0 for a in legal}

        for _ in range(self.num_determinizations):
            det_root_state = determinize_state(
                engine, state, observer_pid=root_pid, rng=rng, belief_pred=belief_for_det
            )
            # Fixed seed per determinization keeps shuffle chance outcomes consistent across sims!
            det_seed = rng.getrandbits(32)
            root = _MCTSNode(player=root_pid)
            root.eval_val = root_val
            p_sum = sum(float(root_probs[a]) for a in legal)
            inv = 1.0 / p_sum if p_sum > 1e-8 else 1.0 / len(legal)
            for a in legal:
                root.children[a] = _MCTSNode(
                    player=root_pid, prior=float(root_probs[a]) * inv if p_sum > 1e-8 else inv
                )
            root.expanded = True

            for _ in range(self.sims_per_det):
                sim_state = det_root_state.clone()
                sim_rng = random.Random(det_seed)
                node = root
                # path holds (parent_player, child_node)
                path: List[Tuple[int, _MCTSNode]] = []
                depth = 0

                while node.expanded and not sim_state.is_terminal and depth < self.max_depth:
                    parent_player = sim_state.decision_player
                    cur_legal = engine.legal_actions(sim_state)
                    if not cur_legal:
                        break
                    act, child = self._select_child(node, cur_legal)
                    path.append((parent_player, child))
                    engine.step(sim_state, act, rng=sim_rng)
                    node = child
                    node.player = sim_state.decision_player
                    depth += 1

                if sim_state.is_terminal:
                    if sim_state.winner == 2:
                        leaf_val_p0 = 0.0
                    else:
                        leaf_val_p0 = 1.0 if sim_state.winner == 0 else -1.0
                else:
                    v_cur = self._expand(engine, sim_state, node)
                    leaf_val_p0 = v_cur if sim_state.decision_player == 0 else -v_cur

                root.visits += 1
                for parent_player, ch in path:
                    ch.visits += 1
                    ch.value_sum += leaf_val_p0 if parent_player == 0 else -leaf_val_p0

            for a, ch in root.children.items():
                total_visits[a] += ch.visits
                total_values[a] += ch.value_sum

        # Pick action with highest aggregated visits (tie-broken by mean Q-value)
        best_action = max(
            legal,
            key=lambda a: (
                total_visits[a],
                total_values[a] / max(1, total_visits[a]),
                float(root_probs[a]),
            ),
        )
        return int(best_action)
