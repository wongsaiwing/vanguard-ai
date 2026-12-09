"""Trajectory rollout buffer with Asymmetric Oracle GAE and R-NaD KL reward shaping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Tuple

import numpy as np
import torch

from vanguard_ai.engine.env import EncodedObs


@dataclass
class StepRecord:
    obs: EncodedObs
    action: int
    log_prob: float
    reg_log_prob: float
    oracle_value: float
    info_value: float


class RolloutBuffer:
    """Stores completed trajectories and computes GAE advantages & minibatch iterators."""

    def __init__(
        self,
        gamma: float = 0.995,
        gae_lambda: float = 0.95,
        rnad_eta: float = 0.02,
    ) -> None:
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.rnad_eta = rnad_eta
        self.clear()

    def clear(self) -> None:
        self._entity_ids: List[np.ndarray] = []
        self._entity_feats: List[np.ndarray] = []
        self._entity_mask: List[np.ndarray] = []
        self._global_feats: List[np.ndarray] = []
        self._legal_mask: List[np.ndarray] = []
        self._priv_feats: List[np.ndarray] = []
        self._belief_targets: List[np.ndarray] = []
        self._actions: List[int] = []
        self._old_log_probs: List[float] = []
        self._reg_log_probs: List[float] = []
        self._advantages: List[float] = []
        self._oracle_returns: List[float] = []
        self._mc_returns: List[float] = []
        self._old_oracle_values: List[float] = []
        self.num_episodes: int = 0

    def __len__(self) -> int:
        return len(self._actions)

    def add_trajectory(self, steps: List[StepRecord], final_outcome: float) -> None:
        """Finalize one player's episode trajectory with GAE + R-NaD reward transformation."""
        T = len(steps)
        if T == 0:
            return
        self.num_episodes += 1

        # Compute per-step rewards: sparse terminal outcome + R-NaD KL reward penalty
        rewards = np.zeros(T, dtype=np.float32)
        rewards[T - 1] = final_outcome
        if self.rnad_eta > 0.0:
            for t in range(T):
                kl_step = np.clip(steps[t].log_prob - steps[t].reg_log_prob, -5.0, 5.0)
                rewards[t] -= self.rnad_eta * kl_step

        # Discounted Monte Carlo return (pure game outcome for unbiased Value anchor)
        mc_rets = np.zeros(T, dtype=np.float32)
        g_mc = final_outcome
        for t in range(T - 1, -1, -1):
            mc_rets[t] = g_mc
            g_mc *= self.gamma

        # Asymmetric Oracle Critic GAE (slashing trigger-luck variance!)
        adv = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        for t in range(T - 1, -1, -1):
            next_v = steps[t + 1].oracle_value if t + 1 < T else 0.0
            delta = rewards[t] + self.gamma * next_v - steps[t].oracle_value
            last_gae = delta + self.gamma * self.gae_lambda * last_gae
            adv[t] = last_gae

        oracle_rets = np.clip(
            adv + np.array([s.oracle_value for s in steps], dtype=np.float32), -1.5, 1.5
        )

        for t, rec in enumerate(steps):
            self._entity_ids.append(rec.obs.entity_ids)
            self._entity_feats.append(rec.obs.entity_feats)
            self._entity_mask.append(rec.obs.entity_mask)
            self._global_feats.append(rec.obs.global_feats)
            self._legal_mask.append(rec.obs.legal_mask)
            self._priv_feats.append(rec.obs.priv_feats)
            self._belief_targets.append(rec.obs.belief_targets)
            self._actions.append(rec.action)
            self._old_log_probs.append(rec.log_prob)
            self._reg_log_probs.append(rec.reg_log_prob)
            self._advantages.append(float(adv[t]))
            self._oracle_returns.append(float(oracle_rets[t]))
            self._mc_returns.append(float(mc_rets[t]))
            self._old_oracle_values.append(rec.oracle_value)

    def to_tensors(self, device: torch.device) -> Dict[str, torch.Tensor]:
        adv = np.asarray(self._advantages, dtype=np.float32)
        if len(adv) > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        return {
            "entity_ids": torch.from_numpy(np.stack(self._entity_ids)).to(device),
            "entity_feats": torch.from_numpy(np.stack(self._entity_feats)).to(device),
            "entity_mask": torch.from_numpy(np.stack(self._entity_mask)).to(device),
            "global_feats": torch.from_numpy(np.stack(self._global_feats)).to(device),
            "legal_mask": torch.from_numpy(np.stack(self._legal_mask)).to(device),
            "priv_feats": torch.from_numpy(np.stack(self._priv_feats)).to(device),
            "belief_targets": torch.from_numpy(np.stack(self._belief_targets)).to(device),
            "actions": torch.tensor(self._actions, dtype=torch.long, device=device),
            "old_log_probs": torch.tensor(self._old_log_probs, dtype=torch.float32, device=device),
            "reg_log_probs": torch.tensor(self._reg_log_probs, dtype=torch.float32, device=device),
            "advantages": torch.from_numpy(adv).to(device),
            "oracle_returns": torch.tensor(self._oracle_returns, dtype=torch.float32, device=device),
            "mc_returns": torch.tensor(self._mc_returns, dtype=torch.float32, device=device),
            "old_oracle_values": torch.tensor(self._old_oracle_values, dtype=torch.float32, device=device),
        }

    @staticmethod
    def iter_minibatches(
        data: Dict[str, torch.Tensor],
        batch_size: int,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        n = data["actions"].shape[0]
        perm = torch.randperm(n, device=data["actions"].device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            yield {k: v[idx] for k, v in data.items()}
