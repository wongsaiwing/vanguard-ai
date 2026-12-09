"""Prioritized Fictitious Self-Play (PFSP) Opponent League & Elo Rating Tracker."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from vanguard_ai.models.config import ModelConfig
from vanguard_ai.models.network import VanguardTransformerNet


def expected_score(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + math.pow(10.0, (elo_b - elo_a) / 400.0))


def elo_diff_from_winrate(winrate: float, eps: float = 1e-4) -> float:
    w = max(eps, min(1.0 - eps, winrate))
    return -400.0 * math.log10(1.0 / w - 1.0)


def update_elo(elo_a: float, elo_b: float, score_a: float, k: float = 24.0) -> Tuple[float, float]:
    ea = expected_score(elo_a, elo_b)
    new_a = elo_a + k * (score_a - ea)
    new_b = elo_b + k * ((1.0 - score_a) - (1.0 - ea))
    return new_a, new_b


@dataclass
class LeagueMember:
    name: str
    kind: str  # "self", "snapshot", "heuristic", "random"
    iteration: int = 0
    elo: float = 1400.0
    winrate_ema: float = 0.5  # Learner's EMA win rate against this member
    games_played: int = 0
    state_dict: Optional[Dict[str, torch.Tensor]] = field(default=None, repr=False)


class PFSPLeague:
    """Maintains historical snapshots & anchored baselines for Prioritized Fictitious Self-Play."""

    def __init__(
        self,
        max_snapshots: int = 12,
        pfsp_power: float = 2.0,
        self_play_ratio: float = 0.50,
        heuristic_ratio: float = 0.15,
    ) -> None:
        self.max_snapshots = max_snapshots
        self.pfsp_power = pfsp_power
        self.self_play_ratio = self_play_ratio
        self.heuristic_ratio = heuristic_ratio
        self.snapshots: List[LeagueMember] = []
        self.heuristic_ema: float = 0.5
        self.heuristic_games: int = 0
        self.learner_elo: float = 1200.0

    def add_snapshot(self, model: VanguardTransformerNet, iteration: int, elo: Optional[float] = None) -> None:
        cpu_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        member = LeagueMember(
            name=f"snap_{iteration:04d}",
            kind="snapshot",
            iteration=iteration,
            elo=elo if elo is not None else self.learner_elo,
            winrate_ema=0.5,
            state_dict=cpu_sd,
        )
        self.snapshots.append(member)
        if len(self.snapshots) > self.max_snapshots:
            # Keep first snapshot (diversity anchor) + most recent / hardest snapshots
            keep_first = self.snapshots[0]
            rest = self.snapshots[1:]
            # Drop the easiest (highest learner winrate) among older snapshots
            drop_idx = max(range(len(rest) - 1), key=lambda i: rest[i].winrate_ema)
            rest.pop(drop_idx)
            self.snapshots = [keep_first] + rest

    def sample_opponent(self, rng: random.Random) -> Tuple[str, Optional[LeagueMember]]:
        """Return (opponent_kind, member_or_none) using PFSP prioritization."""
        r = rng.random()
        # Adaptive heuristic ratio: drill more vs heuristic while still < 75% WR, taper once crushed
        h_ratio = self.heuristic_ratio if self.heuristic_ema < 0.80 else self.heuristic_ratio * 0.4
        if r < h_ratio:
            return "heuristic", None
        if r < h_ratio + self.self_play_ratio or not self.snapshots:
            return "self", None

        # PFSP sampling over historical snapshots: weight = (1 - winrate_ema)^p + 0.1
        weights = [math.pow(max(0.05, 1.0 - m.winrate_ema), self.pfsp_power) + 0.1 for m in self.snapshots]
        tot = sum(weights)
        pick = rng.random() * tot
        cum = 0.0
        for m, w in zip(self.snapshots, weights):
            cum += w
            if pick <= cum:
                return "snapshot", m
        return "snapshot", self.snapshots[-1]

    def record_result(self, kind: str, member: Optional[LeagueMember], learner_won: float) -> None:
        alpha = 0.08
        if kind == "heuristic":
            self.heuristic_games += 1
            self.heuristic_ema = (1.0 - alpha) * self.heuristic_ema + alpha * learner_won
        elif kind == "snapshot" and member is not None:
            member.games_played += 1
            member.winrate_ema = (1.0 - alpha) * member.winrate_ema + alpha * learner_won

    def load_member_model(
        self,
        member: LeagueMember,
        config: ModelConfig,
        device: torch.device,
    ) -> VanguardTransformerNet:
        net = VanguardTransformerNet(config).to(device)
        assert member.state_dict is not None
        net.load_state_dict(member.state_dict)
        net.eval()
        return net

    def summary(self) -> Dict:
        return {
            "learner_elo": round(self.learner_elo, 1),
            "num_snapshots": len(self.snapshots),
            "heuristic_ema_wr": round(self.heuristic_ema, 3),
            "snapshots": [
                {"name": m.name, "elo": round(m.elo, 1), "learner_wr": round(m.winrate_ema, 3)}
                for m in self.snapshots[-5:]
            ],
        }
