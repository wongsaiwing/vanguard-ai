"""Fair paired-seat match evaluator, 4x4 deck matchup matrix, and Round-Robin Elo tournament."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from vanguard_ai.agents.base import Agent
from vanguard_ai.engine.decks import DECK_NAMES
from vanguard_ai.engine.game import VanguardEngine
from vanguard_ai.training.league import elo_diff_from_winrate, expected_score


@dataclass
class MatchStats:
    agent_a: str
    agent_b: str
    games: int
    wins_a: int
    wins_b: int
    draws: int
    winrate_a: float
    ci95_low: float
    ci95_high: float
    elo_diff: float
    avg_turns: float
    first_player_winrate: float
    deck_results: Dict[str, Tuple[int, int]] = field(default_factory=dict)


def _wilson_ci95(wins: float, n: int) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    z = 1.96
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def evaluate_match(
    agent_a: Agent,
    agent_b: Agent,
    num_games: int = 40,
    deck_pool: Optional[List[str]] = None,
    seed: int = 1000,
    engine: Optional[VanguardEngine] = None,
    focus_deck_a: Optional[str] = None,
) -> MatchStats:
    """Evaluate agent_a vs agent_b using paired seat-swapped games to halve variance."""
    if engine is None:
        engine = VanguardEngine()
    decks = list(deck_pool) if deck_pool is not None else list(DECK_NAMES)
    rng = random.Random(seed)

    wins_a = 0
    wins_b = 0
    draws = 0
    first_wins = 0
    total_turns = 0
    tracked_decks = list(dict.fromkeys(([focus_deck_a] if focus_deck_a else []) + decks))
    deck_wins: Dict[str, int] = {d: 0 for d in tracked_decks}
    deck_games: Dict[str, int] = {d: 0 for d in tracked_decks}

    pairs = max(1, num_games // 2)
    actual_games = pairs * 2

    for pair_idx in range(pairs):
        if focus_deck_a is not None:
            d0 = focus_deck_a
            d1 = decks[pair_idx % len(decks)]
        else:
            d0 = decks[pair_idx % len(decks)]
            d1 = decks[(pair_idx // len(decks) + pair_idx) % len(decks)]
        pair_seed = rng.getrandbits(32)

        # Game 1: A is seat 0 (goes 1st), B is seat 1 (goes 2nd)
        # Game 2: A is seat 1 (goes 2nd), B is seat 0 (goes 1st)
        for swap in (0, 1):
            game_rng = random.Random(pair_seed + swap * 9973)
            if swap == 0:
                p0_agent, p1_agent = agent_a, agent_b
                p0_deck, p1_deck = d0, d1
                a_seat = 0
            else:
                p0_agent, p1_agent = agent_b, agent_a
                p0_deck, p1_deck = d1, d0
                a_seat = 1

            state = engine.new_game(p0_deck, p1_deck, rng=game_rng, first_player=0)
            while not state.is_terminal:
                cur_agent = p0_agent if state.decision_player == 0 else p1_agent
                act = cur_agent.select_action(engine, state, rng=game_rng)
                engine.step(state, act, rng=game_rng)

            total_turns += state.turn_number
            if state.winner == state.first_player:
                first_wins += 1

            a_deck = p0_deck if a_seat == 0 else p1_deck
            deck_games[a_deck] += 1
            if state.winner == a_seat:
                wins_a += 1
                deck_wins[a_deck] += 1
            elif state.winner == 1 - a_seat:
                wins_b += 1
            else:
                draws += 1

    score_a = wins_a + 0.5 * draws
    wr = score_a / actual_games
    lo, hi = _wilson_ci95(score_a, actual_games)
    return MatchStats(
        agent_a=agent_a.name,
        agent_b=agent_b.name,
        games=actual_games,
        wins_a=wins_a,
        wins_b=wins_b,
        draws=draws,
        winrate_a=wr,
        ci95_low=lo,
        ci95_high=hi,
        elo_diff=elo_diff_from_winrate(wr),
        avg_turns=total_turns / actual_games,
        first_player_winrate=first_wins / actual_games,
        deck_results={d: (deck_wins[d], deck_games[d]) for d in decks},
    )


def run_round_robin_tournament(
    agents: List[Agent],
    games_per_pair: int = 20,
    anchor_name: str = "ProHeuristic",
    anchor_elo: float = 1400.0,
    seed: int = 2026,
) -> Tuple[Dict[str, float], List[MatchStats]]:
    """Run all-pairs tournament and compute maximum-likelihood Bradley-Terry Elo ratings."""
    engine = VanguardEngine()
    matches: List[MatchStats] = []
    names = [a.name for a in agents]
    pair_scores: Dict[Tuple[int, int], Tuple[float, int]] = {}

    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            stats = evaluate_match(
                agents[i],
                agents[j],
                num_games=games_per_pair,
                seed=seed + i * 100 + j,
                engine=engine,
            )
            matches.append(stats)
            sa = stats.wins_a + 0.5 * stats.draws
            sb = stats.wins_b + 0.5 * stats.draws
            pair_scores[(i, j)] = (sa, stats.games)
            pair_scores[(j, i)] = (sb, stats.games)

    # MAP-regularized Bradley-Terry Elo solver (Gaussian prior sigma=400 Elo handles 0%/100% sweeps cleanly!)
    elos = {name: anchor_elo for name in names}
    prior_strength = 0.0025  # gentle Gaussian pull toward anchor_elo
    step_scale = 20.0
    ln10_400 = math.log(10.0) / 400.0
    for _ in range(400):
        grads = {name: 0.0 for name in names}
        for i, ni in enumerate(names):
            g = -prior_strength * (elos[ni] - anchor_elo) * ln10_400
            for j, nj in enumerate(names):
                if i == j:
                    continue
                s_ij, n_ij = pair_scores[(i, j)]
                e_ij = expected_score(elos[ni], elos[nj])
                g += (s_ij - n_ij * e_ij)
            grads[ni] = g
        for ni in names:
            elos[ni] += step_scale * grads[ni]
        if anchor_name in elos:
            shift = anchor_elo - elos[anchor_name]
            for k in elos:
                elos[k] += shift

    return elos, matches
