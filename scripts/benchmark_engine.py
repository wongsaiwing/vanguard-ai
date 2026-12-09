"""Engine speed, rule integrity, and 4x4 Standard deck matchup matrix benchmark."""

from __future__ import annotations

import random
import time
from collections import Counter, defaultdict

from vanguard_ai.agents import HeuristicProAgent, RandomAgent
from vanguard_ai.engine import DECK_NAMES, VanguardEngine, encode_observation


def main() -> None:
    eng = VanguardEngine()
    pro = HeuristicProAgent()
    rnd = RandomAgent()
    rng = random.Random(2026)

    print("=== 1. ProHeuristic vs Random (80 games) ===")
    t0 = time.perf_counter()
    wins = steps = 0
    reasons: Counter[str] = Counter()
    for i in range(80):
        st = eng.new_game(DECK_NAMES[i % 4], DECK_NAMES[(i // 4) % 4], rng=rng, first_player=i % 2)
        while not st.is_terminal:
            act = pro.select_action(eng, st, rng) if st.decision_player == 0 else rnd.select_action(eng, st, rng)
            eng.step(st, act, rng)
            steps += 1
        wins += int(st.winner == 0)
        reasons[st.win_reason] += 1
    dt = time.perf_counter() - t0
    print(f"  Win Rate: {wins}/80 ({wins/80:.1%}) | Reasons: {dict(reasons)}")
    print(f"  Throughput: {steps/dt:,.0f} steps/sec ({80/dt:.1f} games/sec)")

    print("\n=== 2. 4x4 Standard Deck Matchup Matrix (Pro vs Pro, 160 games) ===")
    matrix_wins: dict[tuple[str, str], int] = defaultdict(int)
    matrix_games: dict[tuple[str, str], int] = defaultdict(int)
    t0 = time.perf_counter()
    steps2 = 0
    for d0 in DECK_NAMES:
        for d1 in DECK_NAMES:
            for k in range(10):
                st = eng.new_game(d0, d1, rng=rng, first_player=k % 2)
                while not st.is_terminal:
                    eng.step(st, pro.select_action(eng, st, rng), rng)
                    steps2 += 1
                matrix_games[(d0, d1)] += 1
                if st.winner == 0:
                    matrix_wins[(d0, d1)] += 1
    dt2 = time.perf_counter() - t0
    header = f"{'Deck (P0 \\ P1)':16s}" + "".join(f"{d:15s}" for d in DECK_NAMES)
    print("  " + header)
    for d0 in DECK_NAMES:
        row = f"  {d0:16s}"
        for d1 in DECK_NAMES:
            w = matrix_wins[(d0, d1)]
            n = matrix_games[(d0, d1)]
            row += f"{w:2d}/{n:<2d} ({w/n:4.0%})    "
        print(row)
    print(f"  Throughput: {steps2/dt2:,.0f} steps/sec ({160/dt2:.1f} games/sec)")

    print("\n=== 3. Observation Encoding Benchmark (40 games) ===")
    t0 = time.perf_counter()
    enc_steps = 0
    for i in range(40):
        st = eng.new_game(DECK_NAMES[i % 4], DECK_NAMES[(i + 1) % 4], rng=rng)
        while not st.is_terminal:
            _ = encode_observation(eng, st, st.decision_player, include_privileged=True)
            eng.step(st, pro.select_action(eng, st, rng), rng)
            enc_steps += 1
    dt3 = time.perf_counter() - t0
    print(f"  Encoded Throughput: {enc_steps/dt3:,.0f} obs-steps/sec ({40/dt3:.1f} games/sec)")


if __name__ == "__main__":
    main()
