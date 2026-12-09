"""CLI tournament evaluator comparing Random, ProHeuristic, Neural Policy, and Belief-Guided ISMCTS."""

from __future__ import annotations

import argparse

import torch

from vanguard_ai.agents.heuristic_agent import HeuristicProAgent
from vanguard_ai.agents.ismcts import BeliefISMCTSAgent
from vanguard_ai.agents.neural_agent import NeuralAgent
from vanguard_ai.agents.random_agent import RandomAgent
from vanguard_ai.training.evaluator import run_round_robin_tournament
from vanguard_ai.training.trainer import load_trained_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Vanguard AI checkpoints in an Elo tournament")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt or latest_checkpoint.pt")
    parser.add_argument("--games", type=int, default=20, help="Paired games per matchup")
    parser.add_argument("--with-ismcts", action="store_true", help="Include Belief-Guided ISMCTS agent")
    parser.add_argument("--dets", type=int, default=4, help="ISMCTS determinizations")
    parser.add_argument("--sims", type=int, default=16, help="ISMCTS simulations per determinization")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_trained_model(args.checkpoint, device=device)
    print(f"Loaded checkpoint '{args.checkpoint}' (iter={ckpt.get('iteration', '?')}, device={device})")

    agents = [
        RandomAgent("Random"),
        HeuristicProAgent("ProHeuristic"),
        NeuralAgent(model, device=device, temperature=0.0, name="NeuralPolicy"),
    ]
    if args.with_ismcts:
        agents.append(
            BeliefISMCTSAgent(
                model,
                device=device,
                num_determinizations=args.dets,
                sims_per_det=args.sims,
                name=f"ISMCTS({args.dets}x{args.sims})",
            )
        )

    elos, matches = run_round_robin_tournament(agents, games_per_pair=args.games)
    print("\n=== HEAD-TO-HEAD MATCHES ===")
    for m in matches:
        print(
            f"  {m.agent_a:16s} vs {m.agent_b:16s} : "
            f"{m.wins_a:2d}-{m.wins_b:2d}-{m.draws} ({m.winrate_a:5.1%}, "
            f"95% CI [{m.ci95_low:.0%}, {m.ci95_high:.0%}], avg {m.avg_turns:.1f} turns)"
        )

    print("\n=== BRADLEY-TERRY ELO RATINGS (ProHeuristic = 1400) ===")
    for name, elo in sorted(elos.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {name:18s} : {elo:6.1f} Elo")


if __name__ == "__main__":
    main()
