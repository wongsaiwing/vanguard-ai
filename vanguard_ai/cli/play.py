"""Interactive CLI to play Cardfight!! Vanguard against your trained AI (with live win-rate & belief readout)."""

from __future__ import annotations

import argparse
import random

import torch

from vanguard_ai.agents.heuristic_agent import HeuristicProAgent
from vanguard_ai.agents.ismcts import BeliefISMCTSAgent
from vanguard_ai.agents.neural_agent import NeuralAgent
from vanguard_ai.engine.constants import CIRCLE_NAMES, NUM_CIRCLES
from vanguard_ai.engine.decks import DECK_NAMES
from vanguard_ai.engine.game import VanguardEngine
from vanguard_ai.engine.state import GameState
from vanguard_ai.training.trainer import load_trained_model


def render_board(engine: VanguardEngine, state: GameState, human_pid: int) -> str:
    opp_pid = 1 - human_pid
    me = state.players[human_pid]
    opp = state.players[opp_pid]

    def fmt_circle(pid: int, c: int) -> str:
        sl = state.players[pid].circles[c]
        if sl.card_id < 0:
            return f"{CIRCLE_NAMES[c]}: [Empty]"
        card = engine.card(sl.card_id)
        pw = engine.get_unit_power(state, pid, c)
        cr = engine.get_unit_crit(state, pid, c)
        st_s = "REST" if sl.rested else "STAND"
        return f"{CIRCLE_NAMES[c]}: {card.name[:18]} G{card.grade} {pw//1000}k C{cr} ({st_s})"

    lines = [
        "=" * 84,
        f"Turn {state.turn_number} | Phase: {state.phase.name} | TurnPlayer: P{state.turn_player} | Decision: P{state.decision_player}",
        f"OPP ({opp.deck_name}): Dmg {opp.damage_count}/6 (CB {opp.face_up_damage}) | E {opp.energy}/10 | Hand {len(opp.hand)} (Known {len(opp.known_hand_cards)}) | Soul {len(opp.soul)} | Bind {len(opp.bind_face_down)} | Deck {len(opp.deck)}",
        "  OPP Back : " + " | ".join(fmt_circle(opp_pid, c) for c in (3, 4, 5)),
        "  OPP Front: " + " | ".join(fmt_circle(opp_pid, c) for c in (1, 0, 2)),
        "-" * 84,
        "  YOU Front: " + " | ".join(fmt_circle(human_pid, c) for c in (1, 0, 2)),
        "  YOU Back : " + " | ".join(fmt_circle(human_pid, c) for c in (3, 4, 5)),
        f"YOU ({me.deck_name}): Dmg {me.damage_count}/6 (CB {me.face_up_damage}) | E {me.energy}/10 | Hand {len(me.hand)} | Soul {len(me.soul)} | Bind {len(me.bind_face_down)} | Deck {len(me.deck)}",
    ]
    hand_str = ", ".join(
        f"[{i}]{engine.card(cid).name}(G{engine.card(cid).grade}/Sh{engine.get_card_shield(state, human_pid, cid)//1000}k)"
        for i, cid in enumerate(me.hand)
    )
    lines.append(f"  HAND: {hand_str}")
    if state.battle.active:
        atk_p = engine.get_attack_power(state)
        lines.append(
            f"  BATTLE: Attacker={CIRCLE_NAMES[state.battle.attacker_circle]} ({atk_p:,}) -> "
            f"Target={CIRCLE_NAMES[state.battle.target_circle]} | GuardShield={state.battle.guard_shield:,} | "
            f"PG={state.battle.perfect_guarded}"
        )
    lines.append("=" * 84)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Cardfight!! Vanguard interactively vs trained AI")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained model .pt (uses ProHeuristic if omitted)")
    parser.add_argument("--your-deck", type=str, default="varga_dragres", choices=list(DECK_NAMES))
    parser.add_argument("--ai-deck", type=str, default="rezael", choices=list(DECK_NAMES))
    parser.add_argument("--use-ismcts", action="store_true", help="Enable Belief-Guided ISMCTS search for AI")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    neural_ref = None
    if args.checkpoint:
        model, _ = load_trained_model(args.checkpoint, device=device)
        neural_ref = NeuralAgent(model, device=device, temperature=0.0, name="VanguardAI")
        ai = (
            BeliefISMCTSAgent(model, device=device, num_determinizations=4, sims_per_det=20)
            if args.use_ismcts
            else neural_ref
        )
    else:
        ai = HeuristicProAgent("ProHeuristic")

    engine = VanguardEngine()
    rng = random.Random(args.seed)
    state = engine.new_game(args.your_deck, args.ai_deck, rng=rng, first_player=0)

    print(f"Stand up, Vanguard!! You ({args.your_deck}) vs {ai.name} ({args.ai_deck})")
    while not state.is_terminal:
        if state.decision_player == 0:
            print(render_board(engine, state, human_pid=0))
            legal = engine.legal_actions(state)
            for idx, a in enumerate(legal):
                print(f"  ({idx}) {engine.describe_action(state, a)}")
            if neural_ref is not None:
                info = neural_ref.analyze(engine, state, top_k=2)
                print(f"  [AI Coach: Your Est Win% = {info.win_prob:.1%} | Suggested: {info.top_actions[0][2]}]")
            while True:
                raw = input("Choose action index (or 'q' to quit): ").strip()
                if raw.lower() == "q":
                    return
                if raw.isdigit() and 0 <= int(raw) < len(legal):
                    act = legal[int(raw)]
                    break
                print("Invalid choice.")
            engine.step(state, act, rng=rng)
        else:
            act = ai.select_action(engine, state, rng=rng)
            print(f"[AI] {engine.describe_action(state, act)}")
            engine.step(state, act, rng=rng)

    print(render_board(engine, state, human_pid=0))
    outcome = "YOU WIN!" if state.winner == 0 else ("AI WINS!" if state.winner == 1 else "DRAW")
    print(f"\n=== GAME OVER: {outcome} (Reason: {state.win_reason}, Turns: {state.turn_number}) ===")


if __name__ == "__main__":
    main()
