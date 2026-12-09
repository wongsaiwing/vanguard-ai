"""End-to-end validation training run on CPU proving BC warm-start -> R-NaD+PPO RL -> Belief-ISMCTS Elo gains."""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vanguard_ai.agents import BeliefISMCTSAgent, HeuristicProAgent, NeuralAgent, RandomAgent
from vanguard_ai.engine import Phase, VanguardEngine
from vanguard_ai.training import (
    TrainConfig,
    VanguardTrainer,
    load_trained_model,
    run_round_robin_tournament,
)


def plot_dashboard(history: list[dict], out_path: Path) -> None:
    eval_rows = [r for r in history if "vs_pro_wr" in r]
    rl_rows = [r for r in history if r.get("stage") == "rl_rnad_ppo"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.suptitle(
        "Cardfight!! Vanguard AI — Local Validation Run (BC Warm-Start -> R-NaD + PPO + Oracle Critic + Belief)",
        fontsize=12.5,
        fontweight="bold",
    )

    ax = axes[0, 0]
    if eval_rows:
        xs = [r["iteration"] for r in eval_rows]
        wr_pro = [r["vs_pro_wr"] * 100 for r in eval_rows]
        ci_lo = [r["vs_pro_ci_lo"] * 100 for r in eval_rows]
        ci_hi = [r["vs_pro_ci_hi"] * 100 for r in eval_rows]
        wr_rnd = [r["vs_rnd_wr"] * 100 for r in eval_rows]
        ax.plot(xs, wr_pro, "o-", label="vs ProHeuristic (%)", linewidth=2, color="#1f77b4")
        ax.fill_between(xs, ci_lo, ci_hi, alpha=0.2, color="#1f77b4")
        ax.plot(xs, wr_rnd, "s--", label="vs Random (%)", color="#2ca02c")
        ax.axhline(50, color="gray", linestyle=":", label="50% Parity")
    ax.set_title("Evaluation Win Rate")
    ax.set_xlabel("RL Iteration (0 = Post-BC Warm-Start)")
    ax.set_ylabel("Win Rate (%)")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    if eval_rows:
        xs = [r["iteration"] for r in eval_rows]
        elos = [r["est_elo"] for r in eval_rows]
        ax.plot(xs, elos, "o-", color="#2ca02c", linewidth=2, label="VanguardAI Est. Elo")
        ax.axhline(1400, color="#d62728", linestyle="--", label="ProHeuristic Anchor (1400)")
    ax.set_title("Estimated Elo Progression")
    ax.set_xlabel("RL Iteration")
    ax.set_ylabel("Elo")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    if rl_rows:
        xs = [r["iteration"] for r in rl_rows]
        ax.plot(xs, [r["oracle_vf_loss"] for r in rl_rows], label="Oracle Critic Loss")
        ax.plot(xs, [r["info_vf_loss"] for r in rl_rows], label="Info-State Value Loss")
        ax.plot(xs, [r["belief_loss"] for r in rl_rows], label="Opponent-Hand Belief Loss")
    ax.set_title("Value & Opponent-Hand Belief Losses")
    ax.set_xlabel("RL Iteration")
    ax.set_ylabel("Smooth L1 Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    if rl_rows:
        xs = [r["iteration"] for r in rl_rows]
        l1 = ax.plot(xs, [r["entropy"] for r in rl_rows], label="Policy Entropy", color="#ff7f0e")
        ax2 = ax.twinx()
        l2 = ax2.plot(xs, [r["rnad_kl"] for r in rl_rows], label="R-NaD KL", color="#1f77b4", linestyle="--")
        ax2.set_ylabel("R-NaD KL Divergence")
        lines = l1 + l2
        ax.legend(lines, [l.get_label() for l in lines], loc="upper left")
    ax.set_title("Policy Entropy & R-NaD KL Stability")
    ax.set_xlabel("RL Iteration")
    ax.set_ylabel("Entropy (nats)")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    cfg = TrainConfig.from_json(root / "configs" / "local_smoke.json")
    cfg.checkpoint_dir = str(root / "checkpoints" / "local_validation")

    trainer = VanguardTrainer(cfg, device="cpu")
    history = trainer.train(resume=False, verbose=True)

    ckpt_dir = Path(cfg.checkpoint_dir)
    plot_path = ckpt_dir / "training_dashboard.png"
    plot_dashboard(history, plot_path)
    print(f"\nSaved training dashboard plot -> {plot_path}")

    # Load best model & run Round-Robin Tournament comparing Random, ProHeuristic, NeuralPolicy, and Belief-ISMCTS!
    best_model, meta = load_trained_model(ckpt_dir / "best_model.pt", device="cpu")
    print(f"\n=== FINAL ROUND-ROBIN TOURNAMENT (best_model from iter {meta.get('iteration')}) ===")
    agents = [
        RandomAgent("Random"),
        HeuristicProAgent("ProHeuristic"),
        NeuralAgent(best_model, device="cpu", temperature=0.0, name="NeuralPolicy"),
        BeliefISMCTSAgent(
            best_model, device="cpu", num_determinizations=3, sims_per_det=8, name="ISMCTS(3x8)"
        ),
    ]
    elos, matches = run_round_robin_tournament(agents, games_per_pair=16, seed=2026)

    for m in matches:
        print(
            f"  {m.agent_a:16s} vs {m.agent_b:16s}: "
            f"{m.wins_a:2d}-{m.wins_b:2d}-{m.draws} ({m.winrate_a:5.1%}, "
            f"95% CI [{m.ci95_low:.0%}, {m.ci95_high:.0%}])"
        )
    print("\n=== BRADLEY-TERRY ELO RATINGS (ProHeuristic = 1400) ===")
    for name, elo in sorted(elos.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {name:18s}: {elo:6.1f} Elo")

    # Sample AI brain probe (belief & move probabilities)
    eng = VanguardEngine()
    probe = NeuralAgent(best_model, device="cpu", temperature=0.0)
    pro = HeuristicProAgent()
    rng = random.Random(2026)
    st = eng.new_game("varga_dragres", "rezael", rng=rng, first_player=0)
    while not st.is_terminal and (st.turn_number < 5 or st.phase != Phase.GUARD):
        act = probe.select_action(eng, st, rng) if st.decision_player == 0 else pro.select_action(eng, st, rng)
        eng.step(st, act, rng)
    probe_out = {}
    if not st.is_terminal:
        analysis = probe.analyze(eng, st, top_k=3)
        probe_out = {
            "turn": st.turn_number,
            "phase": st.phase.name,
            "win_prob": analysis.win_prob,
            "top_actions": [(desc, round(p, 4)) for _, p, desc in analysis.top_actions],
            "belief_summary": analysis.belief_summary,
        }
        print("\n=== SAMPLE GUARD-STEP AI ANALYSIS ===")
        print(json.dumps(probe_out, indent=2))

    report = {
        "best_iteration": meta.get("iteration"),
        "best_vs_heuristic": meta.get("best_vs_heuristic"),
        "elos": elos,
        "matches": [
            {
                "agent_a": m.agent_a,
                "agent_b": m.agent_b,
                "wins_a": m.wins_a,
                "wins_b": m.wins_b,
                "draws": m.draws,
                "winrate_a": m.winrate_a,
                "ci95": [m.ci95_low, m.ci95_high],
            }
            for m in matches
        ],
        "probe": probe_out,
    }
    (ckpt_dir / "validation_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved full validation report -> {ckpt_dir / 'validation_report.json'}")


if __name__ == "__main__":
    main()
