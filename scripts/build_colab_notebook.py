"""Generate and validate the production Google Colab notebook (notebooks/Train_Vanguard_AI_Colab.ipynb)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["colab"] = {
        "name": "Train_Vanguard_AI_Colab.ipynb",
        "provenance": [],
        "gpuType": "T4",
    }
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
    }

    cells = []

    # Cell 1: Markdown Overview
    cells.append(
        nbf.v4.new_markdown_cell(
            """# Cardfight!! Vanguard Superhuman AI Trainer (Google Colab Edition)

Train a World-Champion-targeting **Cardfight!! Vanguard (Standard / DivineZ Format)** AI on a Google Colab GPU (**T4 / L4 / A100**) with automatic **Google Drive checkpointing & multi-session resume**.

### Algorithm & Architecture Highlights
- **Faithful Official Standard (DivineZ) Rules Engine**: 50-card Main Deck + 4-unit Ride Deck + Energy Generator Crest, Mulligan, Turn-1 rule, Persona Ride, Sentinels (`PG` + `Elementaria Sanctitude`), Intercept, Twin/Triple Drive, all 5 Trigger types + Nation OverTriggers, and 4 iconic decks (`Varga Dragres`, `Rezael`, `Blangdmire`, `Lianorn`).
- **Card-Entity Transformer + Entity-Pointer Policy (`VanguardTransformerNet`)**: Permutation-equivariant policy head over hand cards, board circles, opponent circles, attack pairs, and Drop revival candidates. Zero hidden-information leakage!
- **3-Stage Path to Superhuman Play**:
  1. **Behavior Cloning Warm-Start** (~2 min on T4): Rapidly boots the Transformer from our competitive `ProHeuristic` bot so GPU time isn't wasted learning basic Vanguard rules.
  2. **R-NaD + PPO + Asymmetric Oracle Critic + Opponent-Hand Belief + PFSP League Self-Play**:
     - *Asymmetric Oracle Critic* (training-only) sees hidden opponent hand & deck triggers to slash trigger-RNG variance in advantage estimation!
     - *Auxiliary Belief Head* trains the actor to predict opponent's hidden Sentinels, total shield, Persona Rides, and OverTrigger odds!
     - *R-NaD (Regularized Nash Dynamics)* KL-anchor prevents cycling in non-transitive TCG matchups and drives convergence toward Nash Equilibrium!
     - *PFSP League* maintains historical snapshots & drills against whichever opponent still challenges the model!
  3. **Test-Time Belief-Guided Determinized ISMCTS**: Combines the neural policy prior, observable Info-Value head, and Opponent-Hand Belief model with multi-world PUCT lookahead for maximum tournament strength!

> **Tip**: Select **Runtime -> Change runtime type -> T4 GPU** (free) or **L4 / A100 GPU** (Colab Pro) before running!
"""
        )
    )

    # Cell 2: Hardware Check & Google Drive Mount
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 1. Check GPU & Mount Google Drive (for crash-proof checkpointing)
import os, sys, torch

IN_COLAB = "google.colab" in sys.modules
print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
    if vram_gb >= 35:
        RECOMMENDED_PRESET, RECOMMENDED_ENVS, RECOMMENDED_EPS = "large", 64, 128
    elif vram_gb >= 14:
        RECOMMENDED_PRESET, RECOMMENDED_ENVS, RECOMMENDED_EPS = "base", 32, 64
    else:
        RECOMMENDED_PRESET, RECOMMENDED_ENVS, RECOMMENDED_EPS = "small", 24, 48
else:
    print("WARNING: No GPU detected! Switch Runtime -> Change runtime type -> GPU for 15x faster training.")
    RECOMMENDED_PRESET, RECOMMENDED_ENVS, RECOMMENDED_EPS = "tiny", 12, 24

print(f"Recommended settings -> preset={RECOMMENDED_PRESET}, parallel_envs={RECOMMENDED_ENVS}, episodes/iter={RECOMMENDED_EPS}")

MOUNT_DRIVE = True #@param {type:"boolean"}
DRIVE_ROOT = "/content/drive/MyDrive/vanguard_ai_runs" #@param {type:"string"}

if IN_COLAB and MOUNT_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs(DRIVE_ROOT, exist_ok=True)
    print(f"Google Drive mounted! Checkpoints will persist in: {DRIVE_ROOT}")
else:
    DRIVE_ROOT = "./checkpoints/colab_run"
    os.makedirs(DRIVE_ROOT, exist_ok=True)
    print(f"Using local checkpoint directory: {DRIVE_ROOT}")
"""
        )
    )

    # Cell 3: Install vanguard-ai
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 2. Install `vanguard-ai` Package
import importlib, importlib.util, os, subprocess, sys, zipfile

REPO_URL = "https://github.com/wongsaiwing/vanguard-ai.git" #@param {type:"string"}
ZIP_PATH_IN_DRIVE = "/content/drive/MyDrive/vanguard-ai.zip" #@param {type:"string"}

pkg_dir = None
if importlib.util.find_spec("vanguard_ai") is not None:
    print("`vanguard_ai` is already installed in this environment.")
elif os.path.exists("pyproject.toml") and os.path.isdir("vanguard_ai"):
    pkg_dir = os.path.abspath(".")
    print(f"Found vanguard-ai in current directory: {pkg_dir}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", pkg_dir])
elif REPO_URL.strip():
    pkg_dir = os.path.abspath("vanguard-ai")
    if not os.path.exists(pkg_dir):
        subprocess.check_call(["git", "clone", REPO_URL.strip(), pkg_dir])
    else:
        subprocess.call(["git", "-C", pkg_dir, "pull", "-q"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", pkg_dir])
elif os.path.exists(ZIP_PATH_IN_DRIVE):
    with zipfile.ZipFile(ZIP_PATH_IN_DRIVE, "r") as zf:
        zf.extractall("/content/vanguard-ai-src")
    pkg_dir = "/content/vanguard-ai-src"
    if os.path.exists(os.path.join(pkg_dir, "vanguard-ai", "pyproject.toml")):
        pkg_dir = os.path.join(pkg_dir, "vanguard-ai")
    pkg_dir = os.path.abspath(pkg_dir)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", pkg_dir])
elif IN_COLAB:
    print("Upload `vanguard-ai.zip` when prompted (or set REPO_URL / ZIP_PATH_IN_DRIVE above)...")
    from google.colab import files
    uploaded = files.upload()
    zname = next(iter(uploaded.keys()))
    with zipfile.ZipFile(zname, "r") as zf:
        zf.extractall("/content/vanguard-ai-src")
    pkg_dir = "/content/vanguard-ai-src"
    if os.path.exists(os.path.join(pkg_dir, "vanguard-ai", "pyproject.toml")):
        pkg_dir = os.path.join(pkg_dir, "vanguard-ai")
    pkg_dir = os.path.abspath(pkg_dir)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", pkg_dir])

# Ensure newly editable-installed package is immediately importable in the running Colab kernel
if pkg_dir is not None and pkg_dir not in sys.path:
    sys.path.insert(0, pkg_dir)
importlib.invalidate_caches()

import vanguard_ai
from vanguard_ai.engine import DEFAULT_DECKS, DECK_NAMES, DEFAULT_REGISTRY, validate_deck
for dname, dspec in DEFAULT_DECKS.items():
    validate_deck(dspec, DEFAULT_REGISTRY)
print(f"vanguard-ai v{vanguard_ai.__version__} ready! Registry: {len(DEFAULT_REGISTRY)} cards | Decks: {DECK_NAMES}")
"""
        )
    )

    # Cell 4: Engine Speed Benchmark
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 3. Quick Engine Speed & ProHeuristic Baseline Sanity Check
import random, time
from vanguard_ai.engine import VanguardEngine, DECK_NAMES
from vanguard_ai.agents import HeuristicProAgent, RandomAgent

eng = VanguardEngine()
pro, rnd = HeuristicProAgent(), RandomAgent()
rng = random.Random(42)

t0 = time.perf_counter()
wins, steps = 0, 0
for i in range(40):
    st = eng.new_game(DECK_NAMES[i % 4], DECK_NAMES[(i + 1) % 4], rng=rng, first_player=i % 2)
    while not st.is_terminal:
        a = pro.select_action(eng, st, rng) if st.decision_player == 0 else rnd.select_action(eng, st, rng)
        eng.step(st, a, rng)
        steps += 1
    wins += int(st.winner == 0)
dt = time.perf_counter() - t0
print(f"ProHeuristic vs Random: {wins}/40 ({wins/40:.1%}) | Speed: {steps/dt:,.0f} steps/sec ({40/dt:.1f} games/sec)")
"""
        )
    )

    # Cell 5: Training Configuration
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 4. Configure Superhuman Training Run
from vanguard_ai.training import TrainConfig, VanguardTrainer

RUN_NAME = "vanguard_superhuman_v1" #@param {type:"string"}
MODEL_PRESET = "auto" #@param ["auto", "tiny", "small", "base", "large"]
BC_WARMSTART_GAMES = 300 #@param {type:"integer"}
BC_EPOCHS = 8 #@param {type:"integer"}
TOTAL_RL_ITERATIONS = 300 #@param {type:"integer"}
PARALLEL_ENVS = 0 #@param {type:"integer"}
EPISODES_PER_ITER = 0 #@param {type:"integer"}
EVAL_INTERVAL = 15 #@param {type:"integer"}
EVAL_GAMES = 36 #@param {type:"integer"}
RESUME_IF_EXISTS = True #@param {type:"boolean"}

preset = RECOMMENDED_PRESET if MODEL_PRESET == "auto" else MODEL_PRESET
n_envs = RECOMMENDED_ENVS if PARALLEL_ENVS <= 0 else PARALLEL_ENVS
eps_iter = RECOMMENDED_EPS if EPISODES_PER_ITER <= 0 else EPISODES_PER_ITER

ckpt_path = os.path.join(DRIVE_ROOT, RUN_NAME)

cfg = TrainConfig(
    model_preset=preset,
    bc_games=BC_WARMSTART_GAMES,
    bc_epochs=BC_EPOCHS,
    bc_batch_size=512 if torch.cuda.is_available() else 256,
    total_iterations=TOTAL_RL_ITERATIONS,
    num_parallel_envs=n_envs,
    episodes_per_iter=eps_iter,
    minibatch_size=512 if torch.cuda.is_available() else 256,
    eval_interval=EVAL_INTERVAL,
    eval_games=EVAL_GAMES,
    snapshot_interval=max(10, EVAL_INTERVAL),
    checkpoint_dir=ckpt_path,
    use_amp=torch.cuda.is_available(),
)
print("Training Configuration:", cfg.to_dict())
"""
        )
    )

    # Cell 6: Launch Training
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 5. Train Model (Stage 1: BC Warm-Start -> Stage 2: R-NaD + PPO + PFSP Self-Play)
trainer = VanguardTrainer(cfg)
history = trainer.train(resume=RESUME_IF_EXISTS, verbose=True)
print(f"\\nFinished Iteration {trainer.iteration}! Best Win Rate vs ProHeuristic: {trainer.best_vs_heuristic:.1%}")
print(f"Best model saved to: {os.path.join(ckpt_path, 'best_model.pt')}")
"""
        )
    )

    # Cell 7: Live Learning Curves Dashboard
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 6. Plot Training Dashboard (Win Rate, Elo, Losses, Belief Accuracy, R-NaD KL)
import json
import matplotlib.pyplot as plt

metrics_file = os.path.join(ckpt_path, "metrics.json")
hist = json.loads(open(metrics_file).read()) if os.path.exists(metrics_file) else history

eval_rows = [r for r in hist if "vs_pro_wr" in r]
rl_rows = [r for r in hist if r.get("stage") == "rl_rnad_ppo"]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Cardfight!! Vanguard AI Training Progress (R-NaD + PPO + Oracle Critic + Belief)", fontsize=14, fontweight="bold")

# 1. Win Rate vs ProHeuristic & Random
ax = axes[0, 0]
if eval_rows:
    xs = [r["iteration"] for r in eval_rows]
    wr_pro = [r["vs_pro_wr"] * 100 for r in eval_rows]
    ci_lo = [r.get("vs_pro_ci_lo", r["vs_pro_wr"]) * 100 for r in eval_rows]
    ci_hi = [r.get("vs_pro_ci_hi", r["vs_pro_wr"]) * 100 for r in eval_rows]
    wr_rnd = [r["vs_rnd_wr"] * 100 for r in eval_rows]
    ax.plot(xs, wr_pro, "o-", label="vs ProHeuristic (%)", linewidth=2)
    ax.fill_between(xs, ci_lo, ci_hi, alpha=0.2)
    ax.plot(xs, wr_rnd, "s--", label="vs Random (%)", alpha=0.8)
    ax.axhline(50, color="gray", linestyle=":", label="50% Parity")
ax.set_title("Evaluation Win Rate")
ax.set_xlabel("RL Iteration")
ax.set_ylabel("Win Rate (%)")
ax.set_ylim(0, 105)
ax.legend()
ax.grid(alpha=0.3)

# 2. Estimated Elo Trajectory
ax = axes[0, 1]
if eval_rows:
    xs = [r["iteration"] for r in eval_rows]
    elos = [r["est_elo"] for r in eval_rows]
    ax.plot(xs, elos, "o-", color="#2ca02c", linewidth=2, label="VanguardAI Est. Elo")
    ax.axhline(1400, color="#d62728", linestyle="--", label="ProHeuristic Anchor (1400)")
    ax.axhline(1600, color="#9467bd", linestyle=":", label="Master Target (1600+)")
ax.set_title("Estimated Elo Rating")
ax.set_xlabel("RL Iteration")
ax.set_ylabel("Elo")
ax.legend()
ax.grid(alpha=0.3)

# 3. Critic & Belief Losses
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

# 4. Entropy & R-NaD KL
ax = axes[1, 1]
if rl_rows:
    xs = [r["iteration"] for r in rl_rows]
    l1 = ax.plot(xs, [r["entropy"] for r in rl_rows], label="Policy Entropy", color="#ff7f0e")
    ax2 = ax.twinx()
    l2 = ax2.plot(xs, [r["rnad_kl"] for r in rl_rows], label="R-NaD KL(pi || pi_reg)", color="#1f77b4", linestyle="--")
    ax2.set_ylabel("KL Divergence")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left")
ax.set_title("Exploration Entropy & R-NaD Nash Stability")
ax.set_xlabel("RL Iteration")
ax.set_ylabel("Entropy (nats)")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(ckpt_path, "training_dashboard.png"), dpi=150)
plt.show()
"""
        )
    )

    # Cell 8: Full Elo Tournament (including Belief-Guided ISMCTS!)
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 7. Stage 3: Full Round-Robin Elo Tournament (Neural Policy + Belief-Guided ISMCTS!)
from vanguard_ai.agents import BeliefISMCTSAgent, HeuristicProAgent, NeuralAgent, RandomAgent
from vanguard_ai.training import load_trained_model, run_round_robin_tournament

best_ckpt = os.path.join(ckpt_path, "best_model.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
best_model, meta = load_trained_model(best_ckpt, device=device)
print(f"Loaded best_model.pt from iter {meta.get('iteration')} (best vs Pro: {meta.get('best_vs_heuristic', 0):.1%})")

TOURNAMENT_GAMES_PER_PAIR = 20 #@param {type:"integer"}
ISMCTS_DETS = 4 #@param {type:"integer"}
ISMCTS_SIMS = 16 #@param {type:"integer"}

agents = [
    RandomAgent("Random"),
    HeuristicProAgent("ProHeuristic"),
    NeuralAgent(best_model, device=device, temperature=0.0, name="NeuralPolicy"),
    BeliefISMCTSAgent(
        best_model, device=device,
        num_determinizations=ISMCTS_DETS, sims_per_det=ISMCTS_SIMS,
        name=f"ISMCTS({ISMCTS_DETS}x{ISMCTS_SIMS})",
    ),
]

elos, matches = run_round_robin_tournament(agents, games_per_pair=TOURNAMENT_GAMES_PER_PAIR)
print("\\n=== HEAD-TO-HEAD RESULTS ===")
for m in matches:
    print(f"  {m.agent_a:16s} vs {m.agent_b:16s}: {m.wins_a:2d}-{m.wins_b:2d}-{m.draws} ({m.winrate_a:5.1%}, 95% CI [{m.ci95_low:.0%}, {m.ci95_high:.0%}])")

print("\\n=== BRADLEY-TERRY ELO LEADERBOARD (ProHeuristic = 1400) ===")
for name, elo in sorted(elos.items(), key=lambda kv: kv[1], reverse=True):
    print(f"  {name:18s}: {elo:6.1f} Elo")
"""
        )
    )

    # Cell 9: Inspect AI Brain (Move Probs + Win Rate + Opponent Hand Belief)
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 8. Inspect the AI's Brain (Live Win-Rate Eval, Top Moves & Opponent-Hand Belief!)
import random
from vanguard_ai.cli.play import render_board
from vanguard_ai.engine import VanguardEngine, Phase

eng = VanguardEngine()
pro = HeuristicProAgent()
ai_probe = NeuralAgent(best_model, device=device, temperature=0.0, name="VanguardAI")
rng = random.Random(2026)

st = eng.new_game("varga_dragres", "rezael", rng=rng, first_player=0)
# Advance to a mid-game Battle or Guard decision around Turn 5-6
while not st.is_terminal and (st.turn_number < 5 or st.phase not in (Phase.BATTLE_SELECT, Phase.GUARD)):
    a = ai_probe.select_action(eng, st, rng) if st.decision_player == 0 else pro.select_action(eng, st, rng)
    eng.step(st, a, rng)

if not st.is_terminal:
    print(render_board(eng, st, human_pid=st.decision_player))
    analysis = ai_probe.analyze(eng, st, top_k=5)
    print(f"\\nEstimated Win Probability: {analysis.win_prob:.1%} (value={analysis.value:+.3f})")
    print("\\nTop-5 Candidate Lines:")
    for rank, (aid, prob, desc) in enumerate(analysis.top_actions, 1):
        print(f"  {rank}. [{prob:5.1%}] {desc}")
    print("\\nPredicted Opponent Hidden Hand Belief (from ONLY legal public info!):")
    for k, v in analysis.belief_summary.items():
        print(f"  - {k:28s}: {v:.2f}")
"""
        )
    )

    # Cell 10: Interactive Play vs Your Trained AI
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 9. Play a Live Match Against Your Trained AI! (Set PLAY_NOW=True to start)
PLAY_NOW = False #@param {type:"boolean"}
YOUR_DECK = "varga_dragres" #@param ["varga_dragres", "rezael", "blangdmire", "lianorn"]
AI_DECK = "rezael" #@param ["varga_dragres", "rezael", "blangdmire", "lianorn"]
AI_USE_ISMCTS = True #@param {type:"boolean"}

if PLAY_NOW:
    eng = VanguardEngine()
    rng = random.Random()
    ai_opp = (
        BeliefISMCTSAgent(best_model, device=device, num_determinizations=4, sims_per_det=16, name="VanguardISMCTS")
        if AI_USE_ISMCTS
        else NeuralAgent(best_model, device=device, temperature=0.0, name="VanguardAI")
    )
    coach = NeuralAgent(best_model, device=device, temperature=0.0)
    st = eng.new_game(YOUR_DECK, AI_DECK, rng=rng, first_player=0)
    print(f"Stand up, Vanguard!! You ({YOUR_DECK}) vs {ai_opp.name} ({AI_DECK})")
    while not st.is_terminal:
        if st.decision_player == 0:
            print(render_board(eng, st, human_pid=0))
            legal = eng.legal_actions(st)
            for idx, a in enumerate(legal):
                print(f"  ({idx}) {eng.describe_action(st, a)}")
            info = coach.analyze(eng, st, top_k=1)
            print(f"  [AI Coach: Win%={info.win_prob:.1%} | Suggested: {info.top_actions[0][2]}]")
            raw = input("Enter action number (or q to quit): ").strip()
            if raw.lower() == "q":
                break
            act = legal[int(raw)] if raw.isdigit() and 0 <= int(raw) < len(legal) else legal[0]
            eng.step(st, act, rng=rng)
        else:
            act = ai_opp.select_action(eng, st, rng=rng)
            print(f"[AI] {eng.describe_action(st, act)}")
            eng.step(st, act, rng=rng)
    if st.is_terminal:
        print(f"=== GAME OVER: {'YOU WIN!' if st.winner == 0 else 'AI WINS!'} ({st.win_reason}, Turn {st.turn_number}) ===")
else:
    print("Set PLAY_NOW = True above and re-run this cell to play interactively against your AI!")
"""
        )
    )

    # Cell 11: Roadmap to Superhuman & Custom Decks
    cells.append(
        nbf.v4.new_markdown_cell(
            """## Scaling Further Toward True World-Champion Strength

1. **Multi-Session Colab Scaling**:
   - Because `latest_checkpoint.pt` + `best_model.pt` save atomically to Google Drive every `EVAL_INTERVAL` iterations, you can simply increase `TOTAL_RL_ITERATIONS` (e.g., `300 -> 800 -> 2000`) across multiple Colab sessions with `RESUME_IF_EXISTS = True`!
   - On a Colab **T4 GPU**, `base` (~3.2M params) processes ~1,500–3,000+ decisions/sec (300 iterations ≈ 20,000 games ≈ 1.5–2.5 hours!).
   - On a Colab **A100 GPU**, `large` (~10.8M params) with `64` parallel envs runs ~6,000–10,000+ decisions/sec (1,500 iterations ≈ 200,000 games!).
2. **Increase ISMCTS Search Budget for Tournament Play**:
   - Raise `ISMCTS_DETS = 12`, `ISMCTS_SIMS = 48` at test time for deep multi-turn attack-order, trigger-odds, and guard-threshold calculation.
3. **Add Your Own Custom Standard Decks**:
   - Drop a JSON decklist matching official 50+5 Fighter's Rules and load it with `vanguard_ai.engine.load_deck_from_json("my_deck.json")`, or register new cards in `vanguard_ai/engine/cards.py` — the Card-Entity Transformer's structured features & Entity-Pointer heads automatically transfer skills across cards!
"""
        )
    )

    nb.cells = cells
    return nb


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "notebooks" / "Train_Vanguard_AI_Colab.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    nbf.validate(nb)
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Validated and wrote Colab notebook: {out_path} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
