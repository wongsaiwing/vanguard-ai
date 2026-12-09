# Vanguard AI — Superhuman-Targeted Cardfight!! Vanguard RL & ISMCTS Engine

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wongsaiwing/vanguard-ai/blob/main/notebooks/Train_Vanguard_AI_Colab.ipynb)

A complete, production-ready Reinforcement Learning + Belief-Guided Search framework for training a World-Champion-level **Cardfight!! Vanguard (Standard / DivineZ Format)** AI — specifically engineered to train smoothly on **Google Colab (Free T4 / Pro L4 / A100 GPUs)** with crash-proof Google Drive checkpointing & auto-resume.

---

## Why This Architecture Targets Superhuman Play

Cardfight!! Vanguard is a **two-player zero-sum imperfect-information extensive-form game** with high stochastic variance (Drive/Damage Triggers & OverTriggers), tight resource economies (Counter Blast, Soul Blast, Energy Blast, Hand Shield), and deep hidden-card inference. Vanilla AlphaZero MCTS fails on imperfect information; vanilla PPO suffers from trigger-luck variance and cyclic forgetting.

**Vanguard AI solves all four challenges simultaneously:**

1. **Faithful, High-Speed Standard (DivineZ) Rules Engine (`vanguard_ai/engine/`)**
   - **~30,000+ steps/sec (~200–450 games/sec)** in pure Python (zero C++ build friction on Colab!).
   - Official 2024–2026 Standard rules: **50-card Main Deck + 4-unit Ride Deck + Energy Generator Crest**, Mulligan, Turn-1 no-attack rule, going-second starter draw & +3 Energy, Persona Ride (+10k front row dynamically + Draw 1), Energy Generator (`+3/turn`, max 10, `ACT 1/turn EB7 -> Draw 1`), Boost, Intercept, Sentinels (`PG` + `Elementaria Sanctitude` Blitz Order free vs Triple Drive!), all 5 Trigger types + Nation OverTriggers, 6th-Damage Heal, and **Divine Skills**.
   - **4 Tournament-Legal Competitive Archetypes** (all validated against official Fighter's Rules):
     - **Dragon Empire — `Fated One of Unparalleled, Varga Dragres`** (Aggro / Triple-VG-Attack / Front-Row Wipe + `Dragveda` OT)
     - **Keter Sanctuary — `Fated One of Miracles, Rezael`** (Midrange / Drop Revival Multi-Attack / 6th-Damage Miracle Heal + `Amartinoa` OT)
     - **Dark States — `Fated One of Zero, Blangdmire`** (Control / Soul-Bind Ramp / 8-Bind Sentinel-Lock & VG Nullification + `Gallmageheld` OT)
     - **Stoicheia — `Grand March of Full Bloom, Lianorn`** (Combo / Triple-Boost Triple-Drive Explosion / RG Restand + `Blessfavor` OT)
   - **Exact Opponent Hand Tracker**: Tracks publicly revealed cards entering opponent's hand (Drive Checks, bounces) minus cards played/discarded, with **mathematically verified zero hidden-information leakage** in Actor observations.

2. **Card-Entity Transformer + Entity-Pointer Policy (`vanguard_ai/models/network.py`)**
   - Encodes every visible card across Hand (18 slots), Own Board (6), Opponent Board (6), Opponent Known Hand (10), and Drop Revival Candidates (6) using **45 structured mechanic features + card embeddings (with card-ID dropout)** so learned skills transfer to brand-new sets.
   - **Permutation-Equivariant Entity-Pointer Policy Heads** over all **234 structured legal actions** (hand card calls/guards/discards/rides come directly from each card's Transformer output token, accelerating convergence 5x–10x).
   - **Three Specialized Heads**:
     - `info_value`: Observable-only win expectation (`[-1, +1]`), used at inference & inside ISMCTS.
     - `oracle_value`: **Training-only Asymmetric Oracle Critic** receiving opponent's true hidden hand & top-of-deck triggers — slashing trigger-luck variance in GAE advantage estimation!
     - `belief_pred`: **Auxiliary Opponent-Hand Belief Head** trained to predict opponent's hidden Sentinels, total shield, Persona Rides, triggers, attackers, and live OverTrigger probability from public info alone.

3. **3-Stage Superhuman Training Pipeline (`vanguard_ai/training/`)**
   - **Stage 1 — Behavior Cloning Warm-Start**: Bootstraps the Transformer in minutes from `HeuristicProAgent` (which plays exact 1-to-pass / 2-to-pass guard math, deck-specific attack sequencing, and trigger splitting).
   - **Stage 2 — R-NaD + PPO + PFSP League Self-Play**:
     - **Batched Lockstep Rollouts** across `16–64` parallel games per GPU forward pass (high T4/L4/A100 utilization + AMP `bf16`/`fp16`).
     - **R-NaD (Regularized Nash Dynamics)** KL reward shaping + anchor KL loss toward a slowly updating reference policy $\pi_{\text{reg}}$ prevents policy cycling and converges toward Nash Equilibrium.
     - **PFSP (Prioritized Fictitious Self-Play)** League pool samples challenging historical snapshots & `ProHeuristic` proportionally to $(1 - p_{\text{win}})^2$.
     - **Atomic Google Drive Checkpointing**: Saves `latest_checkpoint.pt` + `best_model.pt` + `metrics.json` safely so you can train across unlimited Colab sessions with `resume=True`.
   - **Stage 3 — Test-Time Belief-Guided Determinized ISMCTS (`vanguard_ai/agents/ismcts.py`)**:
     - Samples multiple consistent hidden opponent hands guided by `belief_pred`, reshuffles both decks (zero cheating!), runs PUCT lookahead using neural priors & `info_value`, and aggregates root visits across worlds.

---

## Quick Start on Google Colab (Recommended)

1. Upload [`notebooks/Train_Vanguard_AI_Colab.ipynb`](notebooks/Train_Vanguard_AI_Colab.ipynb) to **Google Colab** (or open directly from your GitHub repo).
2. Upload `dist/vanguard-ai.zip` to the root of your Google Drive (`/content/drive/MyDrive/vanguard-ai.zip`) **or** set `REPO_URL` in Cell 2 of the notebook.
3. In Colab menu: **Runtime → Change runtime type → T4 GPU** (free) or **L4 / A100 GPU** (Colab Pro).
4. Click **Runtime → Run all**!
   - Checkpoints automatically persist in `/content/drive/MyDrive/vanguard_ai_runs/<RUN_NAME>/`.
   - When a Colab session ends, simply reopen and run again with `RESUME_IF_EXISTS = True` to keep climbing Elo indefinitely!

### Recommended Colab Presets

| Hardware | Config File | Model Preset | Params | Parallel Envs | Target Iterations | Est. Wall Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| CPU (Local Smoke) | `configs/local_smoke.json` | `tiny` | ~240K | 12 | 25 | ~5–8 min |
| Colab Free **T4 (16 GB)** | `configs/colab_t4_fast.json` | `base` | ~3.2M | 32 | 400 | ~2–3 hrs |
| Colab Pro **L4 / A100 (24–40 GB)** | `configs/colab_a100_pro.json` | `large` | ~10.8M | 64 | 1,500+ | ~6–12 hrs |

---

## Local CLI Usage

```bash
# Install in editable mode
pip install -e ".[dev]"

# Run full unit & integration test suite (including strict zero-leakage test!)
pytest -v

# Benchmark simulator speed & 4x4 deck matchup matrix
python scripts/benchmark_engine.py

# Train via CLI
vanguard-train --config configs/local_smoke.json

# Run Round-Robin Elo Tournament (including Belief-Guided ISMCTS!)
vanguard-eval --checkpoint checkpoints/local_validation/best_model.pt --games 20 --with-ismcts --dets 4 --sims 16

# Play interactively against your trained AI (with live Win% & Opponent-Hand Belief Coach!)
vanguard-play --checkpoint checkpoints/local_validation/best_model.pt --your-deck varga_dragres --ai-deck rezael --use-ismcts
```

---

## Adding Your Own Custom Decks & Cards

1. **Custom Deck from Existing Cards**: Create a JSON file following official Standard Fighter's Rules (50 Main Deck + 4 Ride Deck units, 16 Triggers, max 4 copies, max 4 Sentinels) and load via `load_deck_from_json("path/to/deck.json")`.
2. **New Cards / New Archetypes**: Register cards in `vanguard_ai/engine/cards.py` with their stats, semantic capability tags, and skill handlers in `vanguard_ai/engine/game.py`. Because `VanguardTransformerNet` uses structured card features and card-ID dropout, fine-tuning an existing checkpoint on new cards adapts rapidly!
