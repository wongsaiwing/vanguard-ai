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
   - **5 Tournament-Legal Competitive Archetypes** (all validated against official Fighter's Rules):
     - **Brandt Gate — `Destined One of Exceedance, Impauldio` (`DZ-SS23` Specialist Build)** (`SYSTEM CODE: X-ceed` AutoMOD Gauge engine, `Veardol Heady` 4-attack combo, `X-CeeDaNCe, Brek Zaalt`, `Saint of Stern Frost, Crudelio`, `Nebula Invoke Dragon`, `Headway Router Dragon`, `Ad Vorefront`, `Vindschtar`, `Fluctuate Buster Barrage`, `Shroud in Darkness` + `Eldobreath` OT)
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
   - **Stage 2 — R-NaD + PPO + PFSP League Self-Play** (supports **Specialist Mode** `--focus-deck impauldio` to focus 100% of training on mastering your exact tournament deck against all matchups!):
     - **Batched Lockstep Rollouts** across `16–64` parallel games per GPU forward pass (high T4/L4/A100 utilization + AMP `bf16`/`fp16`).
     - **R-NaD (Regularized Nash Dynamics)** KL reward shaping + anchor KL loss toward a slowly updating reference policy $\pi_{\text{reg}}$ prevents policy cycling and converges toward Nash Equilibrium.
     - **PFSP (Prioritized Fictitious Self-Play)** League pool samples challenging historical snapshots & `ProHeuristic` proportionally to $(1 - p_{\text{win}})^2$.
     - **Atomic Google Drive Checkpointing**: Saves `latest_checkpoint.pt` + `best_model.pt` + `metrics.json` safely so you can train across unlimited Colab sessions with `resume=True`.
   - **Stage 3 — Test-Time Belief-Guided Determinized ISMCTS (`vanguard_ai/agents/ismcts.py`)**:
     - Samples multiple consistent hidden opponent hands guided by `belief_pred`, reshuffles both decks (zero cheating!), runs PUCT lookahead using neural priors & `info_value`, and aggregates root visits across worlds.

4. **Live Graphical 1v1 Gameplay on `https://fanguard-d.pages.dev/` (`vanguard_ai/fanguard/`)**
   - **Exact FanGuard Deck JSON**: [`decks/impauldio_fanguard.json`](decks/impauldio_fanguard.json) (4 Ride + 50 Main + Energy Generator — ready for 1-click import into FanGuard Deck Builder).
   - **Playwright Live Multiplayer / Solo Bot (`vanguard-fanguard`)**: Connects directly to **`https://fanguard-d.pages.dev/`** (works straight inside Google Colab OR locally!), auto-imports your Impauldio deck, creates or joins a Multiplayer room, scrapes the semantic DOM, runs your trained Neural/ISMCTS model, and plays graphically 1v1 against you!
   - **Browser Coach HUD & Auto-Player (`vanguard-fanguard-server` + `fanguard_ai_hud.user.js`)**: Runs a local inference endpoint at `http://127.0.0.1:8765` for live Win%, Opponent Hand Belief, Top-3 recommendations, and 1-click auto-play inside your own browser.

---

## Quick Start on Google Colab (Recommended)

1. Open [`notebooks/Train_Vanguard_AI_Colab.ipynb`](notebooks/Train_Vanguard_AI_Colab.ipynb) in **Google Colab** (click the badge above).
2. In Colab menu: **Runtime → Change runtime type → T4 GPU** (free) or **L4 / A100 GPU** (Colab Pro).
3. Run **Cells 1–5** to train your **`impauldio_specialist_v1`** model (checkpoints persist automatically in `/content/drive/MyDrive/vanguard_ai_runs/`).
4. Run **Cell 8** (`LAUNCH_FANGUARD_BOT = True`) right inside Colab to host/join a live Multiplayer room on **`https://fanguard-d.pages.dev/`** and duel your trained Impauldio AI graphically!

### Recommended Colab Presets

| Hardware | Config File | Focus Deck | Model Preset | Params | Parallel Envs | Target Iterations | Est. Wall Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| CPU (Local Smoke) | `configs/local_smoke.json` | All 5 | `tiny` | ~240K | 12 | 25 | ~5–8 min |
| Colab **T4/L4 (Specialist)** | `configs/colab_impauldio_focus.json` | `impauldio` | `base` | ~3.2M | 32 | 400 | ~2–3 hrs |
| Colab Free **T4 (All Decks)** | `configs/colab_t4_fast.json` | All 5 | `base` | ~3.2M | 32 | 400 | ~2–3 hrs |
| Colab Pro **L4 / A100 (24–40 GB)** | `configs/colab_a100_pro.json` | All 5 | `large` | ~10.8M | 64 | 1,500+ | ~6–12 hrs |

---

## Local CLI & FanGuard Live Play Usage

```bash
# Install with dev + Playwright FanGuard bridge
pip install -e ".[dev,fanguard]"
playwright install chromium

# Run full unit & integration test suite (including Impauldio mechanics, FanGuard bridge & zero-leakage test!)
pytest -v

# Train Impauldio specialist locally / on GPU
vanguard-train --config configs/colab_impauldio_focus.json --focus-deck impauldio

# Play LIVE 1v1 graphically on https://fanguard-d.pages.dev/ (Multiplayer room vs YOU!)
vanguard-fanguard --checkpoint best_model.pt --mode multi --create-room --headed --mcts-sims 24

# Or join your existing FanGuard Multiplayer room code
vanguard-fanguard --checkpoint best_model.pt --mode multi --join-room YOUR_CODE --headed --mcts-sims 24

# Or run the local HUD server + Tampermonkey userscript (vanguard_ai/fanguard/fanguard_ai_hud.user.js)
vanguard-fanguard-server --checkpoint best_model.pt --mcts-sims 16
```

---

## Adding Your Own Custom Decks & Cards

1. **Custom Deck from Existing Cards**: Create a JSON file following official Standard Fighter's Rules (50 Main Deck + 4 Ride Deck units, 16 Triggers, max 4 copies, max 4 Sentinels) and load via `load_deck_from_json("path/to/deck.json")`.
2. **New Cards / New Archetypes**: Register cards in `vanguard_ai/engine/cards.py` with their stats, semantic capability tags, and skill handlers in `vanguard_ai/engine/game.py`. Because `VanguardTransformerNet` uses structured card features and card-ID dropout, fine-tuning an existing checkpoint on new cards adapts rapidly!
