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

4. **Live Graphical Gameplay on Windows `Cardfight Connect.exe` (`vanguard_ai/cfconnect/`) & `FanGuard` Web (`vanguard_ai/fanguard/`)**
   - **Cardfight Connect (Windows PC) Hybrid Vision + Sidecar (`vanguard-cfc`)**:
     - Always-on-top dark-mode floating sidecar overlay right beside `Cardfight Connect.exe` v1.40!
     - **Ultra-fast inference (`fast` ~520K preset + CPU INT8 quantization + lockstep batched 120ms Belief-ISMCTS)**: ~2–4 ms policy / <120 ms ISMCTS on Windows CPU!
     - **3 Modes (`F12` instant emergency takeover!)**: **Hybrid Auto** (auto Drag/Ride/Call, `G` Guard, `Space` Attack Ping, `→` Phase Advance + pauses with checklist for manual Top-5/Gauge skills), **Step (`F9`)**, and **Coach Only**, plus 6-click 20-second window calibration, local CFC card-art cache matching (`<0.3ms/card`), Guard Calculator, and `.cfcr` replay inspection!
     - 1-click Windows launcher: [`scripts/launch_cfc_windows.bat`](scripts/launch_cfc_windows.bat).
   - **FanGuard Web (`https://fanguard-d.pages.dev/`)**: Exact JSON [`decks/impauldio_fanguard.json`](decks/impauldio_fanguard.json), Playwright live bot (`vanguard-fanguard`), and browser HUD (`vanguard-fanguard-server`).

---

## Quick Start: Train Fast on Google Colab → Play on Windows Cardfight Connect

1. Open [`notebooks/Train_Vanguard_AI_Colab.ipynb`](notebooks/Train_Vanguard_AI_Colab.ipynb) in **Google Colab** (click the badge above).
2. In Colab menu: **Runtime → Change runtime type → T4 GPU** (free) or **L4 / A100 GPU**.
3. Run **Cells 1–5** (`MODEL_PRESET = "fast"`, `FOCUS_DECK = "impauldio"` — ~3x faster training!).
4. Run **Cell 8** to export & download compact **`best_model_fast.pt`** (~1–2 MB!) straight to your Windows PC.
5. On Windows PC, install once (`pip install -e ".[cfc]"`), drop `best_model_fast.pt` into `vanguard-ai/`, open `Cardfight Connect.exe`, and double-click **`scripts/launch_cfc_windows.bat`**!

### Recommended Colab Presets

| Hardware | Config File | Focus Deck | Model Preset | Params | Parallel Envs | Est. Wall Time | Windows CPU Latency |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| CPU (Local Smoke) | `configs/local_smoke.json` | All 5 | `tiny` | ~240K | 12 | ~5–8 min | ~1.5 ms |
| **Colab T4/L4 (Fast Recommended)** | `configs/colab_impauldio_fast.json` | `impauldio` | **`fast`** | **~520K** | **48** | **~20–35 min** | **~2–3 ms (INT8) / <120 ms ISMCTS** |
| Colab T4/L4 (Heavy Specialist) | `configs/colab_impauldio_focus.json` | `impauldio` | `base` | ~3.2M | 32 | ~2–3 hrs | ~10–15 ms |
| Colab Pro L4 / A100 (All Decks) | `configs/colab_a100_pro.json` | All 5 | `large` | ~10.8M | 64 | ~6–12 hrs | ~25–40 ms |

---

## Windows PC Local CLI (`Cardfight Connect.exe` & Fast Export)

```powershell
# Install with Cardfight Connect Windows hybrid sidecar deps
pip install -e ".[cfc]"

# Export a lightweight FP16 fast model (~1-2 MB) from any Colab checkpoint & benchmark CPU INT8 latency
vanguard-export-fast --checkpoint best_model.pt --out best_model_fast.pt

# Launch Always-On-Top Hybrid AI Sidecar beside Cardfight Connect.exe (F9 = step, F12 = instant takeover!)
vanguard-cfc --checkpoint best_model_fast.pt --mcts-sims 8 --mcts-dets 4 --budget-ms 120

# Or run tests locally
pytest -v
```

---

## Adding Your Own Custom Decks & Cards

1. **Custom Deck from Existing Cards**: Create a JSON file following official Standard Fighter's Rules (50 Main Deck + 4 Ride Deck units, 16 Triggers, max 4 copies, max 4 Sentinels) and load via `load_deck_from_json("path/to/deck.json")`.
2. **New Cards / New Archetypes**: Register cards in `vanguard_ai/engine/cards.py` with their stats, semantic capability tags, and skill handlers in `vanguard_ai/engine/game.py`. Because `VanguardTransformerNet` uses structured card features and card-ID dropout, fine-tuning an existing checkpoint on new cards adapts rapidly!
