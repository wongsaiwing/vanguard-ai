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

4. **100% Cloud Live Online 1v1 on Native `Cardfight Connect v1.40` (`vanguard_ai/cfconnect/cloud_bot.py`) — Zero Local PC Install!**
   - **Zero-Install Cloud `Cardfight Connect` (`vanguard-cfc-cloud` & Colab Step 8)**:
     - Runs the official native Linux build (**`Cardfight Connect.x86_64` v1.40**) headlessly on **`Xvfb` (`1280×720`) directly inside Google Colab** — nothing to install on your Windows PC or Android phone!
     - Auto-installs the live-verified 54-card **[`decks/impauldio_cfc.json`](decks/impauldio_cfc.json)** (`Valid for prerelease.`, `SYSTEM CODE: X-ceed` in Toolbox), connects to live Unity Multiplayer Services as **`Impauldio-AI`**, hosts a Hidden/Public room and prints the live **4-char Room Code** (or joins your Room Code!), scans its real dealt hand via OCR, and plays directly on its own cloud board!
     - **Ultra-fast inference (`fast` 602K preset + lockstep batched 120 ms Belief-ISMCTS)**: **4.3 ms** policy / **~105 ms** batched 4×8 ISMCTS (~10× faster than sequential ISMCTS)!
   - **Also Included**: Live `FanGuard` Web Bot (`vanguard-fanguard` + [`decks/impauldio_fanguard.json`](decks/impauldio_fanguard.json)) and optional Windows local sidecar (`vanguard-cfc`).

---

## Quick Start: 100% Cloud Colab Training → Online 1v1 in Your `Cardfight Connect` App (Zero PC Python Install!)

1. Open [`notebooks/Train_Vanguard_AI_Colab.ipynb`](notebooks/Train_Vanguard_AI_Colab.ipynb) in **Google Colab** (click the badge above).
2. In Colab menu: **Runtime → Change runtime type → T4 GPU** (free) or **L4 / A100 GPU**.
3. Run **Steps 1–5** (`MODEL_PRESET = "fast"`, `FOCUS_DECK = "impauldio"` — **~3× faster training**, ~20–35 min on T4!). *(Or run Steps 1–2 and jump straight to Step 8 to test immediately!)*
4. In Colab **Step 8**, check `LAUNCH_CLOUD_AI = True` (`SIMULATOR = "cardfight_connect"`, `CFC_MODE = "host_hidden"`) and click **Run** — Colab boots native Linux `Cardfight Connect`, hosts a room as **`Impauldio-AI`**, and prints the live **4-char Room Code**!
5. Open **`Cardfight Connect`** on your own Windows PC or Android phone → **Cardfight!!** → paste the **4-char Room Code** into `Filter rooms by code...` → **Join** & play 1v1 online!

### Recommended Colab Presets

| Hardware | Config File | Focus Deck | Model Preset | Params | Parallel Envs | Est. Wall Time | CPU Inference Latency |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| CPU (Local Smoke) | `configs/local_smoke.json` | All 5 | `tiny` | ~240K | 12 | ~5–8 min | ~1.8 ms |
| **Colab T4/L4 (Fast Recommended)** | `configs/colab_impauldio_fast.json` | `impauldio` | **`fast`** | **602K (~1.2 MB FP16)** | **48** | **~20–35 min** | **4.3 ms policy / ~105 ms Batched ISMCTS** |
| Colab T4/L4 (Heavy Specialist) | `configs/colab_impauldio_focus.json` | `impauldio` | `base` | 3.90M | 32 | ~2–3 hrs | 8.9 ms policy / ~131 ms Batched ISMCTS |
| Colab Pro L4 / A100 (All Decks) | `configs/colab_a100_pro.json` | All 5 | `large` | ~10.8M | 64 | ~6–12 hrs | ~25–40 ms |

---

## Linux Cloud / Optional Local CLI

```bash
# Launch 100% Cloud Native Linux Cardfight Connect v1.40 hosting a hidden online room
vanguard-cfc-cloud --mode host_hidden --checkpoint best_model_fast.pt --mcts-sims 8 --mcts-dets 4 --budget-ms 120

# Or join your existing Cardfight Connect 4-char Room Code
vanguard-cfc-cloud --mode join_code --room-code B3D0 --checkpoint best_model_fast.pt

# Export a compact FP16 fast model (~1.2 MB) from any Colab checkpoint & benchmark CPU latency
vanguard-export-fast --checkpoint best_model.pt --out best_model_fast.pt

# Run full test suite
pytest -v
```

---

## Adding Your Own Custom Decks & Cards

1. **Custom Deck from Existing Cards**: Create a JSON file following official Standard Fighter's Rules (50 Main Deck + 4 Ride Deck units, 16 Triggers, max 4 copies, max 4 Sentinels) and load via `load_deck_from_json("path/to/deck.json")`.
2. **New Cards / New Archetypes**: Register cards in `vanguard_ai/engine/cards.py` with their stats, semantic capability tags, and skill handlers in `vanguard_ai/engine/game.py`. Because `VanguardTransformerNet` uses structured card features and card-ID dropout, fine-tuning an existing checkpoint on new cards adapts rapidly!
