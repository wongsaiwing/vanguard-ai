"""Generate and validate the production Google Colab notebook (notebooks/Train_Vanguard_AI_Colab.ipynb).

Tailored for:
1. Fast headless GPU RL training ("on paper") focused on mastering Brandt Gate
   《Destined One of Exceedance, Impauldio》(exact DZ-SS23 54-card decklist).
2. Direct live graphical 1v1 gameplay on https://fanguard-d.pages.dev/ via Playwright
   (Multiplayer room hosted/joined straight from Colab or locally — zero text UI!).
"""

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
            """# Cardfight!! Vanguard — Impauldio Specialist AI Trainer & FanGuard Web Player (Google Colab)

在 Google Colab GPU (**T4 / L4 / A100**) 上進行高速無頭強化學習訓練，專精掌握您的實戰卡組 **Brandt Gate《Destined One of Exceedance, Impauldio》(DZ-SS23 54 張完全還原版)**，訓練完成後直接透過 **`https://fanguard-d.pages.dev/`** 圖形介面與您真人 1v1 對戰！

### 核心架構與亮點
- **完全還原您的 Impauldio DZ-SS23 實戰卡組**：
  - Ride Deck：`Falstather` → `Inno Progrett`（置入 `SYSTEM CODE: X-ceed`）→ `Dras Evolia` → `Destined One of Exceedance, Impauldio`
  - Main Deck（50 張）：`Veardol Heady` x4（首戰不支援 4 連擊）、`Saint of Stern Frost, Crudelio` (`DZ-SS23/016`) x4、`X-CeeDaNCe, Brek Zaalt` (`DZ-SS23/036`) x4、`Ad Vorefront` x4、`Headway Router Dragon` x4、`Nebula Invoke Dragon` x3、`Sky-leap Conversion, Vindschtar` x1、`Fluctuate Buster Barrage` x2、`Shroud in Darkness` x1、`Planet Wall Dragon` x3、`Elementaria Sanctitude` x1、`Star Dragon Deity of Infinitude, Eldobreath` x1 等全套效果精確模擬！
- **紙上高速訓練（`focus_deck = "impauldio"` 專精模式）**：
  - 100% 算力集中於訓練 AI 操控 `Impauldio` 對抗全部 5 套主流卡組（`Impauldio` 鏡像、`Varga Dragres`、`Rezael`、`Blangdmire`、`Lianorn`）。
  - **三階段超人演算法**：Behavior Cloning 暖機 → R-NaD + PPO + 非對稱 Oracle Critic + 對手手牌 Belief 預測 + PFSP 聯盟自博弈 → 實戰 Belief-Guided ISMCTS 搜尋。
- **直接於 `https://fanguard-d.pages.dev/` 視覺化實戰（無文字介面！）**：
  - 最下方 Cell 可直接從 Colab 啟動 Playwright 連線 `https://fanguard-d.pages.dev/`，自動匯入您的 54 張 Impauldio 卡組 JSON，建立／加入 Multiplayer 房間與您在瀏覽器中即時對戰！

> **提示**：開始前請確認上方選單 **執行階段 (Runtime) → 變更執行階段類型 → T4 / L4 / A100 GPU**。
"""
        )
    )

    # Cell 2: Hardware Check & Google Drive Mount
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 1. 檢查 GPU 並掛載 Google Drive（自動保存模型防斷線）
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
    print("WARNING: 未偵測到 GPU！請切換 Runtime -> Change runtime type -> GPU 以獲得 15x 加速。")
    RECOMMENDED_PRESET, RECOMMENDED_ENVS, RECOMMENDED_EPS = "tiny", 12, 24

print(f"推薦配置 -> preset={RECOMMENDED_PRESET}, parallel_envs={RECOMMENDED_ENVS}, episodes/iter={RECOMMENDED_EPS}")

MOUNT_DRIVE = True #@param {type:"boolean"}
DRIVE_ROOT = "/content/drive/MyDrive/vanguard_ai_runs" #@param {type:"string"}

if IN_COLAB and MOUNT_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs(DRIVE_ROOT, exist_ok=True)
    print(f"Google Drive 已掛載！Checkpoint 保存位置：{DRIVE_ROOT}")
else:
    DRIVE_ROOT = "./checkpoints/colab_run"
    os.makedirs(DRIVE_ROOT, exist_ok=True)
    print(f"使用本地保存目錄：{DRIVE_ROOT}")
"""
        )
    )

    # Cell 3: Install / Update vanguard-ai
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 2. 安裝／更新最新版 `vanguard-ai`（含 Impauldio DZ-SS23 與 FanGuard 橋接）
import importlib, importlib.util, os, subprocess, sys, zipfile

REPO_URL = "https://github.com/wongsaiwing/vanguard-ai.git" #@param {type:"string"}
ZIP_PATH_IN_DRIVE = "/content/drive/MyDrive/vanguard-ai.zip" #@param {type:"string"}

pkg_dir = None
if os.path.exists("pyproject.toml") and os.path.isdir("vanguard_ai"):
    pkg_dir = os.path.abspath(".")
    print(f"使用當前目錄：{pkg_dir}")
elif REPO_URL.strip():
    pkg_dir = os.path.abspath("vanguard-ai")
    if not os.path.exists(pkg_dir):
        subprocess.check_call(["git", "clone", REPO_URL.strip(), pkg_dir])
    else:
        subprocess.check_call(["git", "-C", pkg_dir, "fetch", "--all", "-q"])
        subprocess.check_call(["git", "-C", pkg_dir, "reset", "--hard", "origin/main", "-q"])
elif os.path.exists(ZIP_PATH_IN_DRIVE):
    with zipfile.ZipFile(ZIP_PATH_IN_DRIVE, "r") as zf:
        zf.extractall("/content/vanguard-ai-src")
    pkg_dir = "/content/vanguard-ai-src"
    if os.path.exists(os.path.join(pkg_dir, "vanguard-ai", "pyproject.toml")):
        pkg_dir = os.path.join(pkg_dir, "vanguard-ai")
    pkg_dir = os.path.abspath(pkg_dir)

if pkg_dir is not None:
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)
    if importlib.util.find_spec("pip") is not None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", pkg_dir])
importlib.invalidate_caches()

import vanguard_ai
from vanguard_ai.engine import DEFAULT_DECKS, DECK_NAMES, DEFAULT_REGISTRY, validate_deck
for dname, dspec in DEFAULT_DECKS.items():
    validate_deck(dspec, DEFAULT_REGISTRY)
print(f"vanguard-ai v{vanguard_ai.__version__} 就緒！卡牌庫：{len(DEFAULT_REGISTRY)} 張 | 卡組：{DECK_NAMES}")
assert "impauldio" in DEFAULT_DECKS, "未偵測到 impauldio 卡組，請重新執行此格更新！"
"""
        )
    )

    # Cell 4: Engine Speed Benchmark (Impauldio focused!)
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 3. Impauldio 引擎速度與規則驗證測試
import random, time
from vanguard_ai.engine import VanguardEngine, DECK_NAMES
from vanguard_ai.agents import HeuristicProAgent, RandomAgent

eng = VanguardEngine()
pro, rnd = HeuristicProAgent(), RandomAgent()
rng = random.Random(42)

t0 = time.perf_counter()
wins, steps, divine_cnt = 0, 0, 0
for i in range(40):
    opp_deck = DECK_NAMES[i % len(DECK_NAMES)]
    st = eng.new_game("impauldio", opp_deck, rng=rng, first_player=i % 2)
    while not st.is_terminal:
        a = pro.select_action(eng, st, rng) if st.decision_player == 0 else rnd.select_action(eng, st, rng)
        eng.step(st, a, rng)
        steps += 1
    wins += int(st.winner == 0)
    divine_cnt += int(st.players[0].divine_skill_used)
dt = time.perf_counter() - t0
print(f"Impauldio ProHeuristic vs Random: {wins}/40 ({wins/40:.1%}) | Divine Skill 發動: {divine_cnt}/40")
print(f"紙上模擬速度：{steps/dt:,.0f} steps/sec ({40/dt:.1f} games/sec)")
"""
        )
    )

    # Cell 5: Specialist Impauldio Training Configuration
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 4. 設定 Impauldio 專精訓練參數
from vanguard_ai.training import TrainConfig, VanguardTrainer

RUN_NAME = "impauldio_specialist_v1" #@param {type:"string"}
FOCUS_DECK = "impauldio" #@param ["impauldio", "all"]
MODEL_PRESET = "auto" #@param ["auto", "tiny", "small", "base", "large"]
BC_WARMSTART_GAMES = 450 #@param {type:"integer"}
BC_EPOCHS = 10 #@param {type:"integer"}
TOTAL_RL_ITERATIONS = 400 #@param {type:"integer"}
PARALLEL_ENVS = 0 #@param {type:"integer"}
EPISODES_PER_ITER = 0 #@param {type:"integer"}
EVAL_INTERVAL = 15 #@param {type:"integer"}
EVAL_GAMES = 40 #@param {type:"integer"}
RESUME_IF_EXISTS = True #@param {type:"boolean"}

preset = RECOMMENDED_PRESET if MODEL_PRESET == "auto" else MODEL_PRESET
n_envs = RECOMMENDED_ENVS if PARALLEL_ENVS <= 0 else PARALLEL_ENVS
eps_iter = RECOMMENDED_EPS if EPISODES_PER_ITER <= 0 else EPISODES_PER_ITER
focus = None if FOCUS_DECK == "all" else FOCUS_DECK

ckpt_path = os.path.join(DRIVE_ROOT, RUN_NAME)

cfg = TrainConfig(
    model_preset=preset,
    focus_deck=focus,
    bc_games=BC_WARMSTART_GAMES,
    bc_epochs=BC_EPOCHS,
    bc_batch_size=512 if torch.cuda.is_available() else 256,
    total_iterations=TOTAL_RL_ITERATIONS,
    num_parallel_envs=n_envs,
    episodes_per_iter=eps_iter,
    minibatch_size=512 if torch.cuda.is_available() else 256,
    self_play_ratio=0.45 if focus else 0.50,
    heuristic_ratio=0.25 if focus else 0.15,
    eval_interval=EVAL_INTERVAL,
    eval_games=EVAL_GAMES,
    snapshot_interval=max(10, EVAL_INTERVAL),
    checkpoint_dir=ckpt_path,
    use_amp=torch.cuda.is_available(),
)
print(f"專精卡組：{focus or '全部 5 套'} | 模型規模：{preset} | 儲存路徑：{ckpt_path}")
print("完整配置：", cfg.to_dict())
"""
        )
    )

    # Cell 6: Launch Training
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 5. 開始訓練（Stage 1: BC 暖機 → Stage 2: R-NaD + PPO + PFSP 自博弈強化）
trainer = VanguardTrainer(cfg)
history = trainer.train(resume=RESUME_IF_EXISTS, verbose=True)
print(f"\\n已完成第 {trainer.iteration} 輪！對 ProHeuristic 最佳勝率：{trainer.best_vs_heuristic:.1%}")
print(f"最佳模型已保存至：{os.path.join(ckpt_path, 'best_model.pt')}")
"""
        )
    )

    # Cell 7: Live Learning Curves Dashboard
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 6. 繪製訓練儀表板（勝率、Elo、Oracle Critic、對手手牌 Belief、R-NaD KL）
import json
import matplotlib.pyplot as plt

metrics_file = os.path.join(ckpt_path, "metrics.json")
hist = json.loads(open(metrics_file).read()) if os.path.exists(metrics_file) else history

eval_rows = [r for r in hist if "vs_pro_wr" in r]
rl_rows = [r for r in hist if r.get("stage") == "rl_rnad_ppo"]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle(f"Impauldio Specialist AI Training Dashboard ({RUN_NAME})", fontsize=14, fontweight="bold")

ax = axes[0, 0]
if eval_rows:
    xs = [r["iteration"] for r in eval_rows]
    wr_pro = [r["vs_pro_wr"] * 100 for r in eval_rows]
    ci_lo = [r.get("vs_pro_ci_lo", r["vs_pro_wr"]) * 100 for r in eval_rows]
    ci_hi = [r.get("vs_pro_ci_hi", r["vs_pro_wr"]) * 100 for r in eval_rows]
    wr_rnd = [r["vs_rnd_wr"] * 100 for r in eval_rows]
    ax.plot(xs, wr_pro, "o-", label="Impauldio AI vs ProHeuristic (%)", linewidth=2)
    ax.fill_between(xs, ci_lo, ci_hi, alpha=0.2)
    ax.plot(xs, wr_rnd, "s--", label="vs Random (%)", alpha=0.8)
    ax.axhline(50, color="gray", linestyle=":", label="50% Parity")
ax.set_title("Evaluation Win Rate")
ax.set_xlabel("RL Iteration")
ax.set_ylabel("Win Rate (%)")
ax.set_ylim(0, 105)
ax.legend()
ax.grid(alpha=0.3)

ax = axes[0, 1]
if eval_rows:
    xs = [r["iteration"] for r in eval_rows]
    elos = [r["est_elo"] for r in eval_rows]
    ax.plot(xs, elos, "o-", color="#2ca02c", linewidth=2, label="Impauldio AI Est. Elo")
    ax.axhline(1400, color="#d62728", linestyle="--", label="ProHeuristic Anchor (1400)")
    ax.axhline(1600, color="#9467bd", linestyle=":", label="Master Target (1600+)")
ax.set_title("Estimated Elo Rating")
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

    # Cell 8: Impauldio Matchup & Belief-ISMCTS Evaluation
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 7. Stage 3：Impauldio 對戰主流全勝率表 + Belief-ISMCTS 強化測試
from vanguard_ai.agents import BeliefISMCTSAgent, HeuristicProAgent, NeuralAgent
from vanguard_ai.engine import DECK_NAMES
from vanguard_ai.training import evaluate_match, load_trained_model

best_ckpt = os.path.join(ckpt_path, "best_model.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
best_model, meta = load_trained_model(best_ckpt, device=device)
print(f"已載入 best_model.pt（Iter {meta.get('iteration')}, 最佳 vs Pro: {meta.get('best_vs_heuristic', 0):.1%}, Elo: {meta.get('learner_elo', 0):.0f}）")

GAMES_PER_MATCHUP = 12 #@param {type:"integer"}
ISMCTS_DETS = 4 #@param {type:"integer"}
ISMCTS_SIMS = 16 #@param {type:"integer"}

neural_ai = NeuralAgent(best_model, device=device, temperature=0.0, name="Impauldio_Neural")
ismcts_ai = BeliefISMCTSAgent(
    best_model, device=device,
    num_determinizations=ISMCTS_DETS, sims_per_det=ISMCTS_SIMS,
    name=f"Impauldio_ISMCTS({ISMCTS_DETS}x{ISMCTS_SIMS})",
)
pro = HeuristicProAgent("ProHeuristic")

print("\\n=== Impauldio NeuralPolicy 對各主流卡組勝率（先後手配對） ===")
for opp_d in DECK_NAMES:
    res = evaluate_match(neural_ai, pro, num_games=GAMES_PER_MATCHUP, deck_pool=[opp_d], focus_deck_a="impauldio", seed=3000)
    print(f"  Impauldio vs {opp_d:14s}: {res.wins_a:2d}-{res.wins_b:2d}-{res.draws} ({res.winrate_a:5.1%}, 95% CI [{res.ci95_low:.0%}, {res.ci95_high:.0%}])")

print("\\n=== 加入 Belief-ISMCTS 搜尋後（對 ProHeuristic 全對局） ===")
res_mcts = evaluate_match(ismcts_ai, pro, num_games=min(20, GAMES_PER_MATCHUP * 2), focus_deck_a="impauldio", seed=4000)
print(f"  {ismcts_ai.name} vs ProHeuristic: {res_mcts.wins_a}-{res_mcts.wins_b}-{res_mcts.draws} ({res_mcts.winrate_a:.1%}, Est Elo: {1400 + res_mcts.elo_diff:.0f})")
"""
        )
    )

    # Cell 9: LIVE GAMEPLAY ON https://fanguard-d.pages.dev/ (NO TEXT CLI!)
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 8. 直接在 https://fanguard-d.pages.dev/ 與訓練好的 Impauldio AI 真人 1v1 對戰！
LAUNCH_FANGUARD_BOT = False #@param {type:"boolean"}
FANGUARD_MODE = "join_room" #@param ["create_room", "join_room", "solo_demo"]
ROOM_NAME = "Impauldio-AI" #@param {type:"string"}
JOIN_ROOM_SEARCH = "FG_AI" #@param {type:"string"}
ROOM_PASSWORD = "vgai" #@param {type:"string"}
USE_ISMCTS_IN_LIVE_GAME = True #@param {type:"boolean"}
LIVE_MCTS_DETS = 4 #@param {type:"integer"}
LIVE_MCTS_SIMS = 24 #@param {type:"integer"}

if LAUNCH_FANGUARD_BOT:
    import shutil, subprocess, sys
    # 1. 安裝 Playwright 與無頭 Chromium（只需首次約 20 秒）
    try:
        import playwright
    except ImportError:
        print("正在安裝 Playwright 與 Chromium 瀏覽器（首次約 20 秒）...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "playwright"])
        subprocess.check_call([sys.executable, "-m", "playwright", "install", "chromium"])
        subprocess.call([sys.executable, "-m", "playwright", "install-deps", "chromium"])

    from vanguard_ai.fanguard.playwright_bot import FanGuardPlaywrightBot, load_agent_from_args
    from vanguard_ai.fanguard.card_map import IMPAULDIO_FANGUARD_DECK_PATH

    best_ckpt = os.path.join(ckpt_path, "best_model.pt")
    agent = load_agent_from_args(
        checkpoint=best_ckpt if os.path.exists(best_ckpt) else None,
        mcts_sims=LIVE_MCTS_SIMS if USE_ISMCTS_IN_LIVE_GAME else 0,
        mcts_dets=LIVE_MCTS_DETS,
    )
    bot = FanGuardPlaywrightBot(
        agent=agent,
        deck_json_path=IMPAULDIO_FANGUARD_DECK_PATH,
        headed=False,
        step_delay_ms=420,
        verbose=True,
    )

    pw = ROOM_PASSWORD.strip() or None
    if FANGUARD_MODE == "create_room":
        print("正在啟動 FanGuard 房間！等下方顯示房間名稱後，請用您的瀏覽器打開 https://fanguard-d.pages.dev/ -> Multiplayer 搜尋房名並點擊 Join！")
        bot.launch_and_play(mode="multi", create_room=True, room_name=ROOM_NAME, room_password=pw, room_visibility="private" if pw else "public")
    elif FANGUARD_MODE == "join_room":
        assert JOIN_ROOM_SEARCH.strip(), "請先在上方填入您於 fanguard-d.pages.dev 建立的房間名稱或房主名稱（JOIN_ROOM_SEARCH）！"
        bot.launch_and_play(mode="multi", create_room=False, join_room=JOIN_ROOM_SEARCH.strip(), room_password=pw)
    else:
        bot.launch_and_play(mode="solo", max_steps=300)
else:
    print("將上方 LAUNCH_FANGUARD_BOT 勾選為 True 後再執行此格，即可直接在 https://fanguard-d.pages.dev/ 與您的 Impauldio AI 真人對戰！")
    print("您也可以下載卡組 JSON（decks/impauldio_fanguard.json）直接匯入 fanguard-d.pages.dev 的 Deck Builder。")
"""
        )
    )

    # Cell 10: Local Play & HUD Instructions
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 兩種在 `https://fanguard-d.pages.dev/` 遊玩的方式

### 方式 A：直接由 Colab 託管 AI（免安裝本機 Python！）
1. 執行上方 **Cell 1 ~ 5** 訓練您的 Impauldio 專精模型（會自動保存 `best_model.pt` 至 Google Drive）。
2. 在 **Cell 8** 勾選 `LAUNCH_FANGUARD_BOT = True` 並選擇 `create_room`（或填寫您在 FanGuard 建立的房名 `JOIN_ROOM_SEARCH` 改選 `join_room`）。
3. 在您自己的電腦／手機瀏覽器開啟 **[https://fanguard-d.pages.dev/](https://fanguard-d.pages.dev/)** → 點擊 **Multiplayer** → 搜尋房名並按 **Join**，選好您自己的卡組後按 Ready，即可在完整圖形介面中與您的 **Impauldio AI** 進行 1v1 實戰！

### 方式 B：下載 `best_model.pt` 在自己電腦上執行（支援本機開窗自動對戰 + 瀏覽器即時勝率 HUD）
```bash
git clone https://github.com/wongsaiwing/vanguard-ai.git
cd vanguard-ai
pip install -e ".[fanguard]"
playwright install chromium

# 1) 本機自動開窗連上 FanGuard Multiplayer 與你對戰（可選 --mcts-sims 32 啟用深度思考！）
vanguard-fanguard --checkpoint best_model.pt --mode multi --create-room --headed --mcts-sims 24

# 2) 或啟動本地 AI 推論伺服器 + 在 Chrome 安裝 vanguard_ai/fanguard/fanguard_ai_hud.user.js
#    即可在您自己的瀏覽器內顯示即時勝率、對手手牌推測與一鍵自動代打！
vanguard-fanguard-server --checkpoint best_model.pt --mcts-sims 16
```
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
