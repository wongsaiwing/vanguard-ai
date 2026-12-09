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
            """# Cardfight!! Vanguard — Impauldio 極速專精 AI 訓練 & Cardfight Connect (Windows) 實戰系統

在 Google Colab GPU (**T4 / L4 / A100**) 上以**極速專精模式（`fast` 52 萬參數，訓練提速 3 倍、Windows CPU 單次推論 < 3 ms！）**完成您的 54 張實戰卡組 **Brandt Gate《Destined One of Exceedance, Impauldio》(DZ-SS23)** 訓練，訓練完畢一鍵匯出僅 **~1.2 MB** 的 **`best_model_fast.pt`**，直接丟到您 Windows 電腦搭配 **`Cardfight Connect.exe` (v1.40)** 啟動混合自動＋側邊 AI 實戰！

### 核心架構與提速亮點
- **3 倍極速專精模型（`preset = "fast"` + `focus_deck = "impauldio"`）**：
  - 專精單一副牌不需要臃腫大網：`fast`（~520K 參數）在 Colab T4 上只需約 **20～35 分鐘**就能訓練出強悍的 `Impauldio` 策略！
  - **批次鎖步 Belief-ISMCTS + CPU INT8 動態量化 + 120ms 即時預算上限**：每個實戰步驟平均僅 **2～120 ms**（原本需 2～4 秒，提速 10 倍以上！）。
- **Windows `Cardfight Connect.exe` 混合自動＋即時側邊 AI 面板 (`vanguard-cfc`)**：
  - **🟢 混合自動模式**：自動透過視覺辨識 CFC 本機卡圖與鍵鼠捷徑操作（拖曳 Ride/Call、`G` 鍵防禦、`Space` 標記攻擊、`→` 切換階段），遇複雜手動技能（看頂 5／拉墓地進 AutoMOD Gauge／手動 `+5k`）自動暫停並列清單，**按 `F12` 隨時 0.1 秒緊急接管滑鼠**！
  - **🔵 單步模式 (`F9`) / 🟡 純教練模式**：可自由切換逐手執行或純觀戰（即時勝率條、對手手牌 PG/盾值推測、防禦試算器、`.cfcr` 戰報解析）。
  - **同時保留 FanGuard 網頁版支援**（可選）。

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
        RECOMMENDED_PRESET, RECOMMENDED_ENVS, RECOMMENDED_EPS = "small", 64, 96
    elif vram_gb >= 14:
        RECOMMENDED_PRESET, RECOMMENDED_ENVS, RECOMMENDED_EPS = "fast", 48, 64
    else:
        RECOMMENDED_PRESET, RECOMMENDED_ENVS, RECOMMENDED_EPS = "fast", 32, 48
else:
    print("WARNING: 未偵測到 GPU！請切換 Runtime -> Change runtime type -> GPU 以獲得 15x 加速。")
    RECOMMENDED_PRESET, RECOMMENDED_ENVS, RECOMMENDED_EPS = "tiny", 12, 24

print(f"極速專精推薦配置 -> preset={RECOMMENDED_PRESET}, parallel_envs={RECOMMENDED_ENVS}, episodes/iter={RECOMMENDED_EPS}")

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
            """#@title 2. 安裝／更新最新版 `vanguard-ai`（含極速模型與 Cardfight Connect 橋接）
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

    # Cell 5: Fast Specialist Impauldio Training Configuration
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 4. 設定 Impauldio 極速專精訓練參數（預設 `fast` 提速 3 倍！）
from vanguard_ai.training import TrainConfig, VanguardTrainer

RUN_NAME = "impauldio_fast_v1" #@param {type:"string"}
FOCUS_DECK = "impauldio" #@param ["impauldio", "all"]
MODEL_PRESET = "fast" #@param ["fast", "auto", "tiny", "small", "base", "large"]
BC_WARMSTART_GAMES = 300 #@param {type:"integer"}
BC_EPOCHS = 8 #@param {type:"integer"}
TOTAL_RL_ITERATIONS = 250 #@param {type:"integer"}
PARALLEL_ENVS = 0 #@param {type:"integer"}
EPISODES_PER_ITER = 0 #@param {type:"integer"}
EVAL_INTERVAL = 15 #@param {type:"integer"}
EVAL_GAMES = 32 #@param {type:"integer"}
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
    ppo_epochs=3,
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
fig.suptitle(f"Impauldio Fast Specialist Training Dashboard ({RUN_NAME})", fontsize=14, fontweight="bold")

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

    # Cell 8: Impauldio Matchup & Batched Belief-ISMCTS Evaluation
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 7. Stage 3：Impauldio 對戰主流全勝率表 + 批次極速 Belief-ISMCTS 測試
from vanguard_ai.agents import BeliefISMCTSAgent, HeuristicProAgent, NeuralAgent
from vanguard_ai.engine import DECK_NAMES
from vanguard_ai.training import evaluate_match, load_trained_model

best_ckpt = os.path.join(ckpt_path, "best_model.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
best_model, meta = load_trained_model(best_ckpt, device=device)
print(f"已載入 best_model.pt（Iter {meta.get('iteration')}, 最佳 vs Pro: {meta.get('best_vs_heuristic', 0):.1%}, Elo: {meta.get('learner_elo', 0):.0f}）")

GAMES_PER_MATCHUP = 12 #@param {type:"integer"}
ISMCTS_DETS = 4 #@param {type:"integer"}
ISMCTS_SIMS = 12 #@param {type:"integer"}

neural_ai = NeuralAgent(best_model, device=device, temperature=0.0, name="Impauldio_FastNeural")
ismcts_ai = BeliefISMCTSAgent(
    best_model, device=device,
    num_determinizations=ISMCTS_DETS, sims_per_det=ISMCTS_SIMS,
    time_budget_ms=120.0,
    name=f"Impauldio_FastISMCTS({ISMCTS_DETS}x{ISMCTS_SIMS},120ms)",
)
pro = HeuristicProAgent("ProHeuristic")

print("\\n=== Impauldio FastNeural 對各主流卡組勝率（先後手配對） ===")
for opp_d in DECK_NAMES:
    res = evaluate_match(neural_ai, pro, num_games=GAMES_PER_MATCHUP, deck_pool=[opp_d], focus_deck_a="impauldio", seed=3000)
    print(f"  Impauldio vs {opp_d:14s}: {res.wins_a:2d}-{res.wins_b:2d}-{res.draws} ({res.winrate_a:5.1%}, 95% CI [{res.ci95_low:.0%}, {res.ci95_high:.0%}])")

print("\\n=== 加入 120ms 批次 Belief-ISMCTS 搜尋後（對 ProHeuristic 全對局） ===")
res_mcts = evaluate_match(ismcts_ai, pro, num_games=min(20, GAMES_PER_MATCHUP * 2), focus_deck_a="impauldio", seed=4000)
print(f"  {ismcts_ai.name} vs ProHeuristic: {res_mcts.wins_a}-{res_mcts.wins_b}-{res_mcts.draws} ({res_mcts.winrate_a:.1%}, Est Elo: {1400 + res_mcts.elo_diff:.0f})")
"""
        )
    )

    # Cell 9: Export Compact FP16 Fast Model for Windows Cardfight Connect!
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 8. 匯出超輕量極速 Windows 模型 (`best_model_fast.pt`, ~1 MB) 給 Cardfight Connect 使用！
AUTO_DOWNLOAD_TO_PC = True #@param {type:"boolean"}

from vanguard_ai.models.fast_export import export_compact_fp16_checkpoint
from vanguard_ai.cfconnect.bridge import CFCBridge, load_fast_cfc_agent

best_ckpt = os.path.join(ckpt_path, "best_model.pt")
fast_ckpt = os.path.join(ckpt_path, "best_model_fast.pt")

if os.path.exists(best_ckpt):
    info = export_compact_fp16_checkpoint(best_ckpt, fast_ckpt)
    print(f"✅ 已匯出極速 Windows 推論模型：{fast_ckpt}")
    print(f"   檔案大小：{info['src_mb']:.2f} MB → {info['dst_mb']:.2f} MB（縮小 {info['compression_ratio']:.1f}x！）")

    # 實測 CPU INT8 + 120ms 批次 ISMCTS 真實延遲
    fast_agent, tag = load_fast_cfc_agent(fast_ckpt, mcts_sims=8, mcts_dets=4, time_budget_ms=120.0, device="cpu")
    cfc_bridge = CFCBridge(agent=fast_agent, deck_name="impauldio")
    lats = []
    for _ in range(10):
        rec = cfc_bridge.recommend()
        lats.append(rec.latency_ms)
        cfc_bridge.apply_action(rec.action_id)
    print(f"⚡ 模擬 Windows CPU 實戰延遲 ({tag})：平均 {sum(lats)/len(lats):.1f} ms / 步（最慢 {max(lats):.1f} ms）")

    if AUTO_DOWNLOAD_TO_PC and IN_COLAB:
        from google.colab import files
        files.download(fast_ckpt)
else:
    print("尚未找到 best_model.pt，請先執行 Cell 5 完成訓練！")
"""
        )
    )

    # Cell 10: Windows Cardfight Connect Quick Start Instructions
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 在 Windows PC 上搭配 `Cardfight Connect.exe` 實戰（30 秒啟動！）

因為 **Cardfight Connect v1.40** 是原生 Unity 6.3 桌面手動模擬器（無網頁版），請在您安裝 `Cardfight Connect.exe` 的 **Windows 電腦**上執行以下一次安裝，之後每次雙擊就能跟剛下載的 `best_model_fast.pt` 開打：

### 步驟 1：一次性安裝（Windows PowerShell / 命令提示字元）
```powershell
git clone https://github.com/wongsaiwing/vanguard-ai.git
cd vanguard-ai
pip install -e ".[cfc]"
```
將上方 **Cell 8** 下載的 **`best_model_fast.pt`** 放到 `vanguard-ai` 資料夾內！

### 步驟 2：兩種 Windows `Cardfight Connect.exe` 實戰模式

#### 模式 A（您想要的獨立 AI 主機模式！）：AI 在獨立電腦／Windows VM 開房，您從自己的電腦或手機進房線上 1v1！
1. 在「**AI 專用電腦**」（第二台電腦、筆電、您電腦裡的 VirtualBox / Hyper-V Windows 虛擬機，或 Windows 雲端主機）安裝 `pip install -e ".[cfc-host]"` 並放入 **`best_model_fast.pt`**。
2. 在 AI 電腦上打開 **`Cardfight Connect.exe`**、選好 54 張 `Impauldio` 卡組並建立線上多人房（例如房號 `FG_AI`）。
3. 在 AI 電腦雙擊 `vanguard-ai\\scripts\\launch_cfc_ai_pc.bat`（或執行 `vanguard-cfc-host --checkpoint best_model_fast.pt --mcts-sims 8 --budget-ms 120`）。
4. **您自己在主電腦或 Android 手機開 `Cardfight Connect` 加入房間！** 因為 CFC 是手動模擬器，您在 CFC 聊天室用標準簡寫溝通（攻擊打 `28k` / `38k c2`，防禦打 `ng` / `pg` / `g 30k`，結束回合打 `end`），AI 會自動操作它的 CFC 視窗並在聊天室回報每一手技能與攻擊數值！

#### 模式 B（單機混合側邊面板）：同一台電腦邊玩邊測試／校準
1. 開啟 **`Cardfight Connect.exe`**（建議視窗化 `1280×720` 或 `1600×900`）。
2. 直接雙擊 `vanguard-ai\\scripts\\launch_cfc_windows.bat`（首次先點擊 **「📐 6點校準」**，20 秒完成並永久記憶！）。

### 步驟 3：實戰快捷鍵
- **🟢 混合自動模式**：自動執行拖曳 Ride／Call、`G` 鍵防禦、`Space` 標記攻擊、`→` 切換階段；遇到複雜手動技能（看牌頂 5 張／從墓地拉卡進 AutoMOD Gauge／手動 `+5k`）會自動暫停並列出步驟清單，完成後按 **「✓ 手動完成繼續」**！
- **`F9`**：單步執行 AI 推薦的 1 個操作。
- **`F12`**：**0.1 秒緊急暫停／接管滑鼠**（或直接把滑鼠甩到螢幕左上角即可立刻停止自動操作）。
- **🛡️ 算最優防禦**：對手攻擊時輸入對方攻擊力與 Crit，AI 會在 **< 120 ms** 內算出最省盾防禦組合（含 `Nebula Invoke` 20k 盾、`Fluctuate Buster Barrage` 與 `Elementaria Sanctitude`）！

*(備註：本專案同時保留 `vanguard-fanguard` 支援，若想在 `https://fanguard-d.pages.dev/` 進行全自動網頁 1v1 也可隨時使用！)*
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
