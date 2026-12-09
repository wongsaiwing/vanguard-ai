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
            """# Cardfight!! Vanguard — Impauldio 極速專精 AI（100% 雲端 Colab 訓練 ＋ FanGuard 秒速線上 1v1！）

**您自己的電腦／手機完全不用安裝 Python！** 全部在 Google Colab GPU (**T4 / L4 / A100**) 上完成：
1. **3 倍極速紙上專精訓練**（`fast` 60 萬參數 + `focus_deck = "impauldio"`，精確還原您 54 張 `DZ-SS23` 卡組，Colab T4 約 **20～35 分鐘**即可訓練完成！）。
2. **直接在 Colab Cell 8 啟動雲端 AI 連線 [https://fanguard-d.pages.dev/](https://fanguard-d.pages.dev/)**：
   - 搭載全新 **4.3 ms 極速推論 + 120 ms 批次鎖步 Belief-ISMCTS**（比舊版快 10 倍！）。
   - 自動匯入 54 張 `Impauldio` 卡組、自動加入您的私房（預設 `FG_AI` / 密碼 `vgai`）或開新房、自動按 Ready、自動猜拳、**0.26 秒一手**全自動規則結算與您真人 1v1 對戰！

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
            """#@title 2. 安裝／更新最新版 `vanguard-ai`（含 4.3ms 極速模型與 FanGuard 雲端 1v1 機器人）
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

    # Cell 8: Impauldio Matchup, Batched Belief-ISMCTS Eval & Compact FP16 Export
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 7. Stage 3：Impauldio 對戰主流全勝率表 ＋ 自動匯出極速 `best_model_fast.pt`
from vanguard_ai.agents import BeliefISMCTSAgent, HeuristicProAgent, NeuralAgent
from vanguard_ai.engine import DECK_NAMES
from vanguard_ai.models.fast_export import export_compact_fp16_checkpoint
from vanguard_ai.training import evaluate_match, load_trained_model

best_ckpt = os.path.join(ckpt_path, "best_model.pt")
fast_ckpt = os.path.join(ckpt_path, "best_model_fast.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
best_model, meta = load_trained_model(best_ckpt, device=device)
info = export_compact_fp16_checkpoint(best_ckpt, fast_ckpt)
print(f"已載入 best_model.pt（Iter {meta.get('iteration')}, 最佳 vs Pro: {meta.get('best_vs_heuristic', 0):.1%}, Elo: {meta.get('learner_elo', 0):.0f}）")
print(f"已同步匯出極速模型：{fast_ckpt} ({info['src_mb']:.2f} MB -> {info['dst_mb']:.2f} MB)")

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

    # Cell 9: 100% CLOUD LIVE GAMEPLAY ON https://fanguard-d.pages.dev/ (ZERO LOCAL PC INSTALL!)
    cells.append(
        nbf.v4.new_code_cell(
            """#@title 8. 直接從 Colab 雲端啟動極速 Impauldio AI 連上 FanGuard 與您 1v1！（免本機安裝 Python！）
LAUNCH_FANGUARD_BOT = False #@param {type:"boolean"}
FANGUARD_MODE = "join_room" #@param ["join_room", "create_room", "solo_demo"]
JOIN_ROOM_SEARCH = "FG_AI" #@param {type:"string"}
ROOM_NAME = "Impauldio-AI" #@param {type:"string"}
ROOM_PASSWORD = "vgai" #@param {type:"string"}
AI_THINK_MODE = "fast_ismcts" #@param ["fast_ismcts", "instant_policy", "deep_ismcts"]
USE_CHECKPOINT = "auto" #@param ["auto", "none"] {allow-input: true}
CLICK_DELAY_MS = 260 #@param {type:"integer"}

if LAUNCH_FANGUARD_BOT:
    import glob, importlib.util, os, subprocess, sys
    from pathlib import Path

    # 1. 安裝 Playwright 與無頭 Chromium（每個 Colab 階段只需首次約 20 秒；中斷後重跑也能續裝）
    pw_marker = Path("/tmp/.pw_chromium_ready")
    if importlib.util.find_spec("playwright") is None or not pw_marker.exists():
        print("正在安裝 Playwright 與無頭 Chromium 瀏覽器（首次約 20 秒）...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "playwright"])
        subprocess.check_call([sys.executable, "-m", "playwright", "install", "chromium"])
        subprocess.call([sys.executable, "-m", "playwright", "install-deps", "chromium"])
        pw_marker.write_text("ok", encoding="utf-8")

    # 2. 自動尋找您 Google Drive 中最新的已訓練模型（即使直接從第 1、2 格跳過來也能正常執行！）
    drive_root = globals().get("DRIVE_ROOT") or ("/content/drive/MyDrive/vanguard_ai_runs" if os.path.exists("/content/drive/MyDrive") else "./checkpoints/colab_run")
    ckpt_dir = globals().get("ckpt_path") or os.path.join(drive_root, "impauldio_fast_v1")

    chosen_ckpt = None
    mode_ckpt = (USE_CHECKPOINT or "auto").strip()
    if mode_ckpt.lower() == "none":
        chosen_ckpt = None
    elif mode_ckpt.lower() != "auto":
        assert os.path.exists(mode_ckpt), f"找不到指定模型檔案：{mode_ckpt}"
        chosen_ckpt = mode_ckpt
    else:
        for cand in [
            os.path.join(ckpt_dir, "best_model_fast.pt"),
            os.path.join(ckpt_dir, "best_model.pt"),
        ]:
            if os.path.exists(cand):
                chosen_ckpt = cand
                break
        if chosen_ckpt is None and os.path.isdir(drive_root):
            cands = glob.glob(os.path.join(drive_root, "*", "best_model_fast.pt")) + glob.glob(
                os.path.join(drive_root, "*", "best_model.pt")
            )
            if cands:
                chosen_ckpt = max(cands, key=os.path.getmtime)

    if chosen_ckpt:
        print(f"自動偵測到已訓練模型：{chosen_ckpt}", flush=True)
    else:
        print("尚未找到已訓練模型，將直接使用內建 Impauldio ProHeuristic 專家邏輯即時開打！", flush=True)

    if AI_THINK_MODE == "instant_policy":
        sims, dets, budget = 0, 1, 50.0     # <5 ms 秒出！
    elif AI_THINK_MODE == "deep_ismcts":
        sims, dets, budget = 16, 4, 300.0   # 深度比賽思考 (~300 ms)
    else:
        sims, dets, budget = 8, 4, 120.0    # 極速批次 ISMCTS (~105 ms)

    # 3. 以獨立子行程串流啟動（完全避開 Colab asyncio 衝突，按停止鈕也能乾淨結束 Chromium！）
    cmd = [
        sys.executable, "-u", "-m", "vanguard_ai.fanguard.playwright_bot",
        "--mcts-sims", str(sims),
        "--mcts-dets", str(dets),
        "--budget-ms", str(budget),
        "--delay-ms", str(CLICK_DELAY_MS),
    ]
    if chosen_ckpt:
        cmd.extend(["--checkpoint", chosen_ckpt])

    pw = ROOM_PASSWORD.strip()
    if FANGUARD_MODE == "create_room":
        cmd.extend([
            "--mode", "multi",
            "--create-room",
            "--room-name", ROOM_NAME.strip() or "Impauldio-AI",
            "--visibility", "private" if pw else "public",
        ])
        if pw:
            cmd.extend(["--password", pw])
        print(f"正在由 Colab 雲端建立 FanGuard 房間「{ROOM_NAME}」...", flush=True)
        print("請用您自己的電腦或手機瀏覽器開啟 https://fanguard-d.pages.dev/ -> Multiplayer 搜尋房名按 Join！", flush=True)
    elif FANGUARD_MODE == "join_room":
        assert JOIN_ROOM_SEARCH.strip(), "請先填入您於 fanguard-d.pages.dev 開好的房名（JOIN_ROOM_SEARCH）！"
        cmd.extend(["--mode", "multi", "--join-room", JOIN_ROOM_SEARCH.strip()])
        if pw:
            cmd.extend(["--password", pw])
        print(f"正在由 Colab 雲端加入您的房間「{JOIN_ROOM_SEARCH}」（密碼：{'有' if pw else '無'}）...", flush=True)
    else:
        cmd.extend(["--mode", "solo", "--max-steps", "300"])

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    repo_root = globals().get("pkg_dir")
    if repo_root:
        env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
        if rc != 0:
            print(f"[FanGuard-AI] 行程結束（代碼 {rc}）", flush=True)
    except KeyboardInterrupt:
        print("\\n[FanGuard-AI] 收到停止訊號，正在關閉雲端瀏覽器...", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except Exception:
            proc.kill()
        print("[FanGuard-AI] 已乾淨結束。", flush=True)
else:
    print("將上方 LAUNCH_FANGUARD_BOT 勾選為 True 後再執行此格，Colab 就會直接連上 https://fanguard-d.pages.dev/ 與您秒速 1v1！")
    print("（您自己的電腦完全不用安裝任何 Python 套件！）")
"""
        )
    )

    # Cell 10: Zero-PC-Install Cloud Guide
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 零本機安裝！3 步驟用 Google Colab ＋ FanGuard 秒速 1v1

您自己的電腦或手機 **完全不需要安裝 Python**，所有運算全部在 Google Colab 雲端執行：

1. **訓練極速專精模型（約 20～35 分鐘）**：
   - 依序執行 **第 1 格 ～ 第 5 格**（已預設 3 倍提速的 `MODEL_PRESET = "fast"`、`FOCUS_DECK = "impauldio"`）。
   - 若想立刻先試打（自動載入 Drive 現有模型或改用內建 Impauldio 專家邏輯），只要執行 **第 1 格 ＋ 第 2 格**，就能直接跳到 **第 8 格**！
2. **在瀏覽器開房（或讓 Colab 幫您開房）**：
   - 在您自己的瀏覽器開啟 **[https://fanguard-d.pages.dev/](https://fanguard-d.pages.dev/)** → 點擊 **Multiplayer** → 建立私房（例如預設的 `FG_AI`，密碼 `vgai`）。
3. **啟動 Colab 第 8 格秒速開打！**：
   - 將 **第 8 格** 的 `LAUNCH_FANGUARD_BOT` 勾選為 `True`、確認 `JOIN_ROOM_SEARCH` 與 `ROOM_PASSWORD` 後按執行！
   - 幾秒後 **`Impauldio-AI`** 就會自動帶著您的 54 張 `Impauldio DZ-SS23` 進房按 **Ready**，以 **4.3 ms 推論 / 120 ms 批次 ISMCTS / 0.26 秒一手**的速度與您全自動線上 1v1 對戰！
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
