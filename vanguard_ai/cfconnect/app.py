"""Windows Always-On-Top Hybrid AI Sidecar App for Cardfight Connect (`Cardfight Connect.exe` v1.40).

Features:
- Ultra-fast Impauldio Neural/INT8 + Batched Time-Budgeted Belief-ISMCTS (<150ms per move!).
- 3 instant operating modes (switchable anytime or via F12 emergency takeover):
    1. Hybrid Auto  : Auto-executes Drag/Ride/Call/'G' Guard/'Space' Attack/'Right' Phase,
                      and pauses cleanly with checklist on complex tabletop skills (Top-5, Gauge, +5k).
    2. Step (F9)    : Executes 1 AI-recommended action on Cardfight Connect whenever you press F9.
    3. Coach Only   : Zero mouse control — pure live Win%, Opponent Hand Belief & Top-3 recommendations.
- 6-Click Calibration Wizard (<30s) saving to ~/.vanguard_ai/cfc_layout.json.
- Auto-indexes CFC's local card art cache (AppData/LocalLow) for <0.3ms/card visual board sync.
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

from vanguard_ai.engine.constants import Phase

from .bridge import CFCBridge, CFCRecommendation, inspect_cfcr_replay, load_fast_cfc_agent
from .controller import CFCWindowsController
from .layout import CFCBoardLayout, DEFAULT_LAYOUT_PATH, WindowRect, find_cfc_window_rect
from .vision import CFCCardRecognizer, capture_window_screenshot, discover_cfc_cache_dirs


class CFCSidecarApp:
    """Native Tkinter Always-On-Top Dark-Mode Sidecar Overlay for Cardfight Connect on Windows PC."""

    def __init__(
        self,
        bridge: CFCBridge,
        model_tag: str,
        layout_path: Path = DEFAULT_LAYOUT_PATH,
        cache_dir: Optional[str] = None,
        dry_run: bool = False,
    ) -> None:
        self.bridge = bridge
        self.model_tag = model_tag
        self.layout_path = layout_path
        self.layout = CFCBoardLayout.load(layout_path)
        self.win_rect = find_cfc_window_rect() or WindowRect(0, 0, 1280, 720)
        self.controller = CFCWindowsController(self.layout, self.win_rect, dry_run=dry_run)
        self.recognizer = CFCCardRecognizer(bridge.engine.registry)
        self.mode = "hybrid"  # "hybrid" | "step" | "coach"
        self.auto_running = False
        self.current_rec: Optional[CFCRecommendation] = None
        self._loaded_templates = 0

        # Auto-load local Cardfight Connect artwork cache in background
        if cache_dir:
            self._loaded_templates = self.recognizer.load_from_cache_dir(cache_dir)
        else:
            for d in discover_cfc_cache_dirs():
                self._loaded_templates += self.recognizer.load_from_cache_dir(d)

    def _refresh_window(self) -> str:
        found = find_cfc_window_rect()
        if found is not None:
            self.win_rect = found
            self.controller.win_rect = found
            return f"已鎖定視窗：{found.width}×{found.height} @ ({found.left},{found.top})"
        return f"未偵測到 Cardfight Connect 視窗（暫用 {self.win_rect.width}×{self.win_rect.height}）"

    def run(self) -> None:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk

        root = tk.Tk()
        root.title("Impauldio AI · Cardfight Connect Sidecar")
        root.geometry("420x780+20+40")
        root.attributes("-topmost", True)
        root.configure(bg="#0f172a")

        # Styling
        fg = "#f8fafc"
        sub = "#94a3b8"
        card_bg = "#1e293b"
        accent = "#38bdf8"

        # Header
        hdr = tk.Frame(root, bg="#020617", padx=12, pady=10)
        hdr.pack(fill="x")
        tk.Label(
            hdr,
            text="🤖 Impauldio AI · Cardfight Connect",
            font=("Segoe UI", 12, "bold"),
            bg="#020617",
            fg=accent,
        ).pack(anchor="w")
        status_var = tk.StringVar(
            value=f"模型：{self.model_tag} | 卡圖模板：{self._loaded_templates} | 校準：{'✓' if self.layout.calibrated else '未校準'}"
        )
        tk.Label(hdr, textvariable=status_var, font=("Segoe UI", 9), bg="#020617", fg=sub).pack(anchor="w")

        win_var = tk.StringVar(value=self._refresh_window())
        tk.Label(hdr, textvariable=win_var, font=("Segoe UI", 8), bg="#020617", fg="#64748b").pack(anchor="w")

        # Mode Switcher (F12 Emergency Pause!)
        mode_frame = tk.Frame(root, bg="#0f172a", padx=10, pady=6)
        mode_frame.pack(fill="x")
        mode_var = tk.StringVar(value="hybrid")

        def _set_mode(m: str) -> None:
            self.mode = m
            mode_var.set(m)
            if m == "coach":
                self.auto_running = False
                self.controller.paused = True
            else:
                self.controller.paused = False
            mode_lbl.config(
                text={
                    "hybrid": "🟢 混合自動模式（自動拖曳/G防禦/Space攻；複雜技能暫停提示）",
                    "step": "🔵 單步控制模式（按 F9 或按鈕執行 AI 推薦 1 步）",
                    "coach": "🟡 純教練模式（不移動滑鼠，僅顯示勝率與最佳建議）",
                }[m]
            )

        for label, mval, col in (
            ("🟢 混合自動", "hybrid", "#15803d"),
            ("🔵 單步 (F9)", "step", "#0369a1"),
            ("🟡 純教練", "coach", "#a16207"),
        ):
            tk.Button(
                mode_frame,
                text=label,
                command=lambda mv=mval: _set_mode(mv),
                bg=col,
                fg="#ffffff",
                relief="flat",
                font=("Segoe UI", 9, "bold"),
                padx=8,
                pady=5,
            ).pack(side="left", expand=True, fill="x", padx=2)

        mode_lbl = tk.Label(
            root,
            text="🟢 混合自動模式（按 F12 隨時緊急暫停接管滑鼠！）",
            bg="#0f172a",
            fg="#86efac",
            font=("Segoe UI", 8),
        )
        mode_lbl.pack(fill="x", padx=10)

        # Win% + Latency + Belief Card
        stat_card = tk.Frame(root, bg=card_bg, padx=12, pady=10)
        stat_card.pack(fill="x", padx=10, pady=6)
        top_row = tk.Frame(stat_card, bg=card_bg)
        top_row.pack(fill="x")
        win_lbl = tk.Label(top_row, text="勝率 50.0%", font=("Segoe UI", 14, "bold"), bg=card_bg, fg="#38bdf8")
        win_lbl.pack(side="left")
        lat_lbl = tk.Label(top_row, text="⚡ -- ms", font=("Segoe UI", 10, "bold"), bg="#0f172a", fg="#4ade80", padx=8, pady=2)
        lat_lbl.pack(side="right")

        win_bar = ttk.Progressbar(stat_card, orient="horizontal", length=360, mode="determinate", maximum=100)
        win_bar["value"] = 50.0
        win_bar.pack(fill="x", pady=6)

        belief_var = tk.StringVar(value="對手手牌推測：等待資料...")
        tk.Label(stat_card, textvariable=belief_var, font=("Segoe UI", 9), bg=card_bg, fg="#cbd5e1", wraplength=380, justify="left").pack(anchor="w")

        # Main Recommendation + Top-3 + Manual Checklist Card
        rec_card = tk.Frame(root, bg=card_bg, padx=12, pady=10)
        rec_card.pack(fill="both", expand=True, padx=10, pady=4)
        tk.Label(rec_card, text="🎯 AI 最佳推薦動作", font=("Segoe UI", 10, "bold"), bg=card_bg, fg=accent).pack(anchor="w")
        rec_var = tk.StringVar(value="點擊「立即計算最佳手」或「畫面同步」開始！")
        tk.Label(rec_card, textvariable=rec_var, font=("Segoe UI", 11, "bold"), bg=card_bg, fg="#ffffff", wraplength=380, justify="left").pack(anchor="w", pady=(4, 6))

        top3_var = tk.StringVar(value="")
        tk.Label(rec_card, textvariable=top3_var, font=("Segoe UI", 9), bg=card_bg, fg=sub, wraplength=380, justify="left").pack(anchor="w")

        tk.Label(rec_card, text="📋 Cardfight Connect 手動／技能步驟清單：", font=("Segoe UI", 9, "bold"), bg=card_bg, fg="#fbbf24").pack(anchor="w", pady=(8, 2))
        checklist_box = tk.Text(rec_card, height=7, bg="#0f172a", fg="#e2e8f0", font=("Segoe UI", 9), relief="flat", wrap="word")
        checklist_box.pack(fill="both", expand=True)

        # Core Action Buttons
        act_row = tk.Frame(root, bg="#0f172a", padx=10, pady=4)
        act_row.pack(fill="x")

        def _render_rec(rec: CFCRecommendation) -> None:
            self.current_rec = rec
            wp = rec.win_prob * 100.0
            win_lbl.config(text=f"勝率 {wp:.1f}%")
            win_bar["value"] = wp
            lat_lbl.config(text=f"⚡ {rec.latency_ms:.1f} ms")
            rec_var.set(rec.description)
            top3_var.set("\n".join(f"{i + 1}. {lbl} ({pr:.0%})" for i, (lbl, pr) in enumerate(rec.top_actions[:3])))
            b = rec.belief_summary
            if "opp_est_sentinels" in b:
                belief_var.set(
                    f"對手帳面推測：PG≈{b['opp_est_sentinels']:.1f} | 盾≈{round(b['opp_est_hand_shield']):,} | "
                    f"PR≈{b['opp_est_persona_rides']:.1f} | OT活:{b['opp_overtrigger_live_prob']:.0%}"
                )
            checklist_box.delete("1.0", "end")
            if rec.manual_checklist:
                checklist_box.insert("1.0", "\n".join(rec.manual_checklist))
            elif rec.steps:
                checklist_box.insert("1.0", "\n".join(f"• {s.label}" for s in rec.steps))
            else:
                checklist_box.insert("1.0", "無額外手動步驟。")

        def _recompute() -> None:
            rec = self.bridge.recommend()
            _render_rec(rec)

        def _scan_and_compute() -> None:
            win_var.set(self._refresh_window())
            shot = capture_window_screenshot(self.win_rect)
            if shot is not None and self.recognizer.num_templates > 0:
                readings = self.recognizer.read_board(shot, self.win_rect, self.layout)
                self.bridge.sync_from_vision(readings)
            _recompute()

        def _exec_one_step() -> None:
            if self.current_rec is None:
                _recompute()
            rec = self.current_rec
            if rec is None:
                return
            if self.mode == "coach":
                messagebox.showinfo("純教練模式", "目前為純教練模式（不操作滑鼠）。切換至「單步」或「混合自動」即可自動執行！")
                return
            self._refresh_window()
            if rec.requires_manual_confirm and self.mode == "hybrid":
                # Execute non-manual leading steps (if any) then wait for user to finish manual skill checklist
                auto_steps = [s for s in rec.steps if s.kind != "manual"]
                if auto_steps:
                    self.controller.execute_steps(auto_steps)
                mode_lbl.config(text="⏸️ 請依下方清單完成手動技能操作，完成後點擊「完成手動步驟 → 繼續」", fg="#fbbf24")
                return
            ok = self.controller.execute_steps(rec.steps)
            if ok:
                self.bridge.apply_action(rec.action_id)
                _recompute()

        def _confirm_manual_done() -> None:
            if self.current_rec is not None:
                self.bridge.apply_action(self.current_rec.action_id)
            mode_lbl.config(text="✅ 已同步狀態，計算下一步...", fg="#86efac")
            _recompute()

        def _toggle_pause(_ev=None) -> None:
            self.controller.paused = not self.controller.paused
            if self.controller.paused:
                mode_lbl.config(text="🛑 已緊急暫停 (F12) — 滑鼠已歸還給您！再按 F12 恢復", fg="#f87171")
            else:
                mode_lbl.config(text="🟢 已恢復自動控制 (F12 可隨時暫停)", fg="#86efac")

        tk.Button(act_row, text="🔍 掃描並算手", command=_scan_and_compute, bg="#0284c7", fg="#fff", relief="flat", font=("Segoe UI", 9, "bold"), pady=6).pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(act_row, text="▶ 執行 1 步 (F9)", command=_exec_one_step, bg="#16a34a", fg="#fff", relief="flat", font=("Segoe UI", 9, "bold"), pady=6).pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(act_row, text="✓ 手動完成繼續", command=_confirm_manual_done, bg="#d97706", fg="#fff", relief="flat", font=("Segoe UI", 9, "bold"), pady=6).pack(side="left", expand=True, fill="x", padx=2)

        # Quick Impauldio State Sync & Guard Math Bar
        sync_card = tk.Frame(root, bg=card_bg, padx=10, pady=8)
        sync_card.pack(fill="x", padx=10, pady=4)
        gauge_var = tk.StringVar(value=f"AutoMOD Gauge: {len(self.bridge.state.players[0].automod_gauge)}")

        g_row = tk.Frame(sync_card, bg=card_bg)
        g_row.pack(fill="x", pady=2)
        tk.Label(g_row, textvariable=gauge_var, bg=card_bg, fg="#38bdf8", font=("Segoe UI", 9, "bold")).pack(side="left")

        def _adj_gauge(d: int) -> None:
            cnt = self.bridge.adjust_automod_gauge(d)
            gauge_var.set(f"AutoMOD Gauge: {cnt}")
            _recompute()

        tk.Button(g_row, text="+1 Gauge", command=lambda: _adj_gauge(1), bg="#334155", fg="#fff", relief="flat", padx=6).pack(side="right", padx=2)
        tk.Button(g_row, text="-1 Gauge", command=lambda: _adj_gauge(-1), bg="#334155", fg="#fff", relief="flat", padx=6).pack(side="right", padx=2)

        # Opponent Attack Guard Calculator!
        grd_row = tk.Frame(sync_card, bg=card_bg)
        grd_row.pack(fill="x", pady=4)
        tk.Label(grd_row, text="對手攻擊力:", bg=card_bg, fg=sub, font=("Segoe UI", 8)).pack(side="left")
        atk_pow_entry = tk.Entry(grd_row, width=7, bg="#0f172a", fg="#fff", insertbackground="#fff")
        atk_pow_entry.insert(0, "28000")
        atk_pow_entry.pack(side="left", padx=3)
        tk.Label(grd_row, text="Crit:", bg=card_bg, fg=sub, font=("Segoe UI", 8)).pack(side="left")
        atk_crit_entry = tk.Entry(grd_row, width=3, bg="#0f172a", fg="#fff", insertbackground="#fff")
        atk_crit_entry.insert(0, "1")
        atk_crit_entry.pack(side="left", padx=3)

        def _calc_guard() -> None:
            try:
                pw = int(atk_pow_entry.get().strip())
                cr = int(atk_crit_entry.get().strip())
            except ValueError:
                return
            self.bridge.setup_guard_calculation(pw, cr)
            _recompute()

        tk.Button(grd_row, text="🛡️ 算最優防禦", command=_calc_guard, bg="#7c3aed", fg="#fff", relief="flat", font=("Segoe UI", 8, "bold"), padx=6).pack(side="right")

        # Bottom Tools: 6-Click Calibration, Copy Impauldio Deck, Inspect .cfcr Replay, Reset
        tool_row = tk.Frame(root, bg="#0f172a", padx=10, pady=6)
        tool_row.pack(fill="x")

        def _run_calibration() -> None:
            self._refresh_window()
            prompts = [
                ("VC", "請將滑鼠移到【我方 VC 圓陣中心】，然後按確定（Enter）"),
                ("FL", "請將滑鼠移到【我方左前排 FL 圓陣中心】，然後按確定（Enter）"),
                ("HAND_LEFT", "請將滑鼠移到【我方手牌最左張中心】，然後按確定（Enter）"),
                ("HAND_RIGHT", "請將滑鼠移到【我方手牌最右張中心】，然後按確定（Enter）"),
                ("DECK", "請將滑鼠移到【我方 Deck 牌組中心】，然後按確定（Enter）"),
                ("GC", "請將滑鼠移到【畫面中央 Guardian Circle 中心】，然後按確定（Enter）"),
            ]
            pts: List[Tuple[int, int]] = []
            for _k, msg in prompts:
                if not messagebox.askokcancel("6 點極速校準 (Cardfight Connect)", msg):
                    return
                pts.append((root.winfo_pointerx(), root.winfo_pointery()))
            self.layout = CFCBoardLayout.calibrate_from_6_points(
                self.win_rect, pts[0], pts[1], pts[2], pts[3], pts[4], pts[5]
            )
            saved = self.layout.save(self.layout_path)
            self.controller.layout = self.layout
            status_var.set(f"模型：{self.model_tag} | 卡圖模板：{self._loaded_templates} | 校準：✓")
            messagebox.showinfo("校準完成", f"全部 28 個 CFC 區域座標已計算並保存至：\n{saved}")

        def _copy_deck() -> None:
            txt = self.bridge.format_impauldio_decklist_text()
            root.clipboard_clear()
            root.clipboard_append(txt)
            messagebox.showinfo("已複製 Impauldio 54 張卡表", "已將完整 54 張 Impauldio DZ-SS23 卡表複製到剪貼簿！")

        def _open_replay() -> None:
            fpath = filedialog.askopenfilename(
                title="選擇 Cardfight Connect 戰報 (_lastReplay.cfcr)",
                filetypes=[("CFC Replay", "*.cfcr"), ("All Files", "*.*")],
            )
            if not fpath:
                return
            info = inspect_cfcr_replay(fpath)
            messagebox.showinfo("CFC 戰報解析", f"檔案：{Path(fpath).name}\n大小：{info.get('size_bytes', 0)} bytes\n格式：{info.get('format')}\n事件數：{info.get('event_count', '未知')}")

        def _reset_game() -> None:
            self.bridge.reset_match(going_first=True)
            gauge_var.set("AutoMOD Gauge: 0")
            _recompute()

        tk.Button(tool_row, text="📐 6點校準", command=_run_calibration, bg="#334155", fg="#fff", relief="flat", font=("Segoe UI", 8)).pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(tool_row, text="📋 複製卡表", command=_copy_deck, bg="#334155", fg="#fff", relief="flat", font=("Segoe UI", 8)).pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(tool_row, text="🎞️ 讀.cfcr", command=_open_replay, bg="#334155", fg="#fff", relief="flat", font=("Segoe UI", 8)).pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(tool_row, text="🔄 重置", command=_reset_game, bg="#475569", fg="#fff", relief="flat", font=("Segoe UI", 8)).pack(side="left", expand=True, fill="x", padx=2)

        # Hotkeys inside Sidecar window
        root.bind("<F9>", lambda _e: _exec_one_step())
        root.bind("<F12>", _toggle_pause)

        _recompute()
        root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch fast Windows Always-On-Top Hybrid AI Sidecar for Cardfight Connect (Impauldio DZ-SS23)."
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to best_model_fast.pt or best_model.pt")
    parser.add_argument("--mcts-sims", type=int, default=8, help="Batched ISMCTS sims per determinization (0 = instant policy <3ms!)")
    parser.add_argument("--mcts-dets", type=int, default=4, help="ISMCTS determinizations evaluated in one batch")
    parser.add_argument("--budget-ms", type=float, default=120.0, help="Hard real-time search time budget in milliseconds")
    parser.add_argument("--no-int8", action="store_true", help="Disable CPU INT8 quantization")
    parser.add_argument("--cache-dir", type=str, default=None, help="Optional Cardfight Connect local card artwork folder")
    parser.add_argument("--dry-run", action="store_true", help="Do not move mouse/keyboard (log commands only)")
    parser.add_argument("--device", type=str, default=None, help="cpu or cuda")
    parser.add_argument("--headless-bench", action="store_true", help="Run a headless speed benchmark without opening GUI")
    args = parser.parse_args()

    agent, tag = load_fast_cfc_agent(
        checkpoint=args.checkpoint,
        mcts_sims=args.mcts_sims,
        mcts_dets=args.mcts_dets,
        time_budget_ms=args.budget_ms,
        quantize_int8=False if args.no_int8 else None,
        device=args.device,
    )
    bridge = CFCBridge(agent=agent, deck_name="impauldio")

    if args.headless_bench:
        lats = []
        for _ in range(15):
            rec = bridge.recommend()
            lats.append(rec.latency_ms)
            bridge.apply_action(rec.action_id)
            if bridge.state.is_terminal:
                bridge.reset_match()
        avg_ms = sum(lats) / max(1, len(lats))
        print(f"[CFC-AI Bench] Agent={agent.name} ({tag}) | Avg Latency={avg_ms:.2f} ms | Max={max(lats):.2f} ms")
        return

    app = CFCSidecarApp(
        bridge=bridge,
        model_tag=tag,
        cache_dir=args.cache_dir,
        dry_run=args.dry_run,
    )
    app.run()


if __name__ == "__main__":
    main()
