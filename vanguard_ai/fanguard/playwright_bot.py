"""Playwright Live Auto-Player Bot for https://fanguard-d.pages.dev/ (Multiplayer 1v1 & Solo modes).

Verified live against https://fanguard-d.pages.dev/ (v1.0.92+).
Works BOTH locally (visible --headed browser or headless) AND directly inside Google Colab
(so you can play 1v1 against your Colab-hosted Impauldio AI directly in your own browser on fanguard-d.pages.dev!).
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import torch

from vanguard_ai.agents.base import Agent
from vanguard_ai.agents.heuristic_agent import HeuristicProAgent
from vanguard_ai.agents.ismcts import BeliefISMCTSAgent
from vanguard_ai.agents.neural_agent import NeuralAgent
from vanguard_ai.training.trainer import load_trained_model

from .card_map import IMPAULDIO_FANGUARD_DECK_PATH
from .dom_scraper import SCRAPE_FANGUARD_DOM_JS
from .state_bridge import FanGuardBridge, FanGuardDecision, FanGuardSnapshot

FANGUARD_URL = "https://fanguard-d.pages.dev/"

_HUD_INJECT_JS = r"""
(info) => {
  let hud = document.getElementById('vg-ai-hud');
  if (!hud) {
    hud = document.createElement('div');
    hud.id = 'vg-ai-hud';
    hud.style.cssText = [
      'position:fixed', 'top:10px', 'right:12px', 'z-index:999999',
      'background:rgba(15,23,42,0.92)', 'color:#f8fafc', 'border:1px solid #38bdf8',
      'border-radius:10px', 'padding:10px 14px', 'font-family:system-ui,sans-serif',
      'font-size:12px', 'max-width:300px', 'box-shadow:0 6px 20px rgba(0,0,0,0.45)',
      'pointer-events:none', 'line-height:1.45'
    ].join(';');
    document.body.appendChild(hud);
  }
  const wp = (info.win_prob * 100).toFixed(1);
  const b = info.belief_summary || {};
  const belLine = b.opp_est_sentinels !== undefined
    ? `對手帳面推測: PG≈${b.opp_est_sentinels.toFixed(1)} | 盾≈${Math.round(b.opp_est_hand_shield).toLocaleString()} | PR≈${b.opp_est_persona_rides.toFixed(1)}`
    : '';
  hud.innerHTML =
    `<div style="font-weight:700;color:#38bdf8;margin-bottom:4px;">🤖 Impauldio AI · 勝率 ${wp}%</div>` +
    `<div style="color:#e2e8f0;margin-bottom:4px;">${info.description || ''}</div>` +
    (belLine ? `<div style="color:#94a3b8;font-size:11px;">${belLine}</div>` : '');
}
"""


class FanGuardPlaywrightBot:
    """Connects a trained Vanguard AI agent directly to https://fanguard-d.pages.dev/ via Playwright."""

    def __init__(
        self,
        agent: Agent,
        deck_json_path: str | Path = IMPAULDIO_FANGUARD_DECK_PATH,
        headed: bool = False,
        step_delay_ms: int = 380,
        show_hud: bool = True,
        verbose: bool = True,
    ) -> None:
        self.bridge = FanGuardBridge(agent=agent, deck_name="impauldio")
        self.deck_json_path = Path(deck_json_path)
        self.headed = headed
        self.step_delay_ms = step_delay_ms
        self.show_hud = show_hud
        self.verbose = verbose

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[FanGuard-AI] {msg}", flush=True)

    def _ensure_english_ui(self, page: Any) -> None:
        """Switch FanGuard language to EN for deterministic prompt parsing."""
        try:
            en_btn = page.locator("button:has-text('EN')").first
            if en_btn.is_visible(timeout=1500):
                en_btn.click()
                page.wait_for_timeout(250)
        except Exception:
            pass

    def import_impauldio_deck(self, page: Any) -> str:
        """Import decks/impauldio_fanguard.json via Deck Builder (button.nav[data-tab='deck']) & save it."""
        deck_data = json.loads(self.deck_json_path.read_text(encoding="utf-8"))
        deck_name = str(deck_data.get("name", "Impauldio DZ-SS23 (AI Specialist)"))
        self._log(f"正在匯入卡組 JSON：{deck_name} ({self.deck_json_path.name})")

        # Verified live selector: Deck Builder is in the persistent top nav!
        deck_tab = page.locator("button.nav[data-tab='deck']").first
        if deck_tab.is_visible(timeout=4000):
            deck_tab.click()
            page.wait_for_timeout(450)

        # Expand details.deck-tools if collapsed
        tools_summary = page.locator("details.deck-tools summary").first
        if tools_summary.is_visible(timeout=3000):
            if page.locator("details.deck-tools[open]").count() == 0:
                tools_summary.click()
                page.wait_for_timeout(220)

        file_input = page.locator("details.deck-tools input[type='file']").first
        file_input.set_input_files(str(self.deck_json_path.resolve()))
        page.wait_for_timeout(700)

        # Verified live selector: Save deck button (#saveDeck)
        save_btn = page.locator("button#saveDeck, button:has-text('Save deck')").first
        try:
            if save_btn.is_visible(timeout=1500) and save_btn.is_enabled():
                save_btn.click()
                page.wait_for_timeout(450)
        except Exception:
            pass

        # Return to Fight / Home tab (button.nav[data-tab='battle'])
        battle_tab = page.locator("button.nav[data-tab='battle']").first
        try:
            if battle_tab.is_visible(timeout=1500):
                battle_tab.click()
                page.wait_for_timeout(450)
        except Exception:
            page.goto(FANGUARD_URL, wait_until="domcontentloaded")
            page.wait_for_timeout(800)

        self._log(f"卡組匯入並儲存完成：{deck_name}")
        return deck_name

    def _select_deck_in_selects(self, page: Any, deck_name: str, selectors: Optional[list[str]] = None) -> bool:
        """Select our imported Impauldio deck in visible <select> deck pickers."""
        picked_any = False
        targets = selectors or ["select#battleDeck", "select#battleDeck2", "select"]
        seen = set()
        for sel_css in targets:
            try:
                locs = page.locator(sel_css)
                for i in range(locs.count()):
                    sel = locs.nth(i)
                    if not sel.is_visible():
                        continue
                    sel_id = sel.get_attribute("id") or f"{sel_css}_{i}"
                    if sel_id in seen:
                        continue
                    seen.add(sel_id)
                    opts = sel.locator("option").all_text_contents()
                    for opt_txt in opts:
                        low = opt_txt.lower()
                        if deck_name.lower() in low or "impauldio" in low:
                            sel.select_option(label=opt_txt)
                            page.wait_for_timeout(200)
                            picked_any = True
                            break
            except Exception:
                pass
        return picked_any

    def _click_hand_card(self, page: Any, uid: str, index: int) -> None:
        """Click near top-left of #hand mini-card (verified safe at 1440x900 against bottom-edge & occlusion)."""
        loc = (
            page.locator(f"#hand button.mini-card[data-card='{uid}']").first
            if uid
            else page.locator("#hand button.mini-card").nth(index)
        )
        if not loc.is_visible(timeout=1500):
            loc = page.locator("#hand button.mini-card").nth(index)
        box = loc.bounding_box()
        if box:
            page.mouse.click(
                box["x"] + min(25.0, box["width"] * 0.35),
                box["y"] + min(14.0, box["height"] * 0.22),
            )
        else:
            loc.click(force=True)

    def _ensure_hand_selected(self, page: Any, snap: FanGuardSnapshot, uid: str, index: int) -> None:
        """Ensure target hand card is selected without accidentally toggling it OFF if already selected."""
        already = False
        for hc in snap.hand:
            if (uid and hc.uid == uid) or (not uid and hc.index == index):
                already = hc.selected
                break
        if not already:
            self._click_hand_card(page, uid, index)
            page.wait_for_timeout(200)

    def execute_decision(self, page: Any, snap: FanGuardSnapshot, dec: FanGuardDecision) -> bool:
        """Execute a FanGuardDecision on the live Playwright `page`. Returns True if an action was taken."""
        cmd = dec.command
        p = dec.params
        if cmd in ("wait", "game_over"):
            return False

        if self.show_hud and self.headed:
            try:
                page.evaluate(_HUD_INJECT_JS, dec.to_dict())
            except Exception:
                pass

        try:
            if cmd == "click_deck":
                seat = p.get("seat", snap.my_seat)
                deck_loc = page.locator(
                    f".mat-side[data-player='{seat}'] button.zone.z-deck, button.zone.z-deck.check-ready"
                ).first
                deck_loc.click(force=True)
                return True

            if cmd == "pick_cb":
                uid = p["uid"]
                cb_loc = page.locator(f".z-damage .fan-card.pick-target[data-pick='{uid}']").first
                if cb_loc.is_visible(timeout=1000):
                    cb_loc.click(force=True)
                    return True
                any_cb = page.locator(".z-damage .fan-card.pick-target").first
                if any_cb.is_visible(timeout=500):
                    any_cb.click(force=True)
                    return True
                return False

            if cmd == "trigger_confirm":
                fg_slot = p["fg_slot"]
                btn = page.locator(
                    f".mat-side[data-player='{snap.my_seat}'] .slot-cell:has(button.ring[data-slot='{fg_slot}']) button.trigger-confirm, "
                    f"button.trigger-confirm"
                ).first
                if btn.is_visible(timeout=800):
                    btn.click(force=True)
                else:
                    page.keyboard.press("Enter")
                return True

            if cmd == "trigger_assign":
                fg_slot = p["fg_slot"]
                ring = page.locator(
                    f".mat-side[data-player='{snap.my_seat}'] button.ring[data-slot='{fg_slot}']"
                ).first
                ring.click(force=True)
                page.wait_for_timeout(200)
                conf = page.locator("button.trigger-confirm").first
                if conf.is_visible(timeout=500):
                    conf.click(force=True)
                return True

            if cmd == "pick_hand_effect_target":
                self._click_hand_card(page, p.get("uid", ""), int(p.get("index", 0)))
                return True

            if cmd == "mulligan_toggle":
                self._click_hand_card(page, p.get("uid", ""), int(p.get("index", 0)))
                return True

            if cmd == "mulligan_confirm":
                page.locator("button.mulligan-go[data-mulligan-go]").first.click(force=True)
                return True

            if cmd == "ride_deck":
                self._ensure_hand_selected(page, snap, p.get("uid", ""), int(p.get("index", 0)))
                # Verified quirk: when selected card can also normal-ride, 2 button.ride-go appear!
                ride_btns = page.locator("button.ride-go")
                cnt = ride_btns.count()
                if cnt >= 2:
                    # Prefer the button associated with Ride Deck (or second RIDE button)
                    chosen = None
                    for i in range(cnt):
                        b = ride_btns.nth(i)
                        al = (b.get_attribute("aria-label") or b.text_content() or "").lower()
                        if "ride deck" in al or "discard" in al:
                            chosen = b
                            break
                    (chosen or ride_btns.last).click(force=True)
                else:
                    ride_btns.first.click(force=True)
                return True

            if cmd == "ride_hand":
                self._ensure_hand_selected(page, snap, p.get("uid", ""), int(p.get("index", 0)))
                page.locator(f".mat-side[data-player='{snap.my_seat}'] button.ring.vg").first.click(force=True)
                return True

            if cmd == "call":
                self._ensure_hand_selected(page, snap, p.get("uid", ""), int(p.get("index", 0)))
                fg_slot = p["fg_slot"]
                ring = page.locator(
                    f".mat-side[data-player='{snap.my_seat}'] button.ring[data-slot='{fg_slot}']"
                ).first
                ring.click(force=True)
                return True

            if cmd == "play_order":
                self._ensure_hand_selected(page, snap, p.get("uid", ""), int(p.get("index", 0)))
                # Verified live selector for Normal & Blitz Orders: span.hand-go-btn[data-hand-order-go]!
                order_go = page.locator("span.hand-go-btn[data-hand-order-go], [data-hand-order-go]").first
                if order_go.is_visible(timeout=800):
                    order_go.click(force=True)
                else:
                    page.locator(f".mat-side[data-player='{snap.my_seat}'] button.zone.z-order").first.click(force=True)
                return True

            if cmd == "energy_draw":
                page.locator(f".mat-side[data-player='{snap.my_seat}'] button.zone.crest.ready").first.click(force=True)
                return True

            if cmd == "unit_act":
                fg_slot = p["fg_slot"]
                # Verified live: .ability-badge is a sibling of button.ring inside .slot-cell!
                badge = page.locator(
                    f".mat-side[data-player='{snap.my_seat}'] .slot-cell:has(button.ring[data-slot='{fg_slot}']) .ability-badge"
                ).first
                if badge.is_visible(timeout=600):
                    badge.click(force=True)
                else:
                    page.locator(
                        f".mat-side[data-player='{snap.my_seat}'] button.ring[data-slot='{fg_slot}']"
                    ).first.click(force=True)
                return True

            if cmd == "click_ability_item":
                aid = p.get("ability_id", "")
                slot = p.get("slot", "")
                sel = f".ability-menu button.ability-item[data-unit-ability='{aid}']" if aid else ".ability-menu button.ability-item"
                if slot:
                    loc = page.locator(f"{sel}[data-unit-slot='{slot}']").first
                    if loc.is_visible(timeout=600):
                        loc.click(force=True)
                        return True
                page.locator(sel).first.click(force=True)
                return True

            if cmd == "swap_col":
                src = page.locator(
                    f".mat-side[data-player='{snap.my_seat}'] button.ring[data-slot='{p['from_fg_slot']}']"
                ).first
                dst = page.locator(
                    f".mat-side[data-player='{snap.my_seat}'] button.ring[data-slot='{p['to_fg_slot']}']"
                ).first
                src.drag_to(dst)
                return True

            if cmd == "attack":
                atk_ring = page.locator(
                    f".mat-side[data-player='{snap.my_seat}'] button.ring[data-slot='{p['attacker_fg_slot']}']"
                ).first
                tgt_ring = page.locator(
                    f".mat-side[data-player='{1 - snap.my_seat}'] button.ring[data-slot='{p['target_fg_slot']}']"
                ).first
                atk_ring.click(force=True)
                page.wait_for_timeout(220)
                tgt_ring.click(force=True)
                return True

            if cmd == "intercept":
                fg_slot = p["fg_slot"]
                btn = page.locator(
                    f".mat-side[data-player='{snap.my_seat}'] .slot-cell:has(button.ring[data-slot='{fg_slot}']) button[aria-label*='Intercept' i]"
                ).first
                btn.click(force=True)
                return True

            if cmd == "guard_hand":
                self._ensure_hand_selected(page, snap, p.get("uid", ""), int(p.get("index", 0)))
                if p.get("is_blitz", False):
                    # Verified live: Blitz Orders (Elementaria Sanctitude / Fluctuate Buster Barrage) use data-hand-order-go!
                    order_go = page.locator("span.hand-go-btn[data-hand-order-go], [data-hand-order-go]").first
                    if order_go.is_visible(timeout=800):
                        order_go.click(force=True)
                        return True
                gc = page.locator("[aria-label='Guardian circle'] .g-ring, [aria-label='Guardian circle']").first
                gc.click(force=True)
                return True

            if cmd == "guard_ok":
                page.locator("button.guard-ok[data-resolve]").first.click(force=True)
                return True

            if cmd == "advance_phase":
                phase = p["phase"]
                page.locator(f"#phaseRail button.phase-step[data-phase='{phase}']").first.click(force=True)
                return True

            if cmd == "pick_effect_target":
                seat = p["seat"]
                fg_slot = p["fg_slot"]
                page.locator(
                    f".mat-side[data-player='{seat}'] button.ring[data-slot='{fg_slot}']"
                ).first.click(force=True)
                return True

            if cmd == "dialog_click":
                val = p.get("value", "")
                lbl = p.get("label", "")
                dlg = page.locator("dialog[open]").last
                if val:
                    loc = dlg.locator(f"button[value='{val}'], button[data-choice='{val}']").first
                    if loc.is_visible(timeout=600):
                        loc.click(force=True)
                        return True
                if lbl:
                    loc = dlg.locator("button", has_text=lbl).first
                    if loc.is_visible(timeout=600):
                        loc.click(force=True)
                        return True
                dlg.locator("button").first.click(force=True)
                return True

            if cmd == "dialog_yes_no":
                dlg = page.locator("dialog[open]").last
                if p.get("accept", False):
                    dlg.locator("#choiceOptions button.choice-opt[data-choice='yes']").first.click(force=True)
                else:
                    dec_btn = dlg.locator("#choiceDecline").first
                    if dec_btn.is_visible(timeout=500):
                        dec_btn.click(force=True)
                    else:
                        page.keyboard.press("Escape")
                return True

            if cmd == "dialog_pick_card":
                dlg = page.locator("dialog[open]").last
                val = p["value"]
                opt_btn = dlg.locator(f"#choiceOptions button.choice-opt[data-choice='{val}']").first
                opt_btn.click(force=True)
                if p.get("confirm", False):
                    page.wait_for_timeout(180)
                    conf = dlg.locator("#choiceConfirm").first
                    if conf.is_visible(timeout=500) and conf.is_enabled():
                        conf.click(force=True)
                return True

            if cmd == "dialog_confirm":
                page.locator("dialog[open] #choiceConfirm").last.click(force=True)
                return True

            if cmd == "dialog_none":
                page.locator("dialog[open] #choiceNone").last.click(force=True)
                return True

            if cmd == "dialog_decline":
                dec_btn = page.locator("dialog[open] #choiceDecline").last
                if dec_btn.is_visible(timeout=500):
                    dec_btn.click(force=True)
                else:
                    page.keyboard.press("Escape")
                return True

        except Exception as exc:
            self._log(f"執行指令 {cmd} 時遇到輕微介面狀態變化（將自動重讀DOM）：{exc}")
            return False

        return False

    def run_game_loop(
        self,
        page: Any,
        deck_name: str = "Impauldio",
        control_seat: Optional[int] = None,
        max_steps: int = 1200,
    ) -> Dict[str, Any]:
        """Main live game loop reading FanGuard DOM and executing AI decisions until game over."""
        self.bridge.reset_match()
        actions_taken = 0
        idle_ticks = 0
        last_desc = ""
        room_deck_picked = False
        room_ready_clicked = False

        self._log("進入實時對戰迴圈！(按 Ctrl+C 可隨時停止)")
        while actions_taken < max_steps:
            raw = page.evaluate(SCRAPE_FANGUARD_DOM_JS)
            snap = FanGuardSnapshot.from_dict(raw)

            if not snap.in_game:
                idle_ticks += 1
                # Inside Multiplayer waiting room: collapse chat overlay if occluding, pick deck, & click Ready once!
                try:
                    chat_btn = page.locator("button[aria-label*='Collapse / expand chat' i]").first
                    if not room_ready_clicked and chat_btn.is_visible(timeout=150):
                        # Collapse chat panel once so it doesn't occlude Ready button
                        if idle_ticks == 1:
                            chat_btn.click(force=True)
                            page.wait_for_timeout(150)
                except Exception:
                    pass
                if not room_deck_picked:
                    if self._select_deck_in_selects(page, deck_name):
                        room_deck_picked = True
                        self._log(f"已在房間內選取卡組：{deck_name}")
                if not room_ready_clicked:
                    try:
                        ready_btn = page.locator("button:has-text('Ready'), button#ready").first
                        if ready_btn.is_visible(timeout=200) and ready_btn.is_enabled():
                            ready_btn.click(force=True)
                            room_ready_clicked = True
                            self._log("已點擊 Ready，等待對手就緒並開始對戰...")
                    except Exception:
                        pass
                # Auto-handle pre-game RPS (Rock-Paper-Scissors) or Go First / Second prompt!
                try:
                    pre_btn = page.locator(
                        "dialog[open] button:has-text('Rock'), "
                        "dialog[open] button:has-text('Go first'), "
                        "dialog[open] button:has-text('First'), "
                        "button:has-text('Go first')"
                    ).first
                    if pre_btn.is_visible(timeout=150) and pre_btn.is_enabled():
                        pre_btn.click(force=True)
                        self._log("已自動完成猜拳／先後手選擇！")
                except Exception:
                    pass
                if idle_ticks % 20 == 1:
                    self._log("等待雙方進入房間並點擊 Ready...")
                page.wait_for_timeout(450)
                continue

            if snap.game_over:
                self._log(f"對戰結束！結果：{snap.winner_text} | AI 總操作步數：{actions_taken}")
                return {"finished": True, "winner": snap.winner_text, "actions": actions_taken}

            if control_seat is not None and snap.my_seat != control_seat:
                page.wait_for_timeout(self.step_delay_ms)
                continue

            dec = self.bridge.decide(snap)
            if dec.command == "wait":
                page.wait_for_timeout(self.step_delay_ms)
                continue

            if dec.description != last_desc:
                self._log(
                    f"[T{snap.turn_number} · P{snap.my_seat + 1} · {snap.phase_name.upper()} · "
                    f"Gauge={snap.my_player.automod_gauge_count} · Win={dec.win_prob:.1%}] {dec.description}"
                )
                last_desc = dec.description

            acted = self.execute_decision(page, snap, dec)
            if acted:
                actions_taken += 1
            page.wait_for_timeout(self.step_delay_ms)

        self._log(f"已達步驟上限 ({max_steps})，結束觀測。")
        return {"finished": False, "actions": actions_taken}

    def launch_and_play(
        self,
        mode: str = "solo",
        create_room: bool = False,
        join_room: Optional[str] = None,
        room_password: Optional[str] = None,
        room_name: str = "Impauldio-AI-Bot",
        room_visibility: str = "public",
        control_seat: Optional[int] = None,
        max_steps: int = 1200,
    ) -> Dict[str, Any]:
        """Launch Chromium on https://fanguard-d.pages.dev/, import Impauldio deck, and play!

        Automatically delegates to a worker thread if called directly inside a running asyncio
        event loop (such as Google Colab / Jupyter) so Playwright's Sync API never raises.
        """
        try:
            asyncio.get_running_loop()
            in_event_loop = True
        except RuntimeError:
            in_event_loop = False

        if in_event_loop:
            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(
                    self._launch_and_play_sync,
                    mode=mode,
                    create_room=create_room,
                    join_room=join_room,
                    room_password=room_password,
                    room_name=room_name,
                    room_visibility=room_visibility,
                    control_seat=control_seat,
                    max_steps=max_steps,
                ).result()
        return self._launch_and_play_sync(
            mode=mode,
            create_room=create_room,
            join_room=join_room,
            room_password=room_password,
            room_name=room_name,
            room_visibility=room_visibility,
            control_seat=control_seat,
            max_steps=max_steps,
        )

    def _launch_and_play_sync(
        self,
        mode: str = "solo",
        create_room: bool = False,
        join_room: Optional[str] = None,
        room_password: Optional[str] = None,
        room_name: str = "Impauldio-AI-Bot",
        room_visibility: str = "public",
        control_seat: Optional[int] = None,
        max_steps: int = 1200,
    ) -> Dict[str, Any]:
        from playwright.sync_api import sync_playwright

        launch_args = ["--no-sandbox", "--disable-dev-shm-usage"] if sys.platform.startswith("linux") else []
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=not self.headed, args=launch_args)
            context = browser.new_context(viewport={"width": 1440, "height": 960})
            page = context.new_page()

            self._log(f"正在開啟 {FANGUARD_URL} ...")
            page.goto(FANGUARD_URL, wait_until="domcontentloaded")
            page.wait_for_timeout(1200)
            self._ensure_english_ui(page)

            deck_name = self.import_impauldio_deck(page)

            if mode == "solo":
                # Verified live flow: button[data-home="single"] -> button[data-home="solo"] -> #battleDeck & #battleDeck2 -> button#solo.primary
                self._log("啟動本地 Play both sides 模式...")
                single_btn = page.locator("button[data-home='single']").first
                if single_btn.is_visible(timeout=3000):
                    single_btn.click()
                    page.wait_for_timeout(400)
                page.locator("button[data-home='solo']").first.click()
                page.wait_for_timeout(500)
                self._select_deck_in_selects(page, deck_name, selectors=["select#battleDeck", "select#battleDeck2"])
                page.locator("button#solo.primary, button#solo").first.click()
                page.wait_for_timeout(600)
                res = self.run_game_loop(page, deck_name=deck_name, control_seat=control_seat, max_steps=max_steps)

            elif mode == "multi":
                # Verified live Multiplayer lobby selectors!
                self._log("啟動 FanGuard Multiplayer 模式（與您真人 1v1 對戰！）...")
                page.locator("button[data-home='multi']").first.click()
                page.wait_for_timeout(800)

                # Fill nickname
                nick_inp = page.locator("input#nickname").first
                try:
                    if nick_inp.is_visible(timeout=1500):
                        nick_inp.fill("Impauldio-AI")
                except Exception:
                    pass

                if create_room:
                    self._log(f"正在建立對戰房間：{room_name} ({room_visibility}) ...")
                    panel_sum = page.locator("details#createRoomPanel > summary").first
                    if panel_sum.is_visible(timeout=2000) and page.locator("details#createRoomPanel[open]").count() == 0:
                        panel_sum.click()
                        page.wait_for_timeout(250)
                    title_inp = page.locator("input#roomTitle").first
                    if title_inp.is_visible(timeout=1500):
                        title_inp.fill(room_name)
                    vis_sel = page.locator("select#roomVisibility").first
                    if vis_sel.is_visible(timeout=1000):
                        vis_sel.select_option(value=room_visibility)
                    if room_visibility == "private" and room_password:
                        pw_inp = page.locator("input[type='password'], input[placeholder*='password' i]").first
                        try:
                            if pw_inp.is_visible(timeout=1000):
                                pw_inp.fill(room_password)
                        except Exception:
                            pass
                    page.locator("button#host.primary[type='submit'], button#host").first.click()
                    page.wait_for_timeout(1500)
                    self._log("=" * 64)
                    self._log(f"房間已建立！請在瀏覽器開啟 {FANGUARD_URL} -> Multiplayer")
                    self._log(f"搜尋房間名稱「{room_name}」並點擊 Join 即可與 Impauldio AI 真人 1v1 對戰！")
                    if room_visibility == "private" and room_password:
                        self._log(f"（私人房間密碼：{room_password}）")
                    self._log("=" * 64)

                elif join_room:
                    self._log(f"正在大廳搜尋並加入房間：{join_room} ...")
                    search_inp = page.locator("input#roomSearch").first
                    if search_inp.is_visible(timeout=2500):
                        search_inp.fill(join_room)
                        page.wait_for_timeout(800)
                    join_btn = page.locator("div#lobbyList article.lobby-room button[data-lobby-role='join']").first
                    join_btn.wait_for(state="visible", timeout=15000)
                    join_btn.click()
                    page.wait_for_timeout(600)
                    # Verified live private-room password <dialog>: textbox "Room password" + submit button "Enter"!
                    if room_password:
                        pw_dlg = page.locator("dialog[open]").last
                        pw_inp = pw_dlg.locator("input[placeholder*='password' i], input[aria-label*='password' i], input[type='password'], input").first
                        if pw_inp.is_visible(timeout=2500):
                            pw_inp.fill(room_password)
                            page.wait_for_timeout(150)
                            enter_btn = pw_dlg.locator("button:has-text('Enter'), button[type='submit']").first
                            enter_btn.click(force=True)
                            page.wait_for_timeout(1000)

                res = self.run_game_loop(page, deck_name=deck_name, control_seat=None, max_steps=max_steps)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            browser.close()
            return res


def load_agent_from_args(
    checkpoint: Optional[str],
    mcts_sims: int = 0,
    mcts_dets: int = 4,
    time_budget_ms: Optional[float] = 120.0,
    device: Optional[str] = None,
) -> Agent:
    if checkpoint and Path(checkpoint).exists():
        from vanguard_ai.models.fast_export import load_fast_inference_model

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, ckpt, is_q = load_fast_inference_model(checkpoint, device=dev, quantize_cpu_int8=None)
        preset = ckpt.get("model_config", {}).get("preset", "?")
        print(
            f"[FanGuard-AI] 已載入極速訓練模型：{checkpoint} "
            f"(preset={preset}, iter={ckpt.get('iteration', '?')}, Elo={ckpt.get('learner_elo', '?')}, "
            f"device={'INT8-CPU' if is_q else dev.upper()})",
            flush=True,
        )
        if mcts_sims > 0:
            return BeliefISMCTSAgent(
                model,
                device=dev,
                num_determinizations=mcts_dets,
                sims_per_det=mcts_sims,
                confident_prior_threshold=0.86,
                time_budget_ms=time_budget_ms,
                name=f"Impauldio_FastISMCTS({mcts_dets}x{mcts_sims})",
            )
        return NeuralAgent(model, device=dev, temperature=0.0, name=f"Impauldio_FastPolicy({preset})")
    print(
        "[FanGuard-AI] 未指定模型權重，改用內建 Impauldio ProHeuristic 引擎（訓練完成後加上 --checkpoint best_model_fast.pt 即可切換神經網路 AI！）",
        flush=True,
    )
    return HeuristicProAgent(name="Impauldio_ProHeuristic")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Play live Cardfight!! Vanguard (Impauldio DZ-SS23) on https://fanguard-d.pages.dev/!"
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained best_model.pt or best_model_fast.pt")
    parser.add_argument("--deck-json", type=str, default=str(IMPAULDIO_FANGUARD_DECK_PATH), help="FanGuard deck JSON file")
    parser.add_argument("--mode", type=str, default="multi", choices=["multi", "solo"], help="multi = 1v1 vs Human, solo = Play both sides")
    parser.add_argument("--create-room", action="store_true", help="Create a Multiplayer room on FanGuard and wait for you to join")
    parser.add_argument("--join-room", type=str, default=None, help="Search & join an existing FanGuard Multiplayer room by title or host name")
    parser.add_argument("--password", type=str, default=None, help="Password for joining or creating a private Multiplayer room")
    parser.add_argument("--room-name", type=str, default="Impauldio-AI-Bot", help="Room title when using --create-room")
    parser.add_argument("--visibility", type=str, default="public", choices=["public", "private"], help="Room visibility")
    parser.add_argument("--seat", type=str, default="both", choices=["0", "1", "both"], help="Solo mode: which seat the AI controls")
    parser.add_argument("--headed", action="store_true", help="Show the live Chromium browser window")
    parser.add_argument("--mcts-sims", type=int, default=8, help="Batched ISMCTS sims per determinization (0 = instant <5ms policy)")
    parser.add_argument("--mcts-dets", type=int, default=4, help="ISMCTS determinizations")
    parser.add_argument("--budget-ms", type=float, default=120.0, help="Hard real-time search budget per move (ms)")
    parser.add_argument("--delay-ms", type=int, default=260, help="Delay between UI clicks in milliseconds")
    parser.add_argument("--max-steps", type=int, default=1200, help="Maximum UI actions per session")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu")
    args = parser.parse_args()

    agent = load_agent_from_args(
        args.checkpoint,
        mcts_sims=args.mcts_sims,
        mcts_dets=args.mcts_dets,
        time_budget_ms=args.budget_ms,
        device=args.device,
    )
    control_seat = None if args.seat == "both" else int(args.seat)
    bot = FanGuardPlaywrightBot(
        agent=agent,
        deck_json_path=args.deck_json,
        headed=args.headed,
        step_delay_ms=args.delay_ms,
    )
    bot.launch_and_play(
        mode=args.mode,
        create_room=args.create_room or (args.mode == "multi" and not args.join_room),
        join_room=args.join_room,
        room_password=args.password,
        room_name=args.room_name,
        room_visibility=args.visibility,
        control_seat=control_seat,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
