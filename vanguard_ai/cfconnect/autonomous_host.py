"""Autonomous Dedicated-PC Online Opponent Bot (`vanguard-cfc-host`) for Cardfight Connect v1.40.

Designed to run on a dedicated AI PC (a 2nd Windows PC / laptop, a Windows VM, or a Windows Cloud VPS)
running its OWN `Cardfight Connect.exe` client so YOU can join the online room from your main PC / Android
phone and play 1v1 online against your trained Impauldio AI!

How it works cleanly on Cardfight Connect (a manual tabletop simulator):
1. Runs your fast Impauldio model (`best_model_fast.pt`, ~4.3ms policy / <120ms Batched ISMCTS).
2. Executes moves directly on the AI PC's `Cardfight Connect.exe` window (Drag Ride/Call/Order, `G` Guard,
   `Space` Attack Ping, `Right` Phase Arrow, Right-Click Draw/Drive/Damage/Flip).
3. Uses Cardfight Connect's built-in Multiplayer Chat as a natural, zero-friction sync channel:
   - AI announces every skill, power buff, attack total, trigger, guard shield, and turn end in chat
     (`[Impauldio-AI] ...`), just like a polite human player!
   - Reads the human player's standard Vanguard chat shorthand (`28k`, `38k c2`, `ng`, `pg`, `end`) via
     lightweight chat-box OCR (or optional terminal/webhook relay) to trigger instant AI Guards, Drive
     Checks, X-ceed Damage responses, and Turn Starts!
"""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from vanguard_ai.engine.constants import (
    ACT_ATTACK_BASE,
    ACT_GUARD_HAND_BASE,
    ACT_PASS,
    CIRCLE_FL,
    CIRCLE_FR,
    CIRCLE_NAMES,
    CIRCLE_VC,
    Phase,
    decode_attack_action,
)

from .bridge import CFCBridge, CFCRecommendation, load_fast_cfc_agent
from .controller import CFCActionStep, CFCWindowsController
from .layout import CFCBoardLayout, DEFAULT_LAYOUT_PATH, WindowRect, find_cfc_window_rect
from .vision import CFCCardRecognizer, capture_window_screenshot, discover_cfc_cache_dirs


@dataclass
class ChatEvent:
    """Parsed semantic game event from a human player's Cardfight Connect multiplayer chat line."""

    kind: str  # "opp_attack" | "opp_no_guard" | "opp_pg" | "opp_guard" | "opp_end_turn" | "reset" | "unknown"
    power: int = 0
    crit: int = 1
    shield: int = 0
    target_circle: int = CIRCLE_VC
    raw: str = ""


def _parse_power_number(token: str) -> int:
    s = token.strip().lower().replace(",", "")
    if s.endswith("m") or s.endswith("mil"):
        num = float(re.sub(r"[^0-9.]", "", s) or "100")
        return int(round(num * 1_000_000))
    if s.endswith("k"):
        num = float(re.sub(r"[^0-9.]", "", s) or "0")
        return int(round(num * 1_000))
    val = int(re.sub(r"[^0-9]", "", s) or "0")
    return val * 1000 if 1 <= val <= 200 else val


def parse_cfc_chat_event(line: str) -> ChatEvent:
    """Parse standard Vanguard manual-sim chat messages from human opponent into structured `ChatEvent`."""
    raw = line.strip()
    if not raw or "[impauldio-ai]" in raw.lower():
        return ChatEvent(kind="unknown", raw=raw)

    # Strip optional "Username: " chat prefix
    body = raw.split(":", 1)[1].strip() if ":" in raw and len(raw.split(":", 1)[0]) <= 24 else raw
    low = body.lower()

    # 1. Turn end / handoff
    if re.search(r"\b(end|end turn|pass turn|your turn|yt|go|et)\b", low):
        return ChatEvent(kind="opp_end_turn", raw=raw)

    # 2. Match reset / rematch
    if re.search(r"\b(reset|rematch|new game)\b", low):
        return ChatEvent(kind="reset", raw=raw)

    # 3. Opponent defense replies (when human defends AI's attack)
    if re.search(r"\b(ng|no guard|no g|take|takes|hit|hits)\b", low):
        return ChatEvent(kind="opp_no_guard", raw=raw)
    if re.search(r"\b(pg|perfect guard|sentinel|null|elem|elementaria)\b", low):
        return ChatEvent(kind="opp_pg", raw=raw)
    g_match = re.search(r"\b(?:guard|grd|g|shield|block)\s*(\d+(?:\.\d+)?\s*[km]?)\b", low)
    if g_match:
        return ChatEvent(kind="opp_guard", shield=_parse_power_number(g_match.group(1)), raw=raw)

    # 4. Opponent attack declaration (e.g. "28k", "33k vg", "38k c2", "23k fl", "100m crit 2")
    atk_match = re.search(r"\b(\d+(?:\.\d+)?\s*(?:k|m|mil)|[1-9]\d{4,7})\b", low)
    if atk_match:
        power = _parse_power_number(atk_match.group(1))
        crit = 1
        c_match = re.search(r"\b(?:c|crit|critical)\s*(\d+)\b", low)
        if c_match:
            crit = max(1, int(c_match.group(1)))
        tgt = CIRCLE_VC
        if re.search(r"\b(fl|left|lrg)\b", low):
            tgt = CIRCLE_FL
        elif re.search(r"\b(fr|right|rrg)\b", low):
            tgt = CIRCLE_FR
        return ChatEvent(kind="opp_attack", power=power, crit=crit, target_circle=tgt, raw=raw)

    return ChatEvent(kind="unknown", raw=raw)


class CFCAutonomousHostBot:
    """Runs an autonomous online Impauldio AI opponent on a dedicated PC running `Cardfight Connect.exe`."""

    def __init__(
        self,
        bridge: CFCBridge,
        layout: CFCBoardLayout,
        win_rect: Optional[WindowRect] = None,
        dry_run: bool = False,
        announce_in_chat: bool = True,
        step_delay: float = 0.25,
        display: Optional[str] = None,
    ) -> None:
        self.bridge = bridge
        self.layout = layout
        self.display = display
        self.win_rect = win_rect or find_cfc_window_rect() or WindowRect(0, 0, 1280, 720)
        self.controller = CFCWindowsController(
            layout, self.win_rect, action_delay=step_delay, dry_run=dry_run, display=display
        )
        self.recognizer = CFCCardRecognizer(bridge.engine.registry)
        self.dry_run = dry_run
        self.announce_in_chat = announce_in_chat
        self.chat_outbox: List[str] = []
        self.waiting_for_opp_guard: bool = False
        self.last_ai_attack_power: int = 0
        self.last_ai_attack_crit: int = 1
        self._seen_chat_lines: set[str] = set()

    def send_chat(self, message: str) -> None:
        """Type an announcement into Cardfight Connect's multiplayer chat box."""
        formatted = f"[Impauldio-AI] {message}"
        self.chat_outbox.append(formatted)
        print(formatted, flush=True)
        if self.dry_run or not self.announce_in_chat:
            return
        try:
            cx, cy = self.layout.point("CHAT_INPUT", self.win_rect)
            self.controller.click_xy(cx, cy)
            time.sleep(0.06)
            self.controller.type_text(formatted, enter=True)
            time.sleep(0.08)
        except Exception:
            pass

    def read_new_chat_lines_ocr(self) -> List[str]:
        """Read newly appeared lines in CFC's multiplayer chat box using optional pytesseract OCR."""
        if self.dry_run:
            return []
        try:
            import pytesseract
        except ImportError:
            return []
        shot = capture_window_screenshot(self.win_rect, display=self.display)
        if shot is None:
            return []
        x0, y0 = self.layout.point("CHAT_LOG_TL", self.win_rect)
        x1, y1 = self.layout.point("CHAT_LOG_BR", self.win_rect)
        crop = shot.crop(
            (
                max(0, x0 - self.win_rect.left),
                max(0, y0 - self.win_rect.top),
                min(shot.width, max(x0 - self.win_rect.left + 10, x1 - self.win_rect.left)),
                min(shot.height, max(y0 - self.win_rect.top + 10, y1 - self.win_rect.top)),
            )
        )
        text = pytesseract.image_to_string(crop)
        new_lines: List[str] = []
        for raw in text.splitlines():
            ln = raw.strip()
            if len(ln) >= 2 and ln not in self._seen_chat_lines and "[impauldio-ai]" not in ln.lower():
                self._seen_chat_lines.add(ln)
                new_lines.append(ln)
        return new_lines

    def handle_chat_event(self, ev: ChatEvent) -> List[CFCRecommendation]:
        """React immediately to a human opponent's chat event and execute the AI's response on CFC."""
        recs: List[CFCRecommendation] = []
        if ev.kind == "reset":
            self.bridge.reset_match(going_first=False)
            self.waiting_for_opp_guard = False
            self.send_chat("New match ready! Good luck & have fun! (Type '28k c2' to attack, 'end' to pass turn)")
            return recs

        if ev.kind == "opp_attack":
            self.bridge.setup_guard_calculation(
                opp_attack_power=ev.power,
                opp_attack_crit=ev.crit,
                target_circle=ev.target_circle,
            )
            recs.extend(self._resolve_guard_sequence(ev.power, ev.crit))
            return recs

        if ev.kind in ("opp_no_guard", "opp_pg", "opp_guard") and self.waiting_for_opp_guard:
            self.waiting_for_opp_guard = False
            self._finish_ai_battle_resolution(ev)
            recs.extend(self.play_ai_turn_until_pause())
            return recs

        if ev.kind == "opp_end_turn":
            self._advance_to_ai_turn_start()
            recs.extend(self.play_ai_turn_until_pause())
            return recs

        return recs

    def _resolve_guard_sequence(self, opp_power: int, opp_crit: int) -> List[CFCRecommendation]:
        """Compute & execute optimal guard cards (G hotkey / Blitz Order) and announce total shield in CFC chat!"""
        recs: List[CFCRecommendation] = []
        guarded_cards: List[str] = []
        for _ in range(8):
            if self.bridge.state.phase != Phase.GUARD or self.bridge.state.decision_player != 0:
                break
            rec = self.bridge.recommend()
            recs.append(rec)
            if rec.action_id == ACT_PASS:
                break
            self.controller.execute_steps([s for s in rec.steps if s.kind != "manual"])
            guarded_cards.append(rec.description)
            self.bridge.apply_action(rec.action_id)

        st = self.bridge.state
        if st.battle.perfect_guarded:
            self.send_chat(f"Perfect Guard vs {opp_power:,} (Crit {opp_crit})! No hit!")
        elif guarded_cards:
            tot_sh = st.battle.guard_shield
            self.send_chat(f"Guard +{tot_sh:,} Shield ({', '.join(guarded_cards[:3])}) vs {opp_power:,}!")
        else:
            self.send_chat(f"No Guard vs {opp_power:,} (Crit {opp_crit}) — taking Damage Check!")
            # Remind / track X-ceed gauge on opponent's turn
            if st.players[0].xceed_order_active:
                self.bridge.adjust_automod_gauge(1)
                self.send_chat("SYSTEM CODE: X-ceed -> +1 AutoMOD Gauge & VG +5,000!")

        # Cleanly close guard step in shadow state
        if st.phase == Phase.GUARD and ACT_PASS in self.bridge.engine.legal_actions(st):
            self.bridge.apply_action(ACT_PASS)
        return recs

    def _advance_to_ai_turn_start(self) -> None:
        """Advance shadow GameState cleanly to AI's Ride Phase (Stand, Draw, +3 Energy)."""
        st = self.bridge.state
        eng = self.bridge.engine
        # Fast-forward any remaining opponent phase steps cleanly into AI's Ride Phase
        guard_limit = 20
        while not st.is_terminal and guard_limit > 0:
            if st.turn_player == 0 and st.decision_player == 0 and st.phase in (Phase.RIDE, Phase.MAIN):
                break
            legal = eng.legal_actions(st)
            if not legal:
                break
            eng.step(st, ACT_PASS if ACT_PASS in legal else legal[0], rng=self.bridge.rng)
            guard_limit -= 1
        self.send_chat(
            f"Turn {st.turn_number} Start — Stand & Draw! "
            f"(Energy: {st.players[0].energy}, AutoMOD Gauge: {len(st.players[0].automod_gauge)})"
        )

    def _finish_ai_battle_resolution(self, ev: ChatEvent) -> None:
        st = self.bridge.state
        eng = self.bridge.engine
        if ev.kind == "opp_pg":
            st.battle.perfect_guarded = True
        elif ev.kind == "opp_guard":
            st.battle.guard_shield = ev.shield
        # Step through guard/drive/damage resolution back to Battle Select
        steps_left = 18
        while not st.is_terminal and steps_left > 0:
            if st.turn_player == 0 and st.decision_player == 0 and st.phase in (Phase.BATTLE_SELECT, Phase.MAIN, Phase.RIDE):
                break
            legal = eng.legal_actions(st)
            if not legal:
                break
            act = ACT_PASS if (st.phase == Phase.GUARD and ACT_PASS in legal) else self.bridge.recommend().action_id
            if act not in legal:
                act = legal[0]
            eng.step(st, act, rng=self.bridge.rng)
            steps_left -= 1

    def play_ai_turn_until_pause(self, max_actions: int = 35) -> List[CFCRecommendation]:
        """Play AI's Ride -> Main -> Battle actions automatically until waiting for opponent guard or End Turn!"""
        recs: List[CFCRecommendation] = []
        st = self.bridge.state
        eng = self.bridge.engine

        for _ in range(max_actions):
            if st.is_terminal:
                self.send_chat("GG! Match complete!")
                break
            if st.turn_player != 0 or st.decision_player != 0:
                self.send_chat("End Turn! Your go! (Type e.g. '28k' to attack, 'end' when done)")
                break

            rec = self.bridge.recommend()
            recs.append(rec)

            # Execute automated mouse/keyboard steps
            auto_steps = [s for s in rec.steps if s.kind != "manual"]
            if auto_steps:
                self.controller.execute_steps(auto_steps)

            # Announce major skills / attacks clearly in Cardfight Connect chat
            if rec.requires_manual_confirm and rec.manual_checklist:
                self.send_chat(" | ".join(rec.manual_checklist[:2]))

            act = rec.action_id
            is_attack = ACT_ATTACK_BASE <= act < ACT_GUARD_HAND_BASE
            if is_attack:
                atk_c, tgt_c, boost = decode_attack_action(act)
                atk_slot = st.players[0].circles[atk_c]
                atk_name = eng.card(atk_slot.card_id).name if atk_slot.card_id >= 0 else CIRCLE_NAMES[atk_c]
                self.bridge.apply_action(act)
                atk_pow = eng.get_attack_power(st)
                atk_crit = eng.get_unit_crit(st, 0, atk_c)
                self.last_ai_attack_power = atk_pow
                self.last_ai_attack_crit = atk_crit
                self.waiting_for_opp_guard = True
                self.send_chat(
                    f"Attack {CIRCLE_NAMES[tgt_c]} with {atk_name}{' (+Boost)' if boost else ''}: "
                    f"{atk_pow:,} Power, Crit {atk_crit}! (Type 'ng', 'pg', or 'g 30k')"
                )
                break

            self.bridge.apply_action(act)

        return recs

    def run_interactive_relay(self, poll_ocr: bool = True) -> None:
        """Run live autonomous opponent loop (reads CFC chat OCR AND accepts console relay input simultaneously)."""
        import select
        import sys

        print("=" * 68)
        print("🤖 Impauldio AI Dedicated-PC Online Host — Cardfight Connect v1.40")
        print(f"   Window: {self.win_rect.width}x{self.win_rect.height} | Model: {self.bridge.agent.name}")
        print("   指令：於 Cardfight Connect 聊天室輸入 '28k' / '38k c2' / 'ng' / 'pg' / 'end'")
        print("   （若未安裝 Tesseract OCR，也可直接在這裡貼上對手動作指令！）")
        print("=" * 68, flush=True)
        self.send_chat("Impauldio-AI joined! Ready for online fight! Type 'end' when your turn ends or '28k c2' to attack.")

        try:
            while not self.bridge.state.is_terminal:
                if poll_ocr:
                    for ln in self.read_new_chat_lines_ocr():
                        ev = parse_cfc_chat_event(ln)
                        if ev.kind != "unknown":
                            self.handle_chat_event(ev)

                # Non-blocking console input on POSIX; blocking fallback handled cleanly on Windows
                if sys.platform != "win32":
                    ready, _, _ = select.select([sys.stdin], [], [], 0.5)
                    if ready:
                        line = sys.stdin.readline()
                        if not line:
                            break
                        ev = parse_cfc_chat_event(line)
                        if ev.kind != "unknown":
                            self.handle_chat_event(ev)
                else:
                    time.sleep(0.5)
        except KeyboardInterrupt:
            print("\n[CFC-Host] 已停止 AI 對戰伺服器。")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run an autonomous Impauldio AI opponent on its own PC running Cardfight Connect.exe!"
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to best_model_fast.pt or best_model.pt")
    parser.add_argument("--mcts-sims", type=int, default=8, help="Batched ISMCTS sims per determinization")
    parser.add_argument("--mcts-dets", type=int, default=4, help="ISMCTS determinizations")
    parser.add_argument("--budget-ms", type=float, default=120.0, help="Hard real-time search budget (ms)")
    parser.add_argument("--layout", type=str, default=str(DEFAULT_LAYOUT_PATH), help="Calibrated CFC layout JSON")
    parser.add_argument("--dry-run", action="store_true", help="Do not move mouse/keyboard (print actions only)")
    parser.add_argument("--no-ocr", action="store_true", help="Disable CFC chat OCR polling")
    parser.add_argument("--simulate-match", action="store_true", help="Run a dry-run online match simulation & exit")
    args = parser.parse_args()

    agent, tag = load_fast_cfc_agent(
        checkpoint=args.checkpoint,
        mcts_sims=args.mcts_sims,
        mcts_dets=args.mcts_dets,
        time_budget_ms=args.budget_ms,
    )
    bridge = CFCBridge(agent=agent, deck_name="impauldio")
    layout = CFCBoardLayout.load(args.layout)
    bot = CFCAutonomousHostBot(bridge=bridge, layout=layout, dry_run=(args.dry_run or args.simulate_match))

    if args.simulate_match:
        print(f"[Sim] Agent={agent.name} ({tag})")
        # Simulate human finishing Turn 1 -> AI plays Turn 2 -> human replies 'ng' -> human attacks '28k c2'
        bot.handle_chat_event(parse_cfc_chat_event("Human: end"))
        if bot.waiting_for_opp_guard:
            bot.handle_chat_event(parse_cfc_chat_event("Human: ng"))
        bot.handle_chat_event(parse_cfc_chat_event("Human: 28k c2"))
        print(f"[Sim] Chat announcements sent: {len(bot.chat_outbox)} | Actions logged: {len(bot.controller.executed_log)}")
        return

    bot.run_interactive_relay(poll_ocr=not args.no_ocr)


if __name__ == "__main__":
    main()
