"""Fast Cardfight Connect <-> VanguardEngine Bridge with sub-150ms Neural/Batched-ISMCTS decisions & Impauldio checklists."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from vanguard_ai.agents.base import Agent
from vanguard_ai.agents.heuristic_agent import HeuristicProAgent
from vanguard_ai.agents.ismcts import BeliefISMCTSAgent
from vanguard_ai.agents.neural_agent import NeuralAgent
from vanguard_ai.engine.cards import DEFAULT_REGISTRY
from vanguard_ai.engine.constants import (
    ACT_ACCEPT,
    ACT_ATTACK_BASE,
    ACT_CALL_BASE,
    ACT_DISCARD_HAND_BASE,
    ACT_ENERGY_DRAW,
    ACT_GUARD_HAND_BASE,
    ACT_INTERCEPT_FL,
    ACT_INTERCEPT_FR,
    ACT_MULLIGAN_BASE,
    ACT_ORDER_BASE,
    ACT_PASS,
    ACT_RIDE_DECK_BASE,
    ACT_RIDE_HAND_BASE,
    ACT_SWAP_LEFT,
    ACT_SWAP_RIGHT,
    ACT_UNIT_ACT_BASE,
    CIRCLE_BC,
    CIRCLE_BL,
    CIRCLE_BR,
    CIRCLE_FL,
    CIRCLE_FR,
    CIRCLE_NAMES,
    CIRCLE_VC,
    Phase,
    decode_attack_action,
    decode_call_action,
)
from vanguard_ai.engine.decks import DEFAULT_DECKS
from vanguard_ai.engine.game import VanguardEngine
from vanguard_ai.engine.state import GameState
from vanguard_ai.models.fast_export import load_fast_inference_model

from .controller import CFCActionStep
from .vision import CircleVisionReading

_CIRCLE_TO_CFC_ZONE: Dict[int, str] = {
    CIRCLE_VC: "VC",
    CIRCLE_FL: "FL",
    CIRCLE_FR: "FR",
    CIRCLE_BL: "BL",
    CIRCLE_BC: "BC",
    CIRCLE_BR: "BR",
}

_OPP_CIRCLE_TO_CFC_ZONE: Dict[int, str] = {
    CIRCLE_VC: "OPP_VC",
    CIRCLE_FL: "OPP_FL",
    CIRCLE_FR: "OPP_FR",
    CIRCLE_BL: "OPP_BL",
    CIRCLE_BC: "OPP_BC",
    CIRCLE_BR: "OPP_BR",
}

_BACK_BOOSTER_ZONE: Dict[int, str] = {
    CIRCLE_VC: "BC",
    CIRCLE_FL: "BL",
    CIRCLE_FR: "BR",
}


@dataclass
class CFCRecommendation:
    """Real-time AI decision + executable CFC mouse/keyboard steps + manual tabletop checklist."""

    action_id: int
    description: str
    win_prob: float
    latency_ms: float
    top_actions: List[Tuple[str, float]] = field(default_factory=list)
    belief_summary: Dict[str, float] = field(default_factory=dict)
    steps: List[CFCActionStep] = field(default_factory=list)
    manual_checklist: List[str] = field(default_factory=list)
    requires_manual_confirm: bool = False


def load_fast_cfc_agent(
    checkpoint: Optional[str] = None,
    mcts_sims: int = 12,
    mcts_dets: int = 4,
    time_budget_ms: float = 120.0,
    quantize_int8: Optional[bool] = None,
    device: Optional[str] = None,
) -> Tuple[Agent, str]:
    """Load the fastest possible Impauldio AI agent for Windows PC (auto FP32/INT8 + batched time-budgeted ISMCTS)."""
    if checkpoint and Path(checkpoint).exists():
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, ckpt, is_q = load_fast_inference_model(
            checkpoint,
            device=dev,
            quantize_cpu_int8=quantize_int8 if dev == "cpu" else False,
        )
        preset = ckpt.get("model_config", {}).get("preset", "?")
        tag = f"{preset} ({'INT8-CPU' if is_q else dev.upper()})"
        if mcts_sims > 0:
            agent: Agent = BeliefISMCTSAgent(
                model,
                device=dev,
                num_determinizations=mcts_dets,
                sims_per_det=mcts_sims,
                confident_prior_threshold=0.86,  # Fast instant-return on obvious plays (<3ms!)
                time_budget_ms=time_budget_ms,
                name=f"Impauldio_FastISMCTS[{tag}]",
            )
        else:
            agent = NeuralAgent(model, device=dev, temperature=0.0, name=f"Impauldio_FastPolicy[{tag}]")
        return agent, tag

    return HeuristicProAgent(name="Impauldio_ProHeuristic"), "ProHeuristic (<1ms)"


class CFCBridge:
    """Maintains a synchronized shadow VanguardEngine state for Cardfight Connect & emits hybrid CFC commands."""

    def __init__(
        self,
        agent: Agent,
        deck_name: str = "impauldio",
        opp_deck_name: str = "varga_dragres",
        seed: int = 42,
    ) -> None:
        self.engine = VanguardEngine(DEFAULT_REGISTRY)
        self.agent = agent
        self.deck_name = deck_name
        self.opp_deck_name = opp_deck_name
        self.rng = random.Random(seed)
        self.state: GameState = self.engine.new_game(deck_name, opp_deck_name, rng=self.rng, first_player=0)
        self.last_win_prob: float = 0.5
        self.last_belief: Dict[str, float] = {}

    def reset_match(self, going_first: bool = True) -> None:
        self.state = self.engine.new_game(
            self.deck_name,
            self.opp_deck_name,
            rng=self.rng,
            first_player=0 if going_first else 1,
        )
        self.last_win_prob = 0.5
        self.last_belief = {}

    def sync_from_vision(self, readings: Dict[str, CircleVisionReading]) -> int:
        """Apply live screen-recognized board circles into the shadow GameState. Returns count of updated slots."""
        updated = 0
        zone_to_own = {v: k for k, v in _CIRCLE_TO_CFC_ZONE.items()}
        zone_to_opp = {v: k for k, v in _OPP_CIRCLE_TO_CFC_ZONE.items()}

        for z, r in readings.items():
            if z in zone_to_own:
                slot = self.state.players[0].circles[zone_to_own[z]]
            elif z in zone_to_opp:
                slot = self.state.players[1].circles[zone_to_opp[z]]
            else:
                continue

            if not r.occupied:
                if slot.card_id >= 0 and z not in ("VC", "OPP_VC"):
                    slot.clear()
                    updated += 1
            else:
                if r.card_id >= 0 and slot.card_id != r.card_id:
                    slot.place(r.card_id)
                    updated += 1
                if slot.rested != r.rested:
                    slot.rested = r.rested
                    updated += 1
        return updated

    def sync_hand_from_names(self, card_names: list[str]) -> list[int]:
        """Synchronize shadow `players[0].hand` to real card names OCR'd from Cardfight Connect's card-info panel."""
        from vanguard_ai.fanguard.card_map import NAME_ALIAS_TO_CODE

        resolved: list[int] = []
        for raw in card_names:
            low = raw.strip().lower()
            if not low:
                continue
            matched_cid = -1
            for alias, code in NAME_ALIAS_TO_CODE.items():
                if alias in low or (len(low) >= 6 and low in alias):
                    matched_cid = self.engine.registry.by_code(code).card_id
                    break
            if matched_cid < 0:
                # Token overlap fallback across our known Impauldio deck cards
                toks = {t for t in low.replace(",", " ").replace("-", " ").split() if len(t) >= 4}
                best_score, best_code = 0, ""
                for alias, code in NAME_ALIAS_TO_CODE.items():
                    atoks = {t for t in alias.replace(",", " ").replace("-", " ").split() if len(t) >= 4}
                    ov = len(toks & atoks)
                    if ov > best_score:
                        best_score, best_code = ov, code
                if best_score >= 1 and best_code:
                    matched_cid = self.engine.registry.by_code(best_code).card_id
            if matched_cid >= 0:
                resolved.append(matched_cid)

        if resolved:
            self.state.players[0].hand = list(resolved)
        return resolved

    def adjust_automod_gauge(self, delta: int) -> int:
        p0 = self.state.players[0]
        if delta > 0:
            filler = self.engine.registry.by_code("BG_AD_VOREFRONT").card_id
            for _ in range(delta):
                p0.automod_gauge.append(filler)
                p0.xceed_order_active = True
        elif delta < 0:
            for _ in range(min(-delta, len(p0.automod_gauge))):
                p0.automod_gauge.pop()
        return len(p0.automod_gauge)

    def set_damage_counts(self, own_dmg: int, opp_dmg: int) -> None:
        filler = self.engine.registry.by_code("BG_CRIT_CLUSTER").card_id
        for pid, target in ((0, max(0, min(6, own_dmg))), (1, max(0, min(6, opp_dmg)))):
            p = self.state.players[pid]
            while len(p.damage_cards) < target:
                p.damage_cards.append(filler)
                p.damage_face_up.append(True)
            while len(p.damage_cards) > target:
                p.damage_cards.pop()
                p.damage_face_up.pop()

    def setup_guard_calculation(self, opp_attack_power: int, opp_attack_crit: int = 1, target_circle: int = CIRCLE_VC) -> None:
        """Switch shadow state into Guard Step so the AI computes exact optimal shield / PG / Blitz Barrage defense!"""
        st = self.state
        st.turn_player = 1
        st.decision_player = 0
        st.phase = Phase.GUARD
        st.battle.active = True
        st.battle.attacker_circle = CIRCLE_VC
        st.battle.target_circle = target_circle
        st.battle.guard_shield = 0
        st.battle.perfect_guarded = False
        opp_vc = st.players[1].circles[CIRCLE_VC]
        base_p = self.engine.card(opp_vc.card_id).power if opp_vc.card_id >= 0 else 13000
        opp_vc.turn_power = opp_attack_power - base_p
        opp_vc.turn_crit = max(0, opp_attack_crit - 1)

    def recommend(self) -> CFCRecommendation:
        """Compute optimal move + latency + hybrid CFC mouse/keyboard steps + Impauldio manual checklist."""
        t0 = time.perf_counter()
        st = self.state
        legal = self.engine.legal_actions(st)
        if not legal:
            return CFCRecommendation(
                action_id=ACT_PASS,
                description="目前無可執行動作（等待對手或切換階段）",
                win_prob=self.last_win_prob,
                latency_ms=0.0,
            )

        if isinstance(self.agent, NeuralAgent):
            analysis = self.agent.analyze(self.engine, st, top_k=3)
            act = analysis.action
            wp = analysis.win_prob
            top = [(desc, pr) for _, pr, desc in analysis.top_actions]
            bel = analysis.belief_summary
        elif isinstance(self.agent, BeliefISMCTSAgent):
            act = self.agent.select_action(self.engine, st, rng=self.rng)
            na = NeuralAgent(self.agent.model, device=self.agent.device, temperature=0.0)
            analysis = na.analyze(self.engine, st, top_k=3)
            wp = analysis.win_prob
            top = [(desc, pr) for _, pr, desc in analysis.top_actions]
            bel = analysis.belief_summary
        else:
            act = self.agent.select_action(self.engine, st, rng=self.rng)
            wp = self.last_win_prob
            top = [(self.engine.describe_action(st, act), 1.0)]
            bel = self.last_belief

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.last_win_prob = wp
        self.last_belief = bel

        desc = self.engine.describe_action(st, act)
        steps, checklist, needs_manual = self._compile_cfc_steps(st, act)
        return CFCRecommendation(
            action_id=act,
            description=desc,
            win_prob=wp,
            latency_ms=latency_ms,
            top_actions=top,
            belief_summary=bel,
            steps=steps,
            manual_checklist=checklist,
            requires_manual_confirm=needs_manual,
        )

    def apply_action(self, action_id: int) -> None:
        if not self.state.is_terminal and action_id in self.engine.legal_actions(self.state):
            self.engine.step(self.state, action_id, rng=self.rng)

    def _compile_cfc_steps(
        self,
        st: GameState,
        act: int,
    ) -> Tuple[List[CFCActionStep], List[str], bool]:
        """Translate a VanguardEngine action into executable CFC shortcuts + clear manual checklist."""
        p0 = st.players[0]
        hand_n = max(1, len(p0.hand))
        steps: List[CFCActionStep] = []
        checklist: List[str] = []
        needs_manual = False

        if ACT_RIDE_HAND_BASE <= act < ACT_CALL_BASE:
            h = act - ACT_RIDE_HAND_BASE
            cname = self.engine.card(p0.hand[h]).name if h < len(p0.hand) else f"Hand[{h}]"
            steps.append(
                CFCActionStep(
                    kind="drag",
                    params={"src": {"hand_index": h, "hand_size": hand_n}, "dst": "VC"},
                    label=f"從手牌拖曳《{cname}》至 (VC) 完成 Ride / Persona Ride",
                )
            )
            if "Impauldio" in cname:
                checklist.append("Persona Ride：記得抽 1 張牌，並給前排全體 +10,000 Power！")

        elif ACT_RIDE_DECK_BASE <= act < ACT_RIDE_HAND_BASE:
            h = act - ACT_RIDE_DECK_BASE
            cname = self.engine.card(p0.hand[h]).name if h < len(p0.hand) else f"Hand[{h}]"
            steps.append(
                CFCActionStep(
                    kind="drag",
                    params={"src": {"hand_index": h, "hand_size": hand_n}, "dst": "DROP"},
                    label=f"拖曳《{cname}》至 Drop 支付 Ride Deck 費用",
                )
            )
            steps.append(
                CFCActionStep(
                    kind="drag",
                    params={"src": "RIDE_DECK", "dst": "VC"},
                    label="從 Ride Deck 拖曳下一階單位至 (VC)",
                )
            )
            checklist.append(f"棄置《{cname}》從 Ride Deck 升級：")
            if "Croodelio" in cname or "Crudelio" in cname:
                checklist.append("• 觸發 Crudelio：檢視牌頂 7 張，將 1 張非 Regalis 的 G3+ 加入手牌並洗牌！")
            if "Brec" in cname or "Brek" in cname:
                checklist.append("• 觸發 Brek Zaalt：磨牌頂 1 張 -> 抽 1 張並 Soul-Charge 1！")
            checklist.append("• Inno Progrett 升級時由 Toolbox 置入《SYSTEM CODE: X-ceed》；Dras Evolia 升級時將牌頂 1 張放入 AutoMOD Gauge！")
            needs_manual = True

        elif ACT_CALL_BASE <= act < ACT_ORDER_BASE:
            h, rc = decode_call_action(act)
            cname = self.engine.card(p0.hand[h]).name if h < len(p0.hand) else f"Hand[{h}]"
            dst_zone = _CIRCLE_TO_CFC_ZONE[rc]
            steps.append(
                CFCActionStep(
                    kind="drag",
                    params={"src": {"hand_index": h, "hand_size": hand_n}, "dst": dst_zone},
                    label=f"拖曳《{cname}》Call 至 {dst_zone}",
                )
            )
            if "Headway" in cname:
                checklist.append("Headway Router 登場：>=1 Gauge 時可 EB3 看牌頂 5 張 Call 1 張異名單位！")
                needs_manual = True
            elif "Veardol" in cname:
                checklist.append("Veardol Heady 登場：>=2 Gauge 時可 SB2 抽 1 張！")

        elif ACT_ORDER_BASE <= act < ACT_ENERGY_DRAW:
            h = act - ACT_ORDER_BASE
            cname = self.engine.card(p0.hand[h]).name if h < len(p0.hand) else f"Hand[{h}]"
            steps.append(
                CFCActionStep(
                    kind="drag",
                    params={"src": {"hand_index": h, "hand_size": hand_n}, "dst": "ORDER_ZONE"},
                    label=f"打出指令卡《{cname}》至 Order Zone",
                )
            )
            if "Shroud" in cname:
                checklist.append("Shroud in Darkness：若本回合未從 Ride Deck 升級則免費（否則 CB1），從墓地復活最多 2 張異名非守護者（Grade 和 <= VG）！")
            needs_manual = True

        elif act == ACT_ENERGY_DRAW:
            steps.append(CFCActionStep(kind="right_click", params={"target": "ENERGY_CREST"}, label="Energy Crest 扣除 7 Energy"))
            checklist.append("Energy Generator EB7：點擊 Energy -7 並從牌組抽 1 張！")
            needs_manual = True

        elif ACT_UNIT_ACT_BASE <= act < ACT_ATTACK_BASE:
            circ = act - ACT_UNIT_ACT_BASE
            z = _CIRCLE_TO_CFC_ZONE[circ]
            slot = p0.circles[circ]
            cname = self.engine.card(slot.card_id).name if slot.card_id >= 0 else z
            gauges = len(p0.automod_gauge)
            if "Impauldio" in cname and not p0.impauldio_act_used:
                front_buff = 5000 * ((gauges + 1) // 2)
                checklist = [
                    "發動《Destined One of Exceedance, Impauldio》[ACT]：",
                    "1. 右鍵翻面 1 張傷害區（CB1；若 Drop/Gauge 有 Brek Zaalt 可移除自身免費！）",
                    "2. 從 Drop 區拖曳 1 張卡至 AutoMOD Gauge（優先選《Ad Vorefront》→ VG 額外 +5k/+10k！）",
                    "3. 右鍵 Deck → View Top 5，選 1 張 G3 以下 Call 至空 (RC)",
                    f"4. 幫前排全體加上 +{front_buff:,} Power（每 2 張 AutoMOD Gauge +5,000）",
                ]
            elif "Impauldio" in cname:
                checklist = [
                    "⚡ 發動《Impauldio》Divine Skill（一場限一次！）：",
                    "1. 翻面 1 張傷害區 (CB1) 並從手牌棄 1 張卡至 Drop",
                    "2. 本回合 (VC) 獲得 Critical +1 與 Drive +2（四判 Quadruple Drive！）",
                ]
            else:
                checklist = [f"發動 {z}《{cname}》起動效果 [ACT]"]
            steps.append(CFCActionStep(kind="manual", label=checklist[0]))
            needs_manual = True

        elif ACT_ATTACK_BASE <= act < ACT_GUARD_HAND_BASE:
            atk_c, tgt_c, boost = decode_attack_action(act)
            atk_z = _CIRCLE_TO_CFC_ZONE[atk_c]
            tgt_z = _OPP_CIRCLE_TO_CFC_ZONE[tgt_c]
            boost_z = _BACK_BOOSTER_ZONE.get(atk_c) if boost else None
            steps.append(
                CFCActionStep(
                    kind="ping_attack",
                    params={"attacker": atk_z, "target": tgt_z, "boost_zone": boost_z},
                    label=f"Space 標記攻擊：{atk_z}{' (+Boost ' + boost_z + ')' if boost_z else ''} → {tgt_z}",
                )
            )
            atk_slot = p0.circles[atk_c]
            if atk_slot.card_id >= 0 and "Veardol" in self.engine.card(atk_slot.card_id).name and not boost:
                checklist.append("🔥 Veardol Heady 首戰不支援！戰鬥結束後 CB1 將自身重置（Stand）進行第 4 擊！")
            if atk_c == CIRCLE_VC:
                checklist.append("右鍵 Rest 攻擊單位（及 Boost 單位）→ 等對手防禦後右鍵 Deck 執行 Drive Check！")

        elif ACT_GUARD_HAND_BASE <= act < ACT_DISCARD_HAND_BASE:
            h = act - ACT_GUARD_HAND_BASE
            cname = self.engine.card(p0.hand[h]).name if h < len(p0.hand) else f"Hand[{h}]"
            if "Barrage" in cname or "Sanctitude" in cname:
                steps.append(
                    CFCActionStep(
                        kind="drag",
                        params={"src": {"hand_index": h, "hand_size": hand_n}, "dst": "ORDER_ZONE"},
                        label=f"打出 Blitz Order《{cname}》",
                    )
                )
                if "Barrage" in cname:
                    checklist.append("Fluctuate Buster Barrage：從墓地 Call 最多 2 張異名 G2+ 至 (GC)（優先 Nebula Invoke 20k 盾！）+ 被攻單位 +10,000！")
                else:
                    checklist.append("Elementaria Sanctitude：對手有 Triple Drive 免棄牌，否則棄 1 張手牌，完全防禦並移除本卡！")
                needs_manual = True
            else:
                steps.append(
                    CFCActionStep(
                        kind="hover_key",
                        params={"target": {"hand_index": h, "hand_size": hand_n}, "key": "g"},
                        label=f"按 G 鍵將《{cname}》移至 Guardian Circle 防禦",
                    )
                )

        elif act in (ACT_INTERCEPT_FL, ACT_INTERCEPT_FR):
            z = "FL" if act == ACT_INTERCEPT_FL else "FR"
            steps.append(
                CFCActionStep(
                    kind="hover_key",
                    params={"target": z, "key": "g"},
                    label=f"按 G 鍵讓 {z} 執行 Intercept 截擊防禦",
                )
            )

        elif act == ACT_SWAP_LEFT:
            steps.append(CFCActionStep(kind="drag", params={"src": "FL", "dst": "BL"}, label="交換左列 FL <-> BL"))
        elif act == ACT_SWAP_RIGHT:
            steps.append(CFCActionStep(kind="drag", params={"src": "FR", "dst": "BR"}, label="交換右列 FR <-> BR"))

        elif act == ACT_PASS:
            if st.phase in (Phase.RIDE, Phase.MAIN, Phase.BATTLE_SELECT):
                steps.append(
                    CFCActionStep(
                        kind="key",
                        params={"key": "right"},
                        label="按右方向鍵 (→) 進入下一個階段",
                    )
                )
            elif st.phase == Phase.GUARD:
                checklist.append("防禦完畢（或 No Guard）：若未擋下請右鍵 Deck 執行 Damage Check；對手回合受傷記得觸發 X-ceed 放 1 張進 AutoMOD Gauge + VG +5,000！")
            elif st.phase == Phase.MULLIGAN:
                checklist.append("完成 Mulligan 起手換牌！")

        else:
            checklist.append(self.engine.describe_action(st, act))
            steps.append(CFCActionStep(kind="manual", label=checklist[0]))
            needs_manual = True

        return steps, checklist, needs_manual

    def format_impauldio_decklist_text(self) -> str:
        """Return a clean human/CFC-readable 54-card Impauldio DZ-SS23 decklist for quick copy/reference."""
        spec = DEFAULT_DECKS[self.deck_name]
        lines = ["=== Ride Deck (4) + Energy Generator ==="]
        for cid in spec.ride_deck_ids:
            c = self.engine.card(cid)
            lines.append(f"1x G{c.grade} {c.name}")
        lines.append("\n=== Main Deck (50) ===")
        counts: Dict[int, int] = {}
        for cid in spec.main_deck_ids:
            counts[cid] = counts.get(cid, 0) + 1
        for cid, cnt in counts.items():
            c = self.engine.card(cid)
            lines.append(f"{cnt}x G{c.grade} {c.name}")
        return "\n".join(lines)


def inspect_cfcr_replay(replay_path: str | Path) -> Dict[str, Any]:
    """Inspect a Cardfight Connect `.cfcr` replay file safely (supports JSON or UTF-8 text logs)."""
    p = Path(replay_path)
    if not p.exists():
        return {"exists": False, "error": f"找不到戰報檔案：{p}"}
    raw = p.read_bytes()
    info: Dict[str, Any] = {"exists": True, "path": str(p), "size_bytes": len(raw)}
    try:
        text = raw.decode("utf-8")
        parsed = json.loads(text)
        info["format"] = "json"
        if isinstance(parsed, dict):
            info["keys"] = list(parsed.keys())[:20]
            for k in ("actions", "events", "moves", "turns", "log"):
                if k in parsed and isinstance(parsed[k], list):
                    info["event_count"] = len(parsed[k])
                    break
        elif isinstance(parsed, list):
            info["event_count"] = len(parsed)
    except Exception:
        # Handle compressed or line-delimited CFC replay formats cleanly
        text_preview = raw[:400].decode("utf-8", errors="ignore")
        lines = [ln for ln in text_preview.splitlines() if ln.strip()]
        info["format"] = "binary_or_custom"
        info["preview_lines"] = lines[:8]
    return info
