"""Lossless DOM-snapshot <-> VanguardEngine GameState bridge for https://fanguard-d.pages.dev/."""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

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
    ACT_REVIVE_BASE,
    ACT_RIDE_DECK_BASE,
    ACT_RIDE_HAND_BASE,
    ACT_SWAP_LEFT,
    ACT_SWAP_RIGHT,
    ACT_TARGET_OPP_BASE,
    ACT_TARGET_OWN_BASE,
    ACT_UNIT_ACT_BASE,
    ACTION_SPACE_SIZE,
    BACK_RG_CIRCLES,
    CIRCLE_BC,
    CIRCLE_BL,
    CIRCLE_BR,
    CIRCLE_FL,
    CIRCLE_FR,
    CIRCLE_NAMES,
    CIRCLE_VC,
    CardKind,
    FRONT_CIRCLES,
    FRONT_RG_CIRCLES,
    MAX_HAND_SLOTS,
    MAX_REVIVE_CANDIDATES,
    NUM_CIRCLES,
    Nation,
    Phase,
    TriggerType,
    decode_attack_action,
    decode_call_action,
)
from vanguard_ai.engine.decks import DEFAULT_DECKS
from vanguard_ai.engine.game import VanguardEngine
from vanguard_ai.engine.state import GameState, PendingSkill, PlayerState

from .card_map import CIRCLE_TO_FG_SLOT, FG_SLOT_TO_CIRCLE, resolve_fanguard_card_id


@dataclass
class CircleSnapshot:
    fg_slot: int                 # 0..5 in FanGuard DOM
    occupied: bool = False
    fg_id: str = ""
    uid: str = ""
    name: str = ""
    grade: int = 0
    power: int = 0
    crit: int = 1
    drive: int = 1
    rested: bool = False
    selected: bool = False
    legal_target: bool = False
    effect_target: bool = False
    trigger_candidate: bool = False
    has_ability: bool = False
    can_intercept: bool = False
    trigger_confirm_kind: str = ""  # "power" | "critical" | "heal" | "confirm" | ""


@dataclass
class HandCardSnapshot:
    index: int
    uid: str
    fg_id: str
    name: str
    grade: int = 0
    selected: bool = False
    playable: bool = True
    effect_target: bool = False


@dataclass
class DialogOptionSnapshot:
    value: str                   # button[data-choice] or button[value]
    label: str
    fg_id: str = ""
    is_effect_target: bool = False
    selected: bool = False
    disabled: bool = False


@dataclass
class PlayerSnapshot:
    seat: int                    # 0 or 1
    circles: List[CircleSnapshot] = field(default_factory=list)
    energy: int = 0
    crest_active: bool = False
    energy_draw_ready: bool = False
    damage_fg_ids: List[str] = field(default_factory=list)
    damage_face_up: List[bool] = field(default_factory=list)
    damage_pick_uids: List[str] = field(default_factory=list)
    soul_count: int = 0
    deck_count: int = 40
    ride_deck_count: int = 3
    drop_count: int = 0
    drop_fg_ids: List[str] = field(default_factory=list)
    bind_count: int = 0
    hand_count: int = 5
    xceed_active: bool = False
    automod_gauge_count: int = 0
    automod_gauge_fg_ids: List[str] = field(default_factory=list)
    deck_click_needed: bool = False


@dataclass
class FanGuardSnapshot:
    """Complete lossless DOM state scraped from https://fanguard-d.pages.dev/."""

    in_game: bool = False
    game_over: bool = False
    winner_text: str = ""
    my_seat: int = 0             # 0 (P1) or 1 (P2) — bottom player perspective
    turn_number: int = 1
    turn_owner: int = 0          # 0 or 1
    phase_name: str = ""         # "mulligan" | "ride" | "main" | "battle" | "guard" | "end"
    prompt_title: str = ""
    prompt_message: str = ""
    my_player: PlayerSnapshot = field(default_factory=lambda: PlayerSnapshot(seat=0))
    opp_player: PlayerSnapshot = field(default_factory=lambda: PlayerSnapshot(seat=1))
    hand: List[HandCardSnapshot] = field(default_factory=list)

    # Action / phase dock availability
    mulligan_go_visible: bool = False
    ride_go_visible: bool = False
    ride_go_enabled: bool = False
    hand_order_go_visible: bool = False
    guard_ok_visible: bool = False
    guard_shield: int = 0
    guardian_count: int = 0
    phase_steps_enabled: List[str] = field(default_factory=list)  # e.g. ["main", "battle", "end"]

    # Active battle / targeting info
    attacker_fg_slot: int = -1
    target_fg_slot: int = -1

    # Open modal / menu states
    dialog_open: bool = False
    dialog_title: str = ""
    dialog_message: str = ""
    dialog_kind: str = ""        # "boost" | "eb7" | "auto_order" | "choice_yes_no" | "choice_pick" | "other"
    dialog_options: List[DialogOptionSnapshot] = field(default_factory=list)
    dialog_has_confirm: bool = False
    dialog_confirm_enabled: bool = False
    dialog_has_decline: bool = False
    dialog_has_none: bool = False

    # Ability menu open on a circle
    ability_menu_open: bool = False
    ability_items: List[Dict[str, str]] = field(default_factory=list)  # [{"id": ..., "slot": ..., "label": ...}]

    # Raw action bar buttons inside #requiredPrompt #actions
    prompt_decline_visible: bool = False

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> FanGuardSnapshot:
        def _parse_circle(cd: Dict[str, Any]) -> CircleSnapshot:
            return CircleSnapshot(
                fg_slot=int(cd.get("fg_slot", 0)),
                occupied=bool(cd.get("occupied", False)),
                fg_id=str(cd.get("fg_id", "")),
                uid=str(cd.get("uid", "")),
                name=str(cd.get("name", "")),
                grade=int(cd.get("grade", 0)),
                power=int(cd.get("power", 0)),
                crit=int(cd.get("crit", 1)),
                drive=int(cd.get("drive", 1)),
                rested=bool(cd.get("rested", False)),
                selected=bool(cd.get("selected", False)),
                legal_target=bool(cd.get("legal_target", False)),
                effect_target=bool(cd.get("effect_target", False)),
                trigger_candidate=bool(cd.get("trigger_candidate", False)),
                has_ability=bool(cd.get("has_ability", False)),
                can_intercept=bool(cd.get("can_intercept", False)),
                trigger_confirm_kind=str(cd.get("trigger_confirm_kind", "")),
            )

        def _parse_player(pd: Dict[str, Any], default_seat: int) -> PlayerSnapshot:
            return PlayerSnapshot(
                seat=int(pd.get("seat", default_seat)),
                circles=[_parse_circle(c) for c in pd.get("circles", [])],
                energy=int(pd.get("energy", 0)),
                crest_active=bool(pd.get("crest_active", False)),
                energy_draw_ready=bool(pd.get("energy_draw_ready", False)),
                damage_fg_ids=[str(x) for x in pd.get("damage_fg_ids", [])],
                damage_face_up=[bool(x) for x in pd.get("damage_face_up", [])],
                damage_pick_uids=[str(x) for x in pd.get("damage_pick_uids", [])],
                soul_count=int(pd.get("soul_count", 0)),
                deck_count=int(pd.get("deck_count", 40)),
                ride_deck_count=int(pd.get("ride_deck_count", 3)),
                drop_count=int(pd.get("drop_count", 0)),
                drop_fg_ids=[str(x) for x in pd.get("drop_fg_ids", [])],
                bind_count=int(pd.get("bind_count", 0)),
                hand_count=int(pd.get("hand_count", 5)),
                xceed_active=bool(pd.get("xceed_active", False)),
                automod_gauge_count=int(pd.get("automod_gauge_count", 0)),
                automod_gauge_fg_ids=[str(x) for x in pd.get("automod_gauge_fg_ids", [])],
                deck_click_needed=bool(pd.get("deck_click_needed", False)),
            )

        hand = [
            HandCardSnapshot(
                index=int(h.get("index", i)),
                uid=str(h.get("uid", "")),
                fg_id=str(h.get("fg_id", "")),
                name=str(h.get("name", "")),
                grade=int(h.get("grade", 0)),
                selected=bool(h.get("selected", False)),
                playable=bool(h.get("playable", True)),
                effect_target=bool(h.get("effect_target", False)),
            )
            for i, h in enumerate(d.get("hand", []))
        ]
        opts = [
            DialogOptionSnapshot(
                value=str(o.get("value", "")),
                label=str(o.get("label", "")),
                fg_id=str(o.get("fg_id", "")),
                is_effect_target=bool(o.get("is_effect_target", False)),
                selected=bool(o.get("selected", False)),
                disabled=bool(o.get("disabled", False)),
            )
            for o in d.get("dialog_options", [])
        ]
        my_seat = int(d.get("my_seat", 0))
        return cls(
            in_game=bool(d.get("in_game", False)),
            game_over=bool(d.get("game_over", False)),
            winner_text=str(d.get("winner_text", "")),
            my_seat=my_seat,
            turn_number=int(d.get("turn_number", 1)),
            turn_owner=int(d.get("turn_owner", 0)),
            phase_name=str(d.get("phase_name", "")).lower(),
            prompt_title=str(d.get("prompt_title", "")),
            prompt_message=str(d.get("prompt_message", "")),
            my_player=_parse_player(d.get("my_player", {}), my_seat),
            opp_player=_parse_player(d.get("opp_player", {}), 1 - my_seat),
            hand=hand,
            mulligan_go_visible=bool(d.get("mulligan_go_visible", False)),
            ride_go_visible=bool(d.get("ride_go_visible", False)),
            ride_go_enabled=bool(d.get("ride_go_enabled", False)),
            hand_order_go_visible=bool(d.get("hand_order_go_visible", False)),
            guard_ok_visible=bool(d.get("guard_ok_visible", False)),
            guard_shield=int(d.get("guard_shield", 0)),
            guardian_count=int(d.get("guardian_count", 0)),
            phase_steps_enabled=[str(x).lower() for x in d.get("phase_steps_enabled", [])],
            attacker_fg_slot=int(d.get("attacker_fg_slot", -1)),
            target_fg_slot=int(d.get("target_fg_slot", -1)),
            dialog_open=bool(d.get("dialog_open", False)),
            dialog_title=str(d.get("dialog_title", "")),
            dialog_message=str(d.get("dialog_message", "")),
            dialog_kind=str(d.get("dialog_kind", "")),
            dialog_options=opts,
            dialog_has_confirm=bool(d.get("dialog_has_confirm", False)),
            dialog_confirm_enabled=bool(d.get("dialog_confirm_enabled", False)),
            dialog_has_decline=bool(d.get("dialog_has_decline", False)),
            dialog_has_none=bool(d.get("dialog_has_none", False)),
            ability_menu_open=bool(d.get("ability_menu_open", False)),
            ability_items=list(d.get("ability_items", [])),
            prompt_decline_visible=bool(d.get("prompt_decline_visible", False)),
        )


@dataclass
class FanGuardDecision:
    """Actionable UI command + AI analysis returned by FanGuardBridge."""

    command: str                 # Concrete UI command name
    params: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    action_id: int = -1
    win_prob: float = 0.5
    top_actions: List[Tuple[str, float]] = field(default_factory=list)
    belief_summary: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "command": self.command,
            "params": self.params,
            "description": self.description,
            "action_id": self.action_id,
            "win_prob": round(float(self.win_prob), 4),
            "top_actions": [{"label": lbl, "prob": round(float(pr), 4)} for lbl, pr in self.top_actions],
            "belief_summary": {k: round(float(v), 3) for k, v in self.belief_summary.items()},
        }


class FanGuardBridge:
    """Stateful bridge mapping live FanGuard DOM snapshots -> VanguardEngine -> Neural/ISMCTS AI -> FanGuard clicks."""

    def __init__(
        self,
        agent: Optional[Agent] = None,
        deck_name: str = "impauldio",
        seed: int = 42,
    ) -> None:
        self.engine = VanguardEngine(DEFAULT_REGISTRY)
        self.agent: Agent = agent if agent is not None else HeuristicProAgent(name="ImpauldioProFallback")
        self.fallback_heuristic = HeuristicProAgent(name="ImpauldioGuardrail")
        self.deck_name = deck_name
        self.rng = random.Random(seed)

        # Cross-step memory for multi-click FanGuard flows (e.g. attack -> Boost dialog!)
        self._pending_boost_choice: Optional[bool] = None
        self._pending_unit_act_kind: Optional[str] = None
        self._battles_this_turn: int = 0
        self._last_turn_number: int = 0
        self._divine_skill_used: bool = False
        self._regalis_used: bool = False
        self._impauldio_act_used: bool = False
        self._impauldio_front_buff_active: bool = False
        self._rode_from_ride_deck_this_turn: bool = False
        self._last_win_prob: float = 0.5
        self._last_belief: Dict[str, float] = {}

    def reset_match(self) -> None:
        self._pending_boost_choice = None
        self._pending_unit_act_kind = None
        self._battles_this_turn = 0
        self._last_turn_number = 0
        self._divine_skill_used = False
        self._regalis_used = False
        self._impauldio_act_used = False
        self._impauldio_front_buff_active = False
        self._rode_from_ride_deck_this_turn = False
        self._last_win_prob = 0.5
        self._last_belief = {}

    # =========================================================================
    # DOM SNAPSHOT -> EXACT VANGUARD ENGINE GAMESTATE
    # =========================================================================

    def snapshot_to_gamestate(
        self,
        snap: FanGuardSnapshot,
        override_phase: Optional[Phase] = None,
        pending_skill: Optional[PendingSkill] = None,
    ) -> GameState:
        """Reconstruct a legally faithful VanguardEngine GameState from live FanGuard DOM."""
        reg = self.engine.registry
        my_deck_spec = DEFAULT_DECKS[self.deck_name]
        opp_deck_spec = DEFAULT_DECKS["varga_dragres"]

        # Map our own PlayerState (always pid=0 inside reconstructed GameState!)
        p0 = self._build_player_state(snap.my_player, my_deck_spec, snap.hand, is_self=True, snap=snap)
        p1 = self._build_player_state(snap.opp_player, opp_deck_spec, [], is_self=False, snap=snap)

        # Sync turn-level memories for Impauldio
        if snap.turn_number != self._last_turn_number:
            self._last_turn_number = snap.turn_number
            self._battles_this_turn = 0
            self._impauldio_act_used = False
            self._impauldio_front_buff_active = False
            self._rode_from_ride_deck_this_turn = False

        p0.divine_skill_used = self._divine_skill_used
        p0.regalis_used = self._regalis_used
        p0.impauldio_act_used = self._impauldio_act_used
        p0.impauldio_front_buff_active = self._impauldio_front_buff_active
        p0.rode_from_ride_deck_this_turn = self._rode_from_ride_deck_this_turn
        p0.battles_this_turn = self._battles_this_turn

        my_turn = snap.turn_owner == snap.my_seat
        turn_pid = 0 if my_turn else 1
        first_pid = 0 if snap.my_seat == 0 else 1

        st = GameState(p0, p1, first_player=first_pid)
        st.turn_number = max(1, snap.turn_number)
        st.turn_player = turn_pid
        st.decision_player = 0  # We are always computing the decision for our seat (pid=0)

        if override_phase is not None:
            st.phase = override_phase
        else:
            st.phase = self._infer_phase(snap)

        st.pending = pending_skill

        # Populate active BattleState if guarding or assigning triggers or attacking
        if st.phase in (Phase.GUARD, Phase.GUARD_DISCARD, Phase.TRIGGER_POWER, Phase.TRIGGER_CRIT) or snap.guard_ok_visible:
            b = st.battle
            b.active = True
            atk_c = FG_SLOT_TO_CIRCLE.get(snap.attacker_fg_slot, CIRCLE_VC)
            tgt_c = FG_SLOT_TO_CIRCLE.get(snap.target_fg_slot, CIRCLE_VC)
            b.attacker_circle = atk_c
            b.target_circle = tgt_c
            b.guard_shield = snap.guard_shield
            b.trigger_is_drive = my_turn
            b.trigger_player = 0
            # Infer attacking drive/power faithfully from opponent's VC/attacker circle in DOM
            atk_p_snap = snap.my_player if my_turn else snap.opp_player
            atk_cs = next((c for c in atk_p_snap.circles if c.fg_slot == snap.attacker_fg_slot), None)
            if atk_cs is None:
                atk_cs = next((c for c in atk_p_snap.circles if c.fg_slot == 1), None)
            if atk_cs is not None and atk_cs.occupied:
                atk_slot = st.players[turn_pid].circles[atk_c]
                atk_card = reg.get(atk_slot.card_id)
                if atk_c == CIRCLE_VC:
                    atk_slot.turn_drive_mod = max(-2, atk_cs.drive - atk_card.base_drive)
                elif atk_cs.drive > 0:
                    b.vindschtar_drive = atk_cs.drive

        return st

    def _build_player_state(
        self,
        ps: PlayerSnapshot,
        deck_spec: Any,
        hand_cards: List[HandCardSnapshot],
        is_self: bool,
        snap: FanGuardSnapshot,
    ) -> PlayerState:
        reg = self.engine.registry
        # Determine starter / ride deck remaining
        ride_deck_ids = list(deck_spec.ride_deck_ids)
        rem_ride_n = max(0, min(3, ps.ride_deck_count))
        rem_ride = ride_deck_ids[4 - rem_ride_n :] if rem_ride_n > 0 else []

        p = PlayerState(
            deck_name=deck_spec.name if is_self else "opponent_unknown",
            nation=int(deck_spec.nation) if is_self else int(Nation.NONE),
            initial_main_deck=deck_spec.main_deck_ids,
            deck=[],
            ride_deck=rem_ride,
            starter_id=ride_deck_ids[0],
            went_second=(ps.seat == 1),
        )
        p.crest_in_zone = ps.crest_active
        p.energy = max(0, min(10, ps.energy))
        p.used_energy_draw = ps.crest_active and ps.energy >= 7 and not ps.energy_draw_ready
        p.xceed_order_active = ps.xceed_active
        p.mulligan_done = snap.phase_name != "mulligan"

        seen_own_ids: Counter[int] = Counter()

        # Circles (exact slot mapping + live DOM power/crit adjustments!)
        for cs in ps.circles:
            circ = FG_SLOT_TO_CIRCLE.get(cs.fg_slot, -1)
            if circ < 0 or circ >= NUM_CIRCLES:
                continue
            if not cs.occupied:
                p.circles[circ].clear()
                continue
            cid = resolve_fanguard_card_id(cs.fg_id, cs.name, grade=cs.grade, registry=reg)
            p.circles[circ].place(cid)
            p.circles[circ].rested = cs.rested
            base_c = reg.get(cid)
            if cs.power > 0:
                p.circles[circ].turn_power = cs.power - base_c.power
            if cs.crit > 0:
                p.circles[circ].turn_crit = cs.crit - base_c.critical
            if is_self and circ != CIRCLE_VC:
                seen_own_ids[cid] += 1

        # Ensure VC is never empty
        if p.circles[CIRCLE_VC].card_id < 0:
            p.circles[CIRCLE_VC].place(ride_deck_ids[0])

        # Hand
        if is_self:
            for hc in hand_cards[:MAX_HAND_SLOTS]:
                cid = resolve_fanguard_card_id(hc.fg_id, hc.name, grade=hc.grade, registry=reg)
                p.hand.append(cid)
                seen_own_ids[cid] += 1
            for i in range(min(5, len(hand_cards))):
                p.mulligan_flags[i] = hand_cards[i].selected
        else:
            # Opponent hidden hand: placeholder count (Actor NEVER reads opp.hand contents!)
            placeholder = reg.by_code("DE_TWINPULSIVE").card_id
            p.hand = [placeholder] * max(0, ps.hand_count)

        # Damage Zone (exact face-up vs face-down!)
        for i, dfg in enumerate(ps.damage_fg_ids):
            fu = ps.damage_face_up[i] if i < len(ps.damage_face_up) else True
            cid = resolve_fanguard_card_id(dfg, grade=1, registry=reg)
            p.damage_cards.append(cid)
            p.damage_face_up.append(fu)
            if is_self:
                seen_own_ids[cid] += 1

        # Drop Zone
        for dfg in ps.drop_fg_ids:
            cid = resolve_fanguard_card_id(dfg, grade=1, registry=reg)
            p.drop.append(cid)
            if is_self:
                seen_own_ids[cid] += 1
        while len(p.drop) < ps.drop_count:
            p.drop.append(reg.by_code("BG_CRIT_CLUSTER" if is_self else "DE_CRIT_1").card_id)

        # AutoMOD Gauge (face-up public!)
        for gfg in ps.automod_gauge_fg_ids:
            cid = resolve_fanguard_card_id(gfg, grade=1, registry=reg)
            p.automod_gauge.append(cid)
            if is_self:
                seen_own_ids[cid] += 1
        while len(p.automod_gauge) < ps.automod_gauge_count:
            p.automod_gauge.append(reg.by_code("BG_CRIT_CLUSTER").card_id)

        # Soul & Bind placeholders
        soul_cid = reg.by_code("BG_IMP_G0" if is_self else "DE_VARGA_G0").card_id
        p.soul = [soul_cid] * max(0, ps.soul_count)
        p.bind_face_down = [soul_cid] * max(0, ps.bind_count)

        # Exact remaining own deck composition by subtracting all seen main-deck cards!
        if is_self:
            rem_counts = Counter(deck_spec.main_deck_ids)
            for cid, cnt in seen_own_ids.items():
                if cid in rem_counts:
                    rem_counts[cid] = max(0, rem_counts[cid] - cnt)
            rem_deck: List[int] = []
            for cid, cnt in rem_counts.items():
                rem_deck.extend([cid] * cnt)
            # Adjust length to match DOM deck_count cleanly
            if len(rem_deck) > ps.deck_count:
                rem_deck = rem_deck[: ps.deck_count]
            while len(rem_deck) < ps.deck_count:
                rem_deck.append(reg.by_code("BG_AD_VOREFRONT").card_id)
            p.deck = rem_deck
        else:
            p.deck = [reg.by_code("DE_TWINPULSIVE").card_id] * max(0, ps.deck_count)

        return p

    def _infer_phase(self, snap: FanGuardSnapshot) -> Phase:
        if snap.game_over:
            return Phase.GAME_OVER
        if snap.mulligan_go_visible or snap.phase_name == "mulligan":
            return Phase.MULLIGAN
        if snap.guard_ok_visible or snap.phase_name == "guard":
            return Phase.GUARD
        if snap.phase_name == "ride":
            return Phase.RIDE
        if snap.phase_name == "main":
            return Phase.MAIN
        if snap.phase_name == "battle":
            return Phase.BATTLE_SELECT
        return Phase.MAIN

    # =========================================================================
    # AI EVALUATION HELPER
    # =========================================================================

    def _evaluate_ai(
        self,
        state: GameState,
    ) -> Tuple[int, float, List[Tuple[str, float]], Dict[str, float]]:
        """Run our trained NeuralAgent / ISMCTSAgent (or fallback heuristic) on `state`."""
        legal = self.engine.legal_actions(state)
        if not legal:
            return ACT_PASS, self._last_win_prob, [], self._last_belief

        if isinstance(self.agent, NeuralAgent):
            analysis = self.agent.analyze(self.engine, state, top_k=3)
            self._last_win_prob = analysis.win_prob
            self._last_belief = analysis.belief_summary
            top = [(desc, pr) for _, pr, desc in analysis.top_actions]
            return analysis.action, analysis.win_prob, top, analysis.belief_summary

        if isinstance(self.agent, BeliefISMCTSAgent):
            act = self.agent.select_action(self.engine, state, rng=self.rng)
            # Also get fast neural value & belief readout for HUD display
            na = NeuralAgent(self.agent.model, device=self.agent.device, temperature=0.0)
            analysis = na.analyze(self.engine, state, top_k=3)
            self._last_win_prob = analysis.win_prob
            self._last_belief = analysis.belief_summary
            top = [(desc, pr) for _, pr, desc in analysis.top_actions]
            return act, analysis.win_prob, top, analysis.belief_summary

        act = self.agent.select_action(self.engine, state, rng=self.rng)
        return act, self._last_win_prob, [(self.engine.describe_action(state, act), 1.0)], self._last_belief

    # =========================================================================
    # MASTER DECISION ROUTER (DOM SNAPSHOT -> FANGUARD UI ACTION!)
    # =========================================================================

    def decide(self, snap: FanGuardSnapshot) -> FanGuardDecision:
        """Given live FanGuard DOM snapshot, return the exact UI action to execute."""
        if not snap.in_game:
            return FanGuardDecision(command="wait", description="等待對戰開始...")
        if snap.game_over:
            return FanGuardDecision(command="game_over", description=f"對戰結束：{snap.winner_text}")

        # 1. Immediate mechanical action: glowing Deck click (Drive Check / Damage Check!)
        if snap.my_player.deck_click_needed:
            return FanGuardDecision(
                command="click_deck",
                params={"seat": snap.my_seat},
                description="執行 Drive / Damage Check（點擊牌組）",
                win_prob=self._last_win_prob,
                belief_summary=self._last_belief,
            )

        # 2. Immediate mechanical action: Counter-Blast damage card selection (.pick-target)
        if snap.my_player.damage_pick_uids:
            return FanGuardDecision(
                command="pick_cb",
                params={"uid": snap.my_player.damage_pick_uids[0]},
                description="支付 Counter Blast（翻面傷害區卡片）",
                win_prob=self._last_win_prob,
                belief_summary=self._last_belief,
            )

        # 3. Trigger confirmation button visible on a board circle (.trigger-confirm)
        for cs in snap.my_player.circles:
            if cs.trigger_confirm_kind:
                return FanGuardDecision(
                    command="trigger_confirm",
                    params={"fg_slot": cs.fg_slot, "kind": cs.trigger_confirm_kind},
                    description=f"確認觸發效果分配至 {CIRCLE_NAMES[FG_SLOT_TO_CIRCLE[cs.fg_slot]]}",
                    win_prob=self._last_win_prob,
                    belief_summary=self._last_belief,
                )

        # 4. Trigger power / crit assignment prompt (verified: eligible circles have .trigger-candidate!)
        prompt_low = f"{snap.prompt_title} {snap.prompt_message}".lower()
        trig_candidates = [c for c in snap.my_player.circles if c.occupied and c.trigger_candidate]
        if (
            trig_candidates
            or (
                ("power" in prompt_low or "critical" in prompt_low)
                and any(c.effect_target or c.legal_target for c in snap.my_player.circles if c.occupied)
                and not snap.dialog_open
                and not snap.guard_ok_visible
                and snap.phase_name != "main"
            )
        ):
            is_crit = "critical" in prompt_low and "power" not in prompt_low
            st = self.snapshot_to_gamestate(
                snap, override_phase=Phase.TRIGGER_CRIT if is_crit else Phase.TRIGGER_POWER
            )
            act, wp, top, bel = self._evaluate_ai(st)
            circ = act - ACT_TARGET_OWN_BASE if ACT_TARGET_OWN_BASE <= act < ACT_TARGET_OPP_BASE else CIRCLE_VC
            fg_slot = CIRCLE_TO_FG_SLOT.get(circ, 1)
            valid_slots = [c.fg_slot for c in (trig_candidates or [c for c in snap.my_player.circles if c.occupied])]
            if fg_slot not in valid_slots and valid_slots:
                fg_slot = valid_slots[0]
            return FanGuardDecision(
                command="trigger_assign",
                params={"fg_slot": fg_slot, "is_crit": is_crit},
                description=f"分配觸發 {'+1 Crit' if is_crit else '+10k Power'} 給 {CIRCLE_NAMES[FG_SLOT_TO_CIRCLE[fg_slot]]}",
                action_id=act,
                win_prob=wp,
                top_actions=top,
                belief_summary=bel,
            )

        # 5. Open Dialogs (Boost?, EB7?, Simultaneous AUTO order, Optional Yes/No, Card Pickers!)
        if snap.dialog_open:
            return self._decide_dialog(snap)

        # 6. Open Ability Menu on VC / RC (.ability-menu)
        if snap.ability_menu_open and snap.ability_items:
            return self._decide_ability_menu(snap)

        # 7a. Non-dialog glowing hand card effect target (e.g. Elementaria Sanctitude / PG discard cost!)
        eff_hand = [h for h in snap.hand if h.effect_target]
        if eff_hand:
            reg = self.engine.registry
            st = self.snapshot_to_gamestate(snap, override_phase=Phase.SKILL_DISCARD)
            best_hc = max(
                eff_hand,
                key=lambda hc: self.fallback_heuristic._discard_priority(
                    self.engine,
                    st,
                    0,
                    resolve_fanguard_card_id(hc.fg_id, hc.name, grade=hc.grade, registry=reg),
                ),
            )
            return FanGuardDecision(
                command="pick_hand_effect_target",
                params={"uid": best_hc.uid, "index": best_hc.index},
                description=f"支付手牌效果目標：《{best_hc.name}》",
                win_prob=self._last_win_prob,
                belief_summary=self._last_belief,
            )

        # 7b. Board `.effect-target` selection (e.g. calling top-5 card to RC, or X-ceed +5k to VG!)
        eff_own = [c for c in snap.my_player.circles if c.effect_target]
        eff_opp = [c for c in snap.opp_player.circles if c.effect_target]
        if eff_own or eff_opp:
            return self._decide_board_effect_target(snap, eff_own, eff_opp)

        # 8. Mulligan Phase (strictly when OUR mulligan-go button is visible so we wait while opponent mulligans!)
        if snap.mulligan_go_visible:
            return self._decide_mulligan(snap)
        if snap.phase_name == "mulligan":
            return FanGuardDecision(command="wait", description="等待對手完成 Mulligan...")

        # 9. Guard Step (strictly when OUR guard-ok button is visible so we wait while opponent guards!)
        if snap.guard_ok_visible:
            return self._decide_guard(snap)
        if snap.phase_name == "guard":
            return FanGuardDecision(command="wait", description="等待對手防禦...")

        # 10. Wait if it's opponent's turn or transitional rideeffects with no active prompt for us
        if snap.turn_owner != snap.my_seat or snap.phase_name == "rideeffects":
            return FanGuardDecision(
                command="wait",
                description="等待對手操作或效果結算...",
                win_prob=self._last_win_prob,
                belief_summary=self._last_belief,
            )

        # 11. Ride Phase
        if snap.phase_name == "ride":
            return self._decide_ride(snap)

        # 12. Main Phase
        if snap.phase_name == "main":
            return self._decide_main(snap)

        # 13. Battle Phase
        if snap.phase_name == "battle":
            return self._decide_battle(snap)

        # 14. End Phase or fallback
        if "end" in snap.phase_steps_enabled:
            return FanGuardDecision(command="advance_phase", params={"phase": "end"}, description="結束回合")
        return FanGuardDecision(command="wait", description="等待介面更新...")

    # =========================================================================
    # PHASE-SPECIFIC DECISION HANDLERS
    # =========================================================================

    def _decide_mulligan(self, snap: FanGuardSnapshot) -> FanGuardDecision:
        st = self.snapshot_to_gamestate(snap, override_phase=Phase.MULLIGAN)
        # Simulate desired mulligan selections from clean flags so we know the exact target set
        sim_st = st.clone()
        sim_st.players[0].mulligan_flags = [False, False, False, False, False]
        desired: List[bool] = [False] * min(5, len(snap.hand))
        for _ in range(5):
            act, wp, top, bel = self._evaluate_ai(sim_st)
            if ACT_MULLIGAN_BASE <= act < ACT_MULLIGAN_BASE + 5:
                idx = act - ACT_MULLIGAN_BASE
                if idx < len(desired):
                    desired[idx] = True
                sim_st.players[0].mulligan_flags[idx] = True
            else:
                break

        # Toggle first card whose DOM `selected` state differs from `desired`
        for i, want in enumerate(desired):
            if i < len(snap.hand) and snap.hand[i].selected != want:
                hc = snap.hand[i]
                return FanGuardDecision(
                    command="mulligan_toggle",
                    params={"uid": hc.uid, "index": i},
                    description=f"調度換牌：{'標記放回' if want else '取消標記'} {hc.name}",
                    win_prob=self._last_win_prob,
                    belief_summary=self._last_belief,
                )
        return FanGuardDecision(
            command="mulligan_confirm",
            description="確認 Mulligan 起手換牌",
            win_prob=self._last_win_prob,
            belief_summary=self._last_belief,
        )

    def _decide_ride(self, snap: FanGuardSnapshot) -> FanGuardDecision:
        st = self.snapshot_to_gamestate(snap, override_phase=Phase.RIDE)
        act, wp, top, bel = self._evaluate_ai(st)

        # Persona Ride / Ride from hand
        if ACT_RIDE_HAND_BASE <= act < ACT_CALL_BASE:
            h = act - ACT_RIDE_HAND_BASE
            if h < len(snap.hand):
                hc = snap.hand[h]
                return FanGuardDecision(
                    command="ride_hand",
                    params={"uid": hc.uid, "index": h},
                    description=f"從手牌 Ride / Persona Ride《{hc.name}》",
                    action_id=act,
                    win_prob=wp,
                    top_actions=top,
                    belief_summary=bel,
                )

        # Ride from Ride Deck (discard hand[h] + click RIDE! Note: button.ride-go appears AFTER clicking a hand card!)
        if ACT_RIDE_DECK_BASE <= act < ACT_RIDE_HAND_BASE and snap.my_player.ride_deck_count > 0:
            h = act - ACT_RIDE_DECK_BASE
            if h < len(snap.hand):
                hc = snap.hand[h]
                self._rode_from_ride_deck_this_turn = True
                return FanGuardDecision(
                    command="ride_deck",
                    params={"uid": hc.uid, "index": h},
                    description=f"棄置《{hc.name}》從 Ride Deck 升級",
                    action_id=act,
                    win_prob=wp,
                    top_actions=top,
                    belief_summary=bel,
                )

        # Skip Ride -> advance to Main Phase (only if phase step is enabled)
        if "main" in snap.phase_steps_enabled:
            return FanGuardDecision(
                command="advance_phase",
                params={"phase": "main"},
                description="進入 Main Phase",
                action_id=ACT_PASS,
                win_prob=wp,
                top_actions=top,
                belief_summary=bel,
            )
        return FanGuardDecision(command="wait", description="等待 Ride 階段結算...", win_prob=wp, belief_summary=bel)

    def _decide_main(self, snap: FanGuardSnapshot) -> FanGuardDecision:
        st = self.snapshot_to_gamestate(snap, override_phase=Phase.MAIN)
        act, wp, top, bel = self._evaluate_ai(st)

        # Check if VC ACT is physically available on FanGuard (.ability-badge)
        vc_cs = next((c for c in snap.my_player.circles if c.fg_slot == 1), None)

        if act == ACT_ENERGY_DRAW and snap.my_player.energy_draw_ready:
            return FanGuardDecision(
                command="energy_draw",
                description="發動 Energy Generator（EB7 抽 1 張）",
                action_id=act,
                win_prob=wp,
                top_actions=top,
                belief_summary=bel,
            )

        if ACT_UNIT_ACT_BASE <= act < ACT_ATTACK_BASE:
            circ = act - ACT_UNIT_ACT_BASE
            fg_slot = CIRCLE_TO_FG_SLOT[circ]
            cs = next((c for c in snap.my_player.circles if c.fg_slot == fg_slot), None)
            if cs is not None and cs.has_ability:
                if circ == CIRCLE_VC:
                    if not self._impauldio_act_used:
                        self._pending_unit_act_kind = "impauldio_normal"
                    else:
                        self._pending_unit_act_kind = "impauldio_divine"
                return FanGuardDecision(
                    command="unit_act",
                    params={"fg_slot": fg_slot, "kind": self._pending_unit_act_kind or "act"},
                    description=f"發動 {CIRCLE_NAMES[circ]}《{cs.name}》起動效果 [ACT]",
                    action_id=act,
                    win_prob=wp,
                    top_actions=top,
                    belief_summary=bel,
                )

        if ACT_ORDER_BASE <= act < ACT_ENERGY_DRAW:
            h = act - ACT_ORDER_BASE
            if h < len(snap.hand):
                hc = snap.hand[h]
                if "shroud" in hc.name.lower() or hc.fg_id.startswith("DZ-SS10/019"):
                    self._regalis_used = True
                return FanGuardDecision(
                    command="play_order",
                    params={"uid": hc.uid, "index": h},
                    description=f"使用指令卡《{hc.name}》",
                    action_id=act,
                    win_prob=wp,
                    top_actions=top,
                    belief_summary=bel,
                )

        if ACT_CALL_BASE <= act < ACT_ORDER_BASE:
            h, rc = decode_call_action(act)
            if h < len(snap.hand):
                hc = snap.hand[h]
                fg_slot = CIRCLE_TO_FG_SLOT[rc]
                return FanGuardDecision(
                    command="call",
                    params={"uid": hc.uid, "index": h, "fg_slot": fg_slot},
                    description=f"Call《{hc.name}》至 {CIRCLE_NAMES[rc]}",
                    action_id=act,
                    win_prob=wp,
                    top_actions=top,
                    belief_summary=bel,
                )

        if act == ACT_SWAP_LEFT:
            return FanGuardDecision(
                command="swap_col",
                params={"from_fg_slot": 0, "to_fg_slot": 3},
                description="交換左列前後排 (FL <-> BL)",
                action_id=act,
                win_prob=wp,
                top_actions=top,
                belief_summary=bel,
            )

        if act == ACT_SWAP_RIGHT:
            return FanGuardDecision(
                command="swap_col",
                params={"from_fg_slot": 2, "to_fg_slot": 5},
                description="交換右列前後排 (FR <-> BR)",
                action_id=act,
                win_prob=wp,
                top_actions=top,
                belief_summary=bel,
            )

        # End Main Phase -> Battle (or End on Turn 1 going first)
        next_phase = "battle" if "battle" in snap.phase_steps_enabled else ("end" if "end" in snap.phase_steps_enabled else "")
        if next_phase:
            return FanGuardDecision(
                command="advance_phase",
                params={"phase": next_phase},
                description="進入 Battle Phase" if next_phase == "battle" else "結束第 1 回合",
                action_id=ACT_PASS,
                win_prob=wp,
                top_actions=top,
                belief_summary=bel,
            )
        return FanGuardDecision(command="wait", description="等待 Main 階段動作結算...", win_prob=wp, belief_summary=bel)

    def _decide_battle(self, snap: FanGuardSnapshot) -> FanGuardDecision:
        st = self.snapshot_to_gamestate(snap, override_phase=Phase.BATTLE_SELECT)
        act, wp, top, bel = self._evaluate_ai(st)

        if ACT_ATTACK_BASE <= act < ACT_GUARD_HAND_BASE:
            atk_c, tgt_c, boost = decode_attack_action(act)
            atk_fg = CIRCLE_TO_FG_SLOT[atk_c]
            tgt_fg = CIRCLE_TO_FG_SLOT[tgt_c]
            self._pending_boost_choice = bool(boost)
            self._battles_this_turn += 1
            atk_cs = next((c for c in snap.my_player.circles if c.fg_slot == atk_fg), None)
            tgt_cs = next((c for c in snap.opp_player.circles if c.fg_slot == tgt_fg), None)
            aname = atk_cs.name if atk_cs else CIRCLE_NAMES[atk_c]
            tname = tgt_cs.name if tgt_cs else CIRCLE_NAMES[tgt_c]
            return FanGuardDecision(
                command="attack",
                params={"attacker_fg_slot": atk_fg, "target_fg_slot": tgt_fg, "boost": bool(boost)},
                description=f"{aname} {'(+Boost) ' if boost else ''}攻擊對手 {tname}",
                action_id=act,
                win_prob=wp,
                top_actions=top,
                belief_summary=bel,
            )

        if "end" in snap.phase_steps_enabled:
            return FanGuardDecision(
                command="advance_phase",
                params={"phase": "end"},
                description="結束 Battle Phase -> 結束回合",
                action_id=ACT_PASS,
                win_prob=wp,
                top_actions=top,
                belief_summary=bel,
            )
        return FanGuardDecision(command="wait", description="等待戰鬥結算...", win_prob=wp, belief_summary=bel)

    def _decide_guard(self, snap: FanGuardSnapshot) -> FanGuardDecision:
        st = self.snapshot_to_gamestate(snap, override_phase=Phase.GUARD)
        act, wp, top, bel = self._evaluate_ai(st)

        if act == ACT_INTERCEPT_FL:
            return FanGuardDecision(
                command="intercept",
                params={"fg_slot": 0},
                description="前排左列 (FL) Intercept 截擊防禦",
                action_id=act,
                win_prob=wp,
                top_actions=top,
                belief_summary=bel,
            )
        if act == ACT_INTERCEPT_FR:
            return FanGuardDecision(
                command="intercept",
                params={"fg_slot": 2},
                description="前排右列 (FR) Intercept 截擊防禦",
                action_id=act,
                win_prob=wp,
                top_actions=top,
                belief_summary=bel,
            )
        if ACT_GUARD_HAND_BASE <= act < ACT_DISCARD_HAND_BASE:
            h = act - ACT_GUARD_HAND_BASE
            if h < len(snap.hand):
                hc = snap.hand[h]
                is_blitz = hc.fg_id in ("D-PR/264", "DZ-SS01/004", "D-BT11/046") or (
                    "sanctitude" in hc.name.lower() or "barrage" in hc.name.lower()
                )
                return FanGuardDecision(
                    command="guard_hand",
                    params={"uid": hc.uid, "index": h, "is_blitz": is_blitz},
                    description=f"防禦：打出《{hc.name}》",
                    action_id=act,
                    win_prob=wp,
                    top_actions=top,
                    belief_summary=bel,
                )

        return FanGuardDecision(
            command="guard_ok",
            description="確認防禦 (GUARD OK / No Guard)",
            action_id=ACT_PASS,
            win_prob=wp,
            top_actions=top,
            belief_summary=bel,
        )

    def _decide_ability_menu(self, snap: FanGuardSnapshot) -> FanGuardDecision:
        items = snap.ability_items
        # Choose Divine Skill (cDZ-BT04/008.2) vs Normal ACT (cDZ-BT04/008.1) cleanly!
        chosen = items[0]
        if self._pending_unit_act_kind == "impauldio_divine":
            for it in items:
                aid = it.get("id", "")
                lbl = it.get("label", "").lower()
                if aid.endswith(".2") or "divine" in lbl or "critical" in lbl:
                    chosen = it
                    self._divine_skill_used = True
                    break
        elif self._pending_unit_act_kind == "impauldio_normal":
            for it in items:
                aid = it.get("id", "")
                lbl = it.get("label", "").lower()
                if aid.endswith(".1") or ("divine" not in lbl and not aid.endswith(".2")):
                    chosen = it
                    self._impauldio_act_used = True
                    self._impauldio_front_buff_active = True
                    break
        self._pending_unit_act_kind = None
        return FanGuardDecision(
            command="click_ability_item",
            params={"ability_id": chosen.get("id", ""), "slot": chosen.get("slot", "")},
            description=f"選擇起動能力：{chosen.get('label', 'ACT')}",
            win_prob=self._last_win_prob,
            belief_summary=self._last_belief,
        )

    def _decide_board_effect_target(
        self,
        snap: FanGuardSnapshot,
        eff_own: List[CircleSnapshot],
        eff_opp: List[CircleSnapshot],
    ) -> FanGuardDecision:
        # Calling to RC ("Choose the rear-guard circle to call to") or buffing own unit
        if eff_own:
            prompt_low = f"{snap.prompt_title} {snap.prompt_message}".lower()
            if "call" in prompt_low:
                # Prefer open front row for attackers, open back row for boosters!
                open_front = [c for c in eff_own if c.fg_slot in (0, 2) and not c.occupied]
                open_back = [c for c in eff_own if c.fg_slot in (4, 3, 5) and not c.occupied]
                rested_front = [c for c in eff_own if c.fg_slot in (0, 2) and c.rested]
                pick = (open_front or open_back or rested_front or eff_own)[0]
                return FanGuardDecision(
                    command="pick_effect_target",
                    params={"seat": snap.my_seat, "fg_slot": pick.fg_slot},
                    description=f"選擇 Call 目標圓陣：{CIRCLE_NAMES[FG_SLOT_TO_CIRCLE[pick.fg_slot]]}",
                    win_prob=self._last_win_prob,
                    belief_summary=self._last_belief,
                )
            # Buff target: prefer standing VC or front row
            standing_front = [c for c in eff_own if c.fg_slot in (1, 0, 2) and not c.rested]
            pick = (standing_front or eff_own)[0]
            return FanGuardDecision(
                command="pick_effect_target",
                params={"seat": snap.my_seat, "fg_slot": pick.fg_slot},
                description=f"選擇己方效果目標：{pick.name or CIRCLE_NAMES[FG_SLOT_TO_CIRCLE[pick.fg_slot]]}",
                win_prob=self._last_win_prob,
                belief_summary=self._last_belief,
            )

        # Opponent target (retire highest-power front-row RG)
        eff_opp_sorted = sorted(
            eff_opp,
            key=lambda c: (c.fg_slot in (0, 2), c.power, c.grade),
            reverse=True,
        )
        pick = eff_opp_sorted[0]
        return FanGuardDecision(
            command="pick_effect_target",
            params={"seat": 1 - snap.my_seat, "fg_slot": pick.fg_slot},
            description=f"選擇對手效果目標：{pick.name or CIRCLE_NAMES[FG_SLOT_TO_CIRCLE[pick.fg_slot]]}",
            win_prob=self._last_win_prob,
            belief_summary=self._last_belief,
        )

    def _decide_dialog(self, snap: FanGuardSnapshot) -> FanGuardDecision:
        title_low = f"{snap.dialog_title} {snap.dialog_message}".lower()

        # 1. Boost? dialog
        if snap.dialog_kind == "boost" or "boost?" in title_low:
            want_boost = True if self._pending_boost_choice is None else self._pending_boost_choice
            self._pending_boost_choice = None
            boost_opt = next((o for o in snap.dialog_options if o.value not in ("attack", "cancel")), None)
            no_boost_opt = next((o for o in snap.dialog_options if o.value == "attack"), None)
            chosen = (boost_opt if want_boost and boost_opt else no_boost_opt) or snap.dialog_options[0]
            return FanGuardDecision(
                command="dialog_click",
                params={"value": chosen.value},
                description=f"攻擊選擇：{'使用 Boost 支援' if chosen is boost_opt else '不使用 Boost 單獨攻擊'}",
                win_prob=self._last_win_prob,
                belief_summary=self._last_belief,
            )

        # 2. Energy Generator EB7 confirm dialog (verified live: button[value="energy"]!)
        if snap.dialog_kind == "eb7" or "eb7" in title_low or "7 energy" in title_low:
            confirm_opt = next(
                (o for o in snap.dialog_options if o.value == "energy" or "draw" in o.label.lower() or "7" in o.label),
                None,
            )
            if confirm_opt:
                return FanGuardDecision(
                    command="dialog_click",
                    params={"value": confirm_opt.value, "label": confirm_opt.label},
                    description="確認發動 EB7 抽 1 張",
                    win_prob=self._last_win_prob,
                    belief_summary=self._last_belief,
                )

        # 3. Simultaneous AUTO ability ordering dialog
        if snap.dialog_kind == "auto_order" or "resolve first" in title_low:
            # Prioritize Inno Progrett (X-ceed token!) & Dras Evolia & X-ceed first
            def _auto_prio(opt: DialogOptionSnapshot) -> int:
                lb = opt.label.lower()
                if "inno progrett" in lb:
                    return 100
                if "x-ceed" in lb:
                    return 90
                if "dras evolia" in lb:
                    return 80
                if "crudelio" in lb or "croodelio" in lb:
                    return 75
                if "brek" in lb or "brec" in lb:
                    return 70
                return 50

            best_opt = max(snap.dialog_options, key=_auto_prio)
            return FanGuardDecision(
                command="dialog_click",
                params={"value": best_opt.value, "label": best_opt.label},
                description=f"優先結算自動能力：{best_opt.label}",
                win_prob=self._last_win_prob,
                belief_summary=self._last_belief,
            )

        # 4. Optional Yes/No skill prompt
        yes_opt = next((o for o in snap.dialog_options if o.value == "yes"), None)
        if yes_opt is not None:
            skill_kind = self._classify_prompt_kind(title_low)
            ps = PendingSkill(kind=skill_kind, player=0)
            st = self.snapshot_to_gamestate(snap, override_phase=Phase.SKILL_PROMPT, pending_skill=ps)
            act, wp, top, bel = self._evaluate_ai(st)
            use_it = act == ACT_ACCEPT
            return FanGuardDecision(
                command="dialog_yes_no",
                params={"accept": use_it},
                description=f"{'發動' if use_it else '放棄'}技能：{snap.dialog_title or skill_kind}",
                action_id=act,
                win_prob=wp,
                top_actions=top,
                belief_summary=bel,
            )

        # 5. Card picker dialog (Discard from hand, Drop -> AutoMOD gauge, Top-5 call, Top-7 search, Dras Evolia gauge->hand, Shroud revive!)
        if snap.dialog_options:
            return self._decide_card_picker_dialog(snap, title_low)

        # 6. Confirm button if already ready
        if snap.dialog_has_confirm and snap.dialog_confirm_enabled:
            return FanGuardDecision(command="dialog_confirm", description="確認對話框選擇")
        if snap.dialog_has_decline:
            return FanGuardDecision(command="dialog_decline", description="關閉對話框")
        return FanGuardDecision(command="wait", description="等待對話框響應")

    def _classify_prompt_kind(self, text_low: str) -> str:
        if "veardol" in text_low and ("stand" in text_low or "battle" in text_low):
            return "veardol_restand"
        if "veardol" in text_low:
            return "veardol_place"
        if "headway" in text_low and "boost" in text_low:
            return "headway_boost"
        if "headway" in text_low:
            return "headway_place"
        if "nebula" in text_low:
            return "nebula_attack"
        if "vindschtar" in text_low:
            return "vindschtar_attack"
        if "vorefront" in text_low:
            return "ad_vorefront_boost"
        if "dekarcop" in text_low:
            return "dekarcop_soul"
        if "mateyna" in text_low:
            return "mateyna_soul"
        if "crudelio" in text_low or "croodelio" in text_low:
            return "croodelio_drop_guard"
        if "brek" in text_low or "brec" in text_low:
            return "brec_zaalt_discard"
        return "energy_cycler"

    def _decide_card_picker_dialog(self, snap: FanGuardSnapshot, title_low: str) -> FanGuardDecision:
        reg = self.engine.registry
        # Exclude disabled & already-selected items so multi-pick dialogs never toggle a card back off
        opts = [o for o in snap.dialog_options if not o.disabled and not o.selected]
        if not opts:
            return FanGuardDecision(
                command="dialog_confirm" if snap.dialog_confirm_enabled else "dialog_none",
                description="已選畢或無可選卡片，確認繼續",
            )

        # Case A: Discard from hand (PG discard or Impauldio Divine Skill discard)
        if "discard" in title_low:
            st = self.snapshot_to_gamestate(snap, override_phase=Phase.SKILL_DISCARD)
            best_opt = max(
                opts,
                key=lambda o: self.fallback_heuristic._discard_priority(
                    self.engine,
                    st,
                    0,
                    resolve_fanguard_card_id(o.fg_id, o.label, registry=reg),
                ),
            )
            return FanGuardDecision(
                command="dialog_pick_card",
                params={"value": best_opt.value, "confirm": snap.dialog_has_confirm},
                description=f"選擇棄牌：《{best_opt.label}》",
                win_prob=self._last_win_prob,
                belief_summary=self._last_belief,
            )

        # Case B: Put card from Drop as AutoMOD gauge (Impauldio ACT vs X-ceed!)
        if "gauge" in title_low and ("drop" in title_low or "put" in title_low) and "hand" not in title_low:
            prefer_adv = "impauldio" in title_low or snap.turn_owner == snap.my_seat
            def _gauge_score(o: DialogOptionSnapshot) -> float:
                cid = resolve_fanguard_card_id(o.fg_id, o.label, registry=reg)
                c = reg.get(cid)
                if prefer_adv and "ad_vorefront" in c.skills:
                    return 100.0
                if "croodelio" in c.skills:
                    return -60.0
                if "brec_zaalt" in c.skills:
                    return -50.0
                if "nebula_invoke" in c.skills:
                    return -40.0
                if "ad_vorefront" in c.skills:
                    return -30.0
                if c.kind in (CardKind.NORMAL_ORDER, CardKind.BLITZ_ORDER):
                    return 35.0
                if c.trigger != TriggerType.NONE:
                    return 30.0
                return 15.0 - c.grade * 3.0

            best_opt = max(opts, key=_gauge_score)
            return FanGuardDecision(
                command="dialog_pick_card",
                params={"value": best_opt.value, "confirm": snap.dialog_has_confirm},
                description=f"放入 AutoMOD Gauge：《{best_opt.label}》",
                win_prob=self._last_win_prob,
                belief_summary=self._last_belief,
            )

        # Case C: Dras Evolia (take 1 card from AutoMOD gauge into hand — optional!)
        if "gauge" in title_low and "hand" in title_low:
            cands = [resolve_fanguard_card_id(o.fg_id, o.label, registry=reg) for o in opts[:MAX_REVIVE_CANDIDATES]]
            ps = PendingSkill(kind="dras_evolia_take", player=0, revive_candidates=cands)
            st = self.snapshot_to_gamestate(snap, override_phase=Phase.SKILL_REVIVE, pending_skill=ps)
            act, wp, top, bel = self._evaluate_ai(st)
            if ACT_REVIVE_BASE <= act < ACT_REVIVE_BASE + len(cands):
                chosen = opts[act - ACT_REVIVE_BASE]
                return FanGuardDecision(
                    command="dialog_pick_card",
                    params={"value": chosen.value, "confirm": snap.dialog_has_confirm},
                    description=f"Dras Evolia 從 Gauge 回收至手牌：《{chosen.label}》",
                    action_id=act,
                    win_prob=wp,
                    top_actions=top,
                    belief_summary=bel,
                )
            return FanGuardDecision(
                command="dialog_none" if snap.dialog_has_none else "dialog_decline",
                description="保留 AutoMOD Gauge（不回收至手牌）",
                action_id=ACT_PASS,
                win_prob=wp,
                top_actions=top,
                belief_summary=bel,
            )

        # Case D: Top-5 call (Impauldio / Headway), Top-7 search (Croodelio), Drop revive (Shroud), Blitz guard call (Fluctuate Buster Barrage!)
        if "guardian" in title_low or "gc" in title_low or "barrage" in title_low:
            # Fluctuate Buster Barrage: pick highest shield unit (Nebula Invoke = 20k!)
            st = self.snapshot_to_gamestate(snap, override_phase=Phase.GUARD)
            best_opt = max(
                opts,
                key=lambda o: self.engine.get_card_shield(
                    st, 0, resolve_fanguard_card_id(o.fg_id, o.label, registry=reg)
                ),
            )
            return FanGuardDecision(
                command="dialog_pick_card",
                params={"value": best_opt.value, "confirm": snap.dialog_has_confirm},
                description=f"Fluctuate Buster Barrage 呼叫至 (GC)：《{best_opt.label}》",
                win_prob=self._last_win_prob,
                belief_summary=self._last_belief,
            )

        # Generic Top-N / Revive picker routed through our neural network!
        kind = "croodelio_top7" if ("hand" in title_low and ("7" in title_low or "crudelio" in title_low or "croodelio" in title_low)) else (
            "shroud_revive_pick" if "shroud" in title_low else "impauldio_top5_call"
        )
        cands = [resolve_fanguard_card_id(o.fg_id, o.label, registry=reg) for o in opts[:MAX_REVIVE_CANDIDATES]]
        ps = PendingSkill(kind=kind, player=0, revive_candidates=cands, revive_remaining=1)
        st = self.snapshot_to_gamestate(snap, override_phase=Phase.SKILL_REVIVE, pending_skill=ps)
        act, wp, top, bel = self._evaluate_ai(st)
        if ACT_REVIVE_BASE <= act < ACT_REVIVE_BASE + len(cands):
            chosen = opts[act - ACT_REVIVE_BASE]
            return FanGuardDecision(
                command="dialog_pick_card",
                params={"value": chosen.value, "confirm": snap.dialog_has_confirm},
                description=f"效果選擇卡片：《{chosen.label}》",
                action_id=act,
                win_prob=wp,
                top_actions=top,
                belief_summary=bel,
            )
        if snap.dialog_has_none:
            return FanGuardDecision(
                command="dialog_none",
                description="不選擇任何卡片",
                action_id=ACT_PASS,
                win_prob=wp,
                top_actions=top,
                belief_summary=bel,
            )
        # If selection is mandatory, pick the highest-value option
        chosen = opts[0]
        return FanGuardDecision(
            command="dialog_pick_card",
            params={"value": chosen.value, "confirm": snap.dialog_has_confirm},
            description=f"強制選擇卡片：《{chosen.label}》",
            win_prob=wp,
            belief_summary=bel,
        )
