"""Fast, fully cloneable GameState & PlayerState with exact Opponent Hand Tracking."""

from __future__ import annotations

from typing import List, Optional, Tuple

from .constants import NUM_CIRCLES, Phase


class UnitSlot:
    """State of a single Vanguard or Rear-Guard circle."""

    __slots__ = (
        "card_id",
        "rested",
        "turn_power",
        "battle_power",
        "turn_crit",
        "battle_crit",
        "turn_drive_mod",
        "used_act",
        "used_auto",
        "bounce_on_retire",
        "called_from_drop",
    )

    def __init__(self, card_id: int = -1) -> None:
        self.card_id: int = card_id
        self.rested: bool = False
        self.turn_power: int = 0
        self.battle_power: int = 0
        self.turn_crit: int = 0
        self.battle_crit: int = 0
        self.turn_drive_mod: int = 0
        self.used_act: bool = False
        self.used_auto: bool = False
        self.bounce_on_retire: bool = False
        self.called_from_drop: bool = False

    def clear(self) -> None:
        self.card_id = -1
        self.rested = False
        self.turn_power = 0
        self.battle_power = 0
        self.turn_crit = 0
        self.battle_crit = 0
        self.turn_drive_mod = 0
        self.used_act = False
        self.used_auto = False
        self.bounce_on_retire = False
        self.called_from_drop = False

    def place(self, card_id: int, from_drop: bool = False) -> None:
        self.clear()
        self.card_id = card_id
        self.called_from_drop = from_drop

    def reset_battle(self) -> None:
        self.battle_power = 0
        self.battle_crit = 0

    def reset_turn(self) -> None:
        self.turn_power = 0
        self.battle_power = 0
        self.turn_crit = 0
        self.battle_crit = 0
        self.turn_drive_mod = 0
        self.used_act = False
        self.used_auto = False
        self.bounce_on_retire = False
        self.called_from_drop = False

    def clone(self) -> UnitSlot:
        s = UnitSlot.__new__(UnitSlot)
        s.card_id = self.card_id
        s.rested = self.rested
        s.turn_power = self.turn_power
        s.battle_power = self.battle_power
        s.turn_crit = self.turn_crit
        s.battle_crit = self.battle_crit
        s.turn_drive_mod = self.turn_drive_mod
        s.used_act = self.used_act
        s.used_auto = self.used_auto
        s.bounce_on_retire = self.bounce_on_retire
        s.called_from_drop = self.called_from_drop
        return s


class PlayerState:
    """Complete zone and resource state for one fighter."""

    __slots__ = (
        "deck_name",
        "nation",
        "initial_main_deck",
        "deck",
        "ride_deck",
        "crest_in_zone",
        "energy",
        "used_energy_draw",
        "hand",
        "known_hand_cards",
        "circles",
        "soul",
        "drop",
        "damage_cards",
        "damage_face_up",
        "bind_face_down",
        "removed",
        "persona_ride_active",
        "order_played_this_turn",
        "divine_skill_used",
        "vg_attacks_this_turn",
        "battles_this_turn",
        "gallmageheld_active",
        "amartinoa_active",
        "miracle_heal_active",
        "vg_skills_nullified",
        "sentinel_locked",
        "mulligan_flags",
        "mulligan_done",
        "went_second",
        "swapped_left",
        "swapped_right",
        # Brandt Gate / Impauldio mechanics
        "xceed_order_active",
        "automod_gauge",
        "impauldio_act_used",
        "impauldio_front_buff_active",
        "brec_zaalt_act_used",
        "croodelio_guard_used",
        "regalis_used",
        "rode_from_ride_deck_this_turn",
        "rg_drive_performed_this_turn",
    )

    def __init__(
        self,
        deck_name: str,
        nation: int,
        initial_main_deck: Tuple[int, ...],
        deck: List[int],
        ride_deck: List[int],
        starter_id: int,
        went_second: bool,
    ) -> None:
        self.deck_name: str = deck_name
        self.nation: int = nation
        self.initial_main_deck: Tuple[int, ...] = initial_main_deck
        self.deck: List[int] = deck
        self.ride_deck: List[int] = ride_deck
        self.crest_in_zone: bool = False
        self.energy: int = 0
        self.used_energy_draw: bool = False
        self.hand: List[int] = []
        self.known_hand_cards: List[int] = []
        self.circles: List[UnitSlot] = [UnitSlot() for _ in range(NUM_CIRCLES)]
        self.circles[0].place(starter_id)
        self.soul: List[int] = []
        self.drop: List[int] = []
        self.damage_cards: List[int] = []
        self.damage_face_up: List[bool] = []
        self.bind_face_down: List[int] = []
        self.removed: List[int] = []
        self.persona_ride_active: bool = False
        self.order_played_this_turn: bool = False
        self.divine_skill_used: bool = False
        self.vg_attacks_this_turn: int = 0
        self.battles_this_turn: int = 0
        self.gallmageheld_active: bool = False
        self.amartinoa_active: bool = False
        self.miracle_heal_active: bool = False
        self.vg_skills_nullified: bool = False
        self.sentinel_locked: bool = False
        self.mulligan_flags: List[bool] = [False, False, False, False, False]
        self.mulligan_done: bool = False
        self.went_second: bool = went_second
        self.swapped_left: bool = False
        self.swapped_right: bool = False
        self.xceed_order_active: bool = False
        self.automod_gauge: List[int] = []
        self.impauldio_act_used: bool = False
        self.impauldio_front_buff_active: bool = False
        self.brec_zaalt_act_used: bool = False
        self.croodelio_guard_used: bool = False
        self.regalis_used: bool = False
        self.rode_from_ride_deck_this_turn: bool = False
        self.rg_drive_performed_this_turn: bool = False

    @property
    def face_up_damage(self) -> int:
        return sum(1 for f in self.damage_face_up if f)

    @property
    def damage_count(self) -> int:
        return len(self.damage_cards)

    def add_hand_card(self, card_id: int, revealed_publicly: bool = False) -> None:
        self.hand.append(card_id)
        if revealed_publicly:
            self.known_hand_cards.append(card_id)

    def remove_hand_index(self, idx: int, revealed_publicly: bool = True) -> int:
        cid = self.hand.pop(idx)
        if revealed_publicly:
            try:
                self.known_hand_cards.remove(cid)
            except ValueError:
                pass
        if len(self.known_hand_cards) > len(self.hand):
            del self.known_hand_cards[len(self.hand):]
        return cid

    def pay_cb(self, cost: int) -> bool:
        if self.face_up_damage < cost:
            return False
        rem = cost
        for i in range(len(self.damage_face_up)):
            if rem == 0:
                break
            if self.damage_face_up[i]:
                self.damage_face_up[i] = False
                rem -= 1
        return True

    def counter_charge(self, amount: int) -> int:
        cc = 0
        for i in range(len(self.damage_face_up)):
            if cc >= amount:
                break
            if not self.damage_face_up[i]:
                self.damage_face_up[i] = True
                cc += 1
        return cc

    def pay_sb(self, cost: int) -> bool:
        if len(self.soul) < cost:
            return False
        for _ in range(cost):
            self.drop.append(self.soul.pop())
        return True

    def pay_eb(self, cost: int) -> bool:
        if self.energy < cost:
            return False
        self.energy -= cost
        return True

    def clone(self) -> PlayerState:
        p = PlayerState.__new__(PlayerState)
        p.deck_name = self.deck_name
        p.nation = self.nation
        p.initial_main_deck = self.initial_main_deck
        p.deck = self.deck.copy()
        p.ride_deck = self.ride_deck.copy()
        p.crest_in_zone = self.crest_in_zone
        p.energy = self.energy
        p.used_energy_draw = self.used_energy_draw
        p.hand = self.hand.copy()
        p.known_hand_cards = self.known_hand_cards.copy()
        p.circles = [c.clone() for c in self.circles]
        p.soul = self.soul.copy()
        p.drop = self.drop.copy()
        p.damage_cards = self.damage_cards.copy()
        p.damage_face_up = self.damage_face_up.copy()
        p.bind_face_down = self.bind_face_down.copy()
        p.removed = self.removed.copy()
        p.persona_ride_active = self.persona_ride_active
        p.order_played_this_turn = self.order_played_this_turn
        p.divine_skill_used = self.divine_skill_used
        p.vg_attacks_this_turn = self.vg_attacks_this_turn
        p.battles_this_turn = self.battles_this_turn
        p.gallmageheld_active = self.gallmageheld_active
        p.amartinoa_active = self.amartinoa_active
        p.miracle_heal_active = self.miracle_heal_active
        p.vg_skills_nullified = self.vg_skills_nullified
        p.sentinel_locked = self.sentinel_locked
        p.mulligan_flags = self.mulligan_flags.copy()
        p.mulligan_done = self.mulligan_done
        p.went_second = self.went_second
        p.swapped_left = self.swapped_left
        p.swapped_right = self.swapped_right
        p.xceed_order_active = self.xceed_order_active
        p.automod_gauge = self.automod_gauge.copy()
        p.impauldio_act_used = self.impauldio_act_used
        p.impauldio_front_buff_active = self.impauldio_front_buff_active
        p.brec_zaalt_act_used = self.brec_zaalt_act_used
        p.croodelio_guard_used = self.croodelio_guard_used
        p.regalis_used = self.regalis_used
        p.rode_from_ride_deck_this_turn = self.rode_from_ride_deck_this_turn
        p.rg_drive_performed_this_turn = self.rg_drive_performed_this_turn
        return p


class BattleState:
    """State of the currently resolving attack battle."""

    __slots__ = (
        "active",
        "attacker_circle",
        "target_circle",
        "boost_circles",
        "triple_boosted",
        "guard_cards",
        "guard_shield",
        "perfect_guarded",
        "drives_remaining",
        "damage_remaining",
        "trigger_card_id",
        "trigger_is_drive",
        "trigger_player",
        "pending_crit_assign",
        "pending_varga_restand",
        "pending_boulder_revives",
        "pending_painkiller_circle",
        "pending_rosarium_circles",
        "pending_discard_is_elem",
        "pending_ot_blessfavor_crit",
        "pending_ot_eldobreath",
        "vindschtar_drive",
        "pending_vindschtar_bind",
        "pending_ad_vorefront_circle",
        "pending_dekarcop_circle",
    )

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.active: bool = False
        self.attacker_circle: int = -1
        self.target_circle: int = -1
        self.boost_circles: List[int] = []
        self.triple_boosted: bool = False
        self.guard_cards: List[int] = []
        self.guard_shield: int = 0
        self.perfect_guarded: bool = False
        self.drives_remaining: int = 0
        self.damage_remaining: int = 0
        self.trigger_card_id: int = -1
        self.trigger_is_drive: bool = True
        self.trigger_player: int = 0
        self.pending_crit_assign: bool = False
        self.pending_varga_restand: bool = False
        self.pending_boulder_revives: int = 0
        self.pending_painkiller_circle: int = -1
        self.pending_rosarium_circles: List[int] = []
        self.pending_discard_is_elem: bool = False
        self.pending_ot_blessfavor_crit: bool = False
        self.pending_ot_eldobreath: bool = False
        self.vindschtar_drive: int = 0
        self.pending_vindschtar_bind: bool = False
        self.pending_ad_vorefront_circle: int = -1
        self.pending_dekarcop_circle: int = -1

    def clone(self) -> BattleState:
        b = BattleState.__new__(BattleState)
        b.active = self.active
        b.attacker_circle = self.attacker_circle
        b.target_circle = self.target_circle
        b.boost_circles = self.boost_circles.copy()
        b.triple_boosted = self.triple_boosted
        b.guard_cards = self.guard_cards.copy()
        b.guard_shield = self.guard_shield
        b.perfect_guarded = self.perfect_guarded
        b.drives_remaining = self.drives_remaining
        b.damage_remaining = self.damage_remaining
        b.trigger_card_id = self.trigger_card_id
        b.trigger_is_drive = self.trigger_is_drive
        b.trigger_player = self.trigger_player
        b.pending_crit_assign = self.pending_crit_assign
        b.pending_varga_restand = self.pending_varga_restand
        b.pending_boulder_revives = self.pending_boulder_revives
        b.pending_painkiller_circle = self.pending_painkiller_circle
        b.pending_rosarium_circles = self.pending_rosarium_circles.copy()
        b.pending_discard_is_elem = self.pending_discard_is_elem
        b.pending_ot_blessfavor_crit = self.pending_ot_blessfavor_crit
        b.pending_ot_eldobreath = self.pending_ot_eldobreath
        b.vindschtar_drive = self.vindschtar_drive
        b.pending_vindschtar_bind = self.pending_vindschtar_bind
        b.pending_ad_vorefront_circle = self.pending_ad_vorefront_circle
        b.pending_dekarcop_circle = self.pending_dekarcop_circle
        return b


class PendingSkill:
    """Serializable state for an in-progress optional skill prompt or target choice."""

    __slots__ = (
        "kind",
        "player",
        "source_circle",
        "resume_step",
        "revive_candidates",
        "revive_remaining",
        "revive_max_grade_sum",
        "revive_used_grades",
        "revive_used_ids",
        "revive_power_bonus",
        "revive_back_row_only",
        "top_cards",
        "extra_int",
    )

    def __init__(
        self,
        kind: str = "",
        player: int = 0,
        source_circle: int = 0,
        resume_step: str = "",
        revive_candidates: Optional[List[int]] = None,
        revive_remaining: int = 0,
        revive_max_grade_sum: int = 99,
        revive_used_grades: Optional[List[int]] = None,
        revive_used_ids: Optional[List[int]] = None,
        revive_power_bonus: int = 0,
        revive_back_row_only: bool = False,
        top_cards: Optional[List[int]] = None,
        extra_int: int = 0,
    ) -> None:
        self.kind: str = kind
        self.player: int = player
        self.source_circle: int = source_circle
        self.resume_step: str = resume_step
        self.revive_candidates: List[int] = revive_candidates if revive_candidates is not None else []
        self.revive_remaining: int = revive_remaining
        self.revive_max_grade_sum: int = revive_max_grade_sum
        self.revive_used_grades: List[int] = revive_used_grades if revive_used_grades is not None else []
        self.revive_used_ids: List[int] = revive_used_ids if revive_used_ids is not None else []
        self.revive_power_bonus: int = revive_power_bonus
        self.revive_back_row_only: bool = revive_back_row_only
        self.top_cards: List[int] = top_cards if top_cards is not None else []
        self.extra_int: int = extra_int

    def clone(self) -> PendingSkill:
        ps = PendingSkill.__new__(PendingSkill)
        ps.kind = self.kind
        ps.player = self.player
        ps.source_circle = self.source_circle
        ps.resume_step = self.resume_step
        ps.revive_candidates = self.revive_candidates.copy()
        ps.revive_remaining = self.revive_remaining
        ps.revive_max_grade_sum = self.revive_max_grade_sum
        ps.revive_used_grades = self.revive_used_grades.copy()
        ps.revive_used_ids = self.revive_used_ids.copy()
        ps.revive_power_bonus = self.revive_power_bonus
        ps.revive_back_row_only = self.revive_back_row_only
        ps.top_cards = self.top_cards.copy()
        ps.extra_int = self.extra_int
        return ps


class GameState:
    """Complete, self-contained, fast-cloneable state of a Cardfight!! Vanguard match."""

    __slots__ = (
        "players",
        "turn_player",
        "decision_player",
        "first_player",
        "turn_number",
        "phase",
        "winner",
        "win_reason",
        "step_count",
        "battle",
        "pending",
        "pending_queue",
    )

    def __init__(
        self,
        p0: PlayerState,
        p1: PlayerState,
        first_player: int,
    ) -> None:
        self.players: List[PlayerState] = [p0, p1]
        self.turn_player: int = first_player
        self.decision_player: int = first_player
        self.first_player: int = first_player
        self.turn_number: int = 1
        self.phase: Phase = Phase.MULLIGAN
        self.winner: int = -1  # -1 = ongoing, 0 = p0 wins, 1 = p1 wins, 2 = draw (rare)
        self.win_reason: str = ""
        self.step_count: int = 0
        self.battle: BattleState = BattleState()
        self.pending: Optional[PendingSkill] = None
        self.pending_queue: List[PendingSkill] = []

    @property
    def is_terminal(self) -> bool:
        return self.phase == Phase.GAME_OVER or self.winner != -1

    def clone(self) -> GameState:
        g = GameState.__new__(GameState)
        g.players = [self.players[0].clone(), self.players[1].clone()]
        g.turn_player = self.turn_player
        g.decision_player = self.decision_player
        g.first_player = self.first_player
        g.turn_number = self.turn_number
        g.phase = self.phase
        g.winner = self.winner
        g.win_reason = self.win_reason
        g.step_count = self.step_count
        g.battle = self.battle.clone()
        g.pending = self.pending.clone() if self.pending is not None else None
        g.pending_queue = [p.clone() for p in self.pending_queue]
        return g
