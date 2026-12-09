"""Card definitions, skill tags, structured neural card features, and CardRegistry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .constants import CardKind, Nation, OverTriggerBonus, TriggerType


# Skill capability bit/feature tags (used both by the rules engine and as neural features
# so the Transformer generalizes to unseen cards with similar mechanics!)
SKILL_TAGS: Tuple[str, ...] = (
    "starter_draw_second",      # 0: G0 starter: when rode upon, draw 1 if went 2nd
    "energy_generator",         # 1: Ride deck crest: Energy Generator
    "pg_unit",                  # 2: Unit Perfect Guard (Sentinel)
    "elementaria_sanctitude",   # 3: Blitz Order Sentinel (free vs Triple Drive)
    "energy_cycler_draw",       # 4: When discarded for Ride Deck: EB3 -> Draw 1
    "effect_front_20k",         # 5: Front trigger +5k shield vs G3+ VG
    "effect_draw_10k",          # 6: Draw trigger +5k shield on GC
    "effect_heal_counter",      # 7: Heal trigger +10k shield if attacker has 2+ crit or 2nd+ battle
    "varga_g1_ride",            # 8: Varga G1 ride line: on rode upon SC1
    "varga_g2_ride",            # 9: Varga G2 ride line: on VC place CB1 retire opp RG or draw 1
    "varga_vc",                 # 10: Varga Dragres VC + Divine Skill
    "boulder_axe",              # 11: When retired by Varga: CB1 revive +10k
    "blazembar",                # 12: On attack EB2 +5k & bounce-protect ally RG (or draw 1)
    "midhat_cc",                # 13: ACT SB1 +5k; when retired by Varga CC1
    "twinpulsive",              # 14: On RC place SB1 +5k (+5k more if opp <= 2 RGs)
    "vg_booster_5k",            # 15: +5k while boosting VG
    "scorching_order",          # 16: Normal Order: EB3 retire opp RG & +5k to own unit
    "rezael_g1_ride",           # 17: Rezael G1 ride line: on rode upon SC1
    "rezael_g2_ride",           # 18: Rezael G2 ride line: on VC place CB1 draw 1 & mill 1
    "rezael_vc",                # 19: Rezael VC (revive up to 2 diff grades <= dmg) + Divine Skill
    "cadwalla_drop_10k",        # 20: When called from Drop: +10k
    "painkiller_angel",         # 21: End of boosted battle: SB1 retire self -> draw 1
    "teithfallt_filter",        # 22: ACT EB3 -> draw 1, discard 1
    "nobia_drop_cc",            # 23: When called from Drop: SB1 -> +5k & CC1
    "sajess_sb_10k",            # 24: On attack vs G3+: SB1 -> +10k
    "miracle_order",            # 25: Normal Order: CB1 draw 1 & revive G2- from drop
    "blangdmire_g1_ride",       # 26: Blangdmire G1 ride line: on rode upon SC2
    "blangdmire_g2_ride",       # 27: Blangdmire G2 ride line: on VC place bind 2 from soul & draw 1
    "blangdmire_vc",            # 28: Blangdmire VC (CB1 bind 2 draw 1 scale power) + Divine Skill
    "veidrock",                 # 29: On RC place CB1 SC2 draw 1; on attack EB3 +5k/+1 Crit
    "zamuug_ramp",              # 30: ACT retire self -> SC2 & bind 1 from soul
    "evoke_bind_scale",         # 31: CONT +2k per 2 face-down bound
    "steam_scara",              # 32: On RC place SC1; boosting +5k if >=4 bound
    "zero_shade",               # 33: On RC place EB2 bind 2 from soul & +10k
    "abyssal_order",            # 34: Normal Order: SC2, bind 1 from soul, CC1 if >=4 bound
    "lianorn_g1_ride",          # 35: Lianorn G1 ride line: on rode upon SC1
    "lianorn_g2_ride",          # 36: Lianorn G2 ride line: on VC place CB1 draw 1 & SC1
    "lianorn_vc",               # 37: Lianorn VC (SB1 Triple Boost + Drive+1; ACT CB1 revive G1-)
    "rosarium_restand",         # 38: After Triple-Boosted VG attack: CB1 restand +5k
    "diantha_revive",           # 39: On RC place CB1 revive G2- from drop
    "sucuse_boost",             # 40: When boosts VG: EB2 +5k & SC1
    "sylvan_10k_boost",         # 41: CONT +2k in back row; on place SC1
    "blooming_15k",             # 42: CONT +5k if 3 back-row RGs
    "condensation_order",       # 43: Normal Order: CB1 revive unit from drop +5k
    # Brandt Gate — Destined One of Exceedance, Impauldio (DZ-SS23 Meta Deck)
    "impauldio_g1_ride",        # 44: Inno Progrett: on ride from G0 -> place SYSTEM CODE: X-ceed token
    "impauldio_g2_ride",        # 45: Dras Evolia: when rode upon by Impauldio -> top deck to AutoMOD gauge, may take 1 gauge to hand
    "impauldio_vc",             # 46: Destined One of Exceedance, Impauldio: ACT CB1 drop->gauge, top 5 call G3-, front +5k/2 gauges; Divine Skill CB1+disc -> +1 Crit / +2 Drive
    "ad_vorefront",             # 47: Ad Vorefront: end of boost EB2(free@4g)&retire -> draw 1; on Impauldio ACT gauge -> +5k to 1(or 2) units
    "headway_router",           # 48: Headway Router Dragon: on RC place if >=1g EB3 top 5 call diff-name G<=VG; boost @>=5g SB1 +5k
    "brec_zaalt",               # 49: X-CeeDaNCe, Brec Zaalt: on discard during turn mill 1 -> draw 1 & may SC1; ACT Drop/Gauge remove -> next VG CB -1
    "croodelio",                # 50: Disciple of Stern, Croodelio: on ride-phase discard top 7 search G3+ non-Regalis; Drop when G3+ VG attacked bind self -> VG +10k
    "nebula_invoke",            # 51: Nebula Invoke Dragon: on attack SB1 +5k (+15k @>=5g); GC @>=4g Shield +15k (20k total)
    "veardol_heady",            # 52: Veardol Heady: on RC place @>=2g SB2 draw 1; end of unboosted 1st battle vs G3+ CB1 -> Stand
    "vindschtar",               # 53: Sky-leap Conversion, Vindschtar: CONT @>=2g +5k, @>=8g drive can't reduce; on attack @>=4g CB1 -> drive check (drive -1), bind end of battle
    "fluctuate_barrage",        # 54: Fluctuate Buster Barrage (G2 Blitz Order): call up to 2 diff-name G2+ from Drop to GC, +10k to a unit
    "shroud_darkness",          # 55: Shroud in Darkness (G3 Regalis Normal Order): free if didn't ride from ride deck else CB1 -> call up to 2 diff-name non-sentinel sum<=VG from drop; if <=1 put to soul
    "soul_crit_2k",             # 56: Patrol Robo, Dekarcop: end of boost put to soul -> +2k to a unit
    "front_gc_soul",            # 57: Endearing Vendor, Mateyna: when retired from GC -> may put into soul
)

SKILL_TAG_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(SKILL_TAGS)}
NUM_SKILL_TAGS = len(SKILL_TAGS)

# Semantic capability buckets (12 high-level properties for cross-card generalization!)
# [0: multi_attack/restand, 1: draw/filter, 2: retire_opp, 3: revive_drop,
#  4: power_pump, 5: crit_pressure, 6: soul_charge, 7: bind_ramp,
#  8: counter_charge, 9: guard_restrict, 10: sentinel_guard, 11: divine_skill]
NUM_SEMANTIC_CAPS = 12

# Structured card feature vector dimension:
# grade(5 onehot) + power(1) + shield(1) + crit(1) + drive(1) + kind(6 onehot)
# + trigger(6 onehot) + nation(7 onehot) + flags(5: boost, intercept, persona, sentinel, divine)
# + semantic_caps(12) = 45 dense features!
CARD_FEAT_DIM = 45


@dataclass(frozen=True)
class CardDef:
    card_id: int
    code: str
    name: str
    nation: Nation
    kind: CardKind
    grade: int
    power: int
    shield: int
    critical: int = 1
    base_drive: int = 1
    trigger: TriggerType = TriggerType.NONE
    over_bonus: OverTriggerBonus = OverTriggerBonus.NONE
    has_boost: bool = False
    has_intercept: bool = False
    has_persona_ride: bool = False
    is_sentinel: bool = False
    has_divine_skill: bool = False
    max_copies: int = 4
    skills: Tuple[str, ...] = field(default_factory=tuple)
    semantic_caps: Tuple[int, ...] = field(default_factory=tuple)

    def has_skill(self, tag: str) -> bool:
        return tag in self.skills

    def to_feature_vector(self) -> np.ndarray:
        """Return fixed-size dense feature vector describing this card's mechanics."""
        vec = np.zeros(CARD_FEAT_DIM, dtype=np.float32)
        g = max(0, min(4, self.grade))
        vec[g] = 1.0
        vec[5] = self.power / 15000.0
        vec[6] = self.shield / 20000.0
        vec[7] = float(self.critical)
        vec[8] = self.base_drive / 2.0
        vec[9 + int(self.kind)] = 1.0           # 9..14 (6)
        vec[15 + int(self.trigger)] = 1.0       # 15..20 (6)
        vec[21 + int(self.nation)] = 1.0        # 21..27 (7)
        vec[28] = 1.0 if self.has_boost else 0.0
        vec[29] = 1.0 if self.has_intercept else 0.0
        vec[30] = 1.0 if self.has_persona_ride else 0.0
        vec[31] = 1.0 if self.is_sentinel else 0.0
        vec[32] = 1.0 if self.has_divine_skill else 0.0
        for cap_idx in self.semantic_caps:
            if 0 <= cap_idx < NUM_SEMANTIC_CAPS:
                vec[33 + cap_idx] = 1.0
        return vec


class CardRegistry:
    """Central immutable registry of all cards with fast integer lookup & precomputed features."""

    def __init__(self) -> None:
        self._cards: List[CardDef] = []
        self._by_code: Dict[str, CardDef] = {}
        self._by_name: Dict[str, CardDef] = {}
        self._feat_matrix: Optional[np.ndarray] = None

    def register(
        self,
        code: str,
        name: str,
        nation: Nation,
        kind: CardKind,
        grade: int,
        power: int = 0,
        shield: int = 0,
        critical: int = 1,
        base_drive: int = 1,
        trigger: TriggerType = TriggerType.NONE,
        over_bonus: OverTriggerBonus = OverTriggerBonus.NONE,
        has_boost: Optional[bool] = None,
        has_intercept: Optional[bool] = None,
        has_persona_ride: bool = False,
        is_sentinel: bool = False,
        has_divine_skill: bool = False,
        max_copies: int = 4,
        skills: Tuple[str, ...] = (),
        semantic_caps: Tuple[int, ...] = (),
    ) -> CardDef:
        if code in self._by_code:
            raise ValueError(f"Duplicate card code: {code}")
        is_unit = kind in (CardKind.NORMAL_UNIT, CardKind.TRIGGER_UNIT)
        if has_boost is None:
            has_boost = is_unit and grade in (0, 1)
        if has_intercept is None:
            has_intercept = is_unit and grade == 2
        if is_unit and grade >= 3 and base_drive == 1:
            base_drive = 2  # Twin Drive!! for Grade 3+

        cid = len(self._cards)
        card = CardDef(
            card_id=cid,
            code=code,
            name=name,
            nation=nation,
            kind=kind,
            grade=grade,
            power=power,
            shield=shield,
            critical=critical,
            base_drive=base_drive,
            trigger=trigger,
            over_bonus=over_bonus,
            has_boost=has_boost,
            has_intercept=has_intercept,
            has_persona_ride=has_persona_ride,
            is_sentinel=is_sentinel,
            has_divine_skill=has_divine_skill,
            max_copies=max_copies,
            skills=skills,
            semantic_caps=semantic_caps,
        )
        self._cards.append(card)
        self._by_code[code] = card
        self._by_name[name] = card
        self._feat_matrix = None
        return card

    def __len__(self) -> int:
        return len(self._cards)

    def get(self, card_id: int) -> CardDef:
        return self._cards[card_id]

    def by_code(self, code: str) -> CardDef:
        return self._by_code[code]

    def by_name(self, name: str) -> CardDef:
        return self._by_name[name]

    @property
    def cards(self) -> List[CardDef]:
        return self._cards

    @property
    def feature_matrix(self) -> np.ndarray:
        """Shape [num_cards + 1, CARD_FEAT_DIM] where last row is zero padding."""
        if self._feat_matrix is None:
            mat = np.zeros((len(self._cards) + 1, CARD_FEAT_DIM), dtype=np.float32)
            for i, c in enumerate(self._cards):
                mat[i] = c.to_feature_vector()
            self._feat_matrix = mat
        return self._feat_matrix


def build_default_registry() -> CardRegistry:
    """Populate the default Standard (DivineZ) CardRegistry covering 4 distinct archetypes."""
    reg = CardRegistry()

    # =========================================================================
    # UNIVERSAL / NATIONLESS CARDS
    # =========================================================================
    reg.register(
        code="GEN_ENERGY",
        name="Energy Generator",
        nation=Nation.NONE,
        kind=CardKind.CREST,
        grade=0,
        max_copies=1,
        skills=("energy_generator",),
        semantic_caps=(1,),
    )
    reg.register(
        code="GEN_ELEM",
        name="Elementaria Sanctitude",
        nation=Nation.NONE,
        kind=CardKind.BLITZ_ORDER,
        grade=1,
        is_sentinel=True,
        max_copies=1,
        skills=("elementaria_sanctitude",),
        semantic_caps=(10,),
    )

    # =========================================================================
    # DECK 1: DRAGON EMPIRE — Fated One of Unparalleled, Varga Dragres
    # =========================================================================
    reg.register(
        code="DE_VARGA_G0", name="Varga Starter, Flame Hatchling",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.NORMAL_UNIT,
        grade=0, power=6000, shield=5000,
        skills=("starter_draw_second",), semantic_caps=(1,),
    )
    reg.register(
        code="DE_VARGA_G1", name="Monk of Unparalleled Flame, Retsuji",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("varga_g1_ride",), semantic_caps=(6,),
    )
    reg.register(
        code="DE_VARGA_G2", name="Twin-Blade Dragon, Shuura",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("varga_g2_ride",), semantic_caps=(1, 2),
    )
    reg.register(
        code="DE_VARGA_G3", name="Fated One of Unparalleled, Varga Dragres",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.NORMAL_UNIT,
        grade=3, power=13000, shield=0, has_persona_ride=True, has_divine_skill=True,
        skills=("varga_vc",), semantic_caps=(0, 2, 4, 11),
    )
    reg.register(
        code="DE_BOULDER", name="Boulder Axe Dragon",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("boulder_axe",), semantic_caps=(0, 3, 4),
    )
    reg.register(
        code="DE_BLAZEMBAR", name="Blazembar Dragon",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("blazembar",), semantic_caps=(1, 4),
    )
    reg.register(
        code="DE_TWINPULSIVE", name="Twinpulsive Dragon",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("twinpulsive",), semantic_caps=(4,),
    )
    reg.register(
        code="DE_CYCLER", name="Dragritter, Falhart",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("energy_cycler_draw",), semantic_caps=(1,),
    )
    reg.register(
        code="DE_MIDHAT", name="Stealth Fiend, Midhat",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("midhat_cc",), semantic_caps=(4, 8),
    )
    reg.register(
        code="DE_BOOSTER", name="Flame-Wielding Dragritter, Halbe",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("vg_booster_5k",), semantic_caps=(4,),
    )
    reg.register(
        code="DE_PG", name="Twin Buckler Dragon",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.NORMAL_UNIT,
        grade=1, power=6000, shield=0, is_sentinel=True,
        skills=("pg_unit",), semantic_caps=(10,),
    )
    reg.register(
        code="DE_ORDER", name="Scorching Blade Command",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.NORMAL_ORDER,
        grade=2,
        skills=("scorching_order",), semantic_caps=(2, 4),
    )
    reg.register(
        code="DE_CRIT_1", name="Conduct Spark Dragon",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=15000, trigger=TriggerType.CRITICAL,
        semantic_caps=(5,),
    )
    reg.register(
        code="DE_CRIT_2", name="Blaze War Monk, Sougyou",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=15000, trigger=TriggerType.CRITICAL,
        semantic_caps=(5,),
    )
    reg.register(
        code="DE_DRAW", name="Stealth Dragon, Tensha Stead",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=4000, shield=5000, trigger=TriggerType.DRAW,
        skills=("effect_draw_10k",), semantic_caps=(1,),
    )
    reg.register(
        code="DE_HEAL", name="Dragritter, Alim",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=15000, trigger=TriggerType.HEAL,
        skills=("effect_heal_counter",), semantic_caps=(),
    )
    reg.register(
        code="DE_OT", name="Dragon Deity King of Resurgence, Dragveda",
        nation=Nation.DRAGON_EMPIRE, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=50000, trigger=TriggerType.OVER,
        over_bonus=OverTriggerBonus.DRAGVEDA, max_copies=1,
        semantic_caps=(0, 4),
    )

    # =========================================================================
    # DECK 2: KETER SANCTUARY — Fated One of Miracles, Rezael
    # =========================================================================
    reg.register(
        code="KS_REZ_G0", name="Divine Sister, Biscotti Starter",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.NORMAL_UNIT,
        grade=0, power=6000, shield=5000,
        skills=("starter_draw_second",), semantic_caps=(1,),
    )
    reg.register(
        code="KS_REZ_G1", name="Knight of Peaceful Dawn, Rezael",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("rezael_g1_ride",), semantic_caps=(6,),
    )
    reg.register(
        code="KS_REZ_G2", name="Knight of Radiant Sword, Rezael",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("rezael_g2_ride",), semantic_caps=(1, 3),
    )
    reg.register(
        code="KS_REZ_G3", name="Fated One of Miracles, Rezael",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.NORMAL_UNIT,
        grade=3, power=13000, shield=0, has_persona_ride=True, has_divine_skill=True,
        skills=("rezael_vc",), semantic_caps=(0, 3, 5, 11),
    )
    reg.register(
        code="KS_CADWALLA", name="Knight of Excision, Cadwalla",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("cadwalla_drop_10k",), semantic_caps=(3, 4),
    )
    reg.register(
        code="KS_TEITHFALLT", name="Spiral Cutie Angel, Teithfallt",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("teithfallt_filter",), semantic_caps=(1,),
    )
    reg.register(
        code="KS_CYCLER", name="Divine Sister, Biscotti",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("energy_cycler_draw",), semantic_caps=(1,),
    )
    reg.register(
        code="KS_SAJESS", name="Knight of Heavenly Sword, Sajess",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.NORMAL_UNIT,
        grade=3, power=13000, shield=0,
        skills=("sajess_sb_10k",), semantic_caps=(4,),
    )
    reg.register(
        code="KS_PAINKILLER", name="Painkiller Angel",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("painkiller_angel",), semantic_caps=(1,),
    )
    reg.register(
        code="KS_NOBIA", name="Celestial Angel, Nobia",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("nobia_drop_cc",), semantic_caps=(3, 4, 8),
    )
    reg.register(
        code="KS_PG", name="Aegis Mare, Aelred",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.NORMAL_UNIT,
        grade=1, power=6000, shield=0, is_sentinel=True,
        skills=("pg_unit",), semantic_caps=(10,),
    )
    reg.register(
        code="KS_ORDER", name="Sanctuary of Miracles",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.NORMAL_ORDER,
        grade=2,
        skills=("miracle_order",), semantic_caps=(1, 3),
    )
    reg.register(
        code="KS_CRIT_1", name="Blade Feather Dragon",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=15000, trigger=TriggerType.CRITICAL,
        semantic_caps=(5,),
    )
    reg.register(
        code="KS_CRIT_2", name="Alpak",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=15000, trigger=TriggerType.CRITICAL,
        semantic_caps=(5,),
    )
    reg.register(
        code="KS_FRONT", name="Bard of Heavenly Song, Alpacc",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=4000, shield=15000, trigger=TriggerType.FRONT,
        skills=("effect_front_20k",), semantic_caps=(4,),
    )
    reg.register(
        code="KS_HEAL", name="Remedy Angel",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=15000, trigger=TriggerType.HEAL,
        skills=("effect_heal_counter",), semantic_caps=(),
    )
    reg.register(
        code="KS_OT", name="Light Dragon Deity of Honors, Amartinoa",
        nation=Nation.KETER_SANCTUARY, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=50000, trigger=TriggerType.OVER,
        over_bonus=OverTriggerBonus.AMARTINOA, max_copies=1,
        semantic_caps=(1, 4),
    )

    # =========================================================================
    # DECK 3: DARK STATES — Fated One of Zero, Blangdmire
    # =========================================================================
    reg.register(
        code="DS_BLANG_G0", name="Wandering Zero, Blangd Hatchling",
        nation=Nation.DARK_STATES, kind=CardKind.NORMAL_UNIT,
        grade=0, power=6000, shield=5000,
        skills=("starter_draw_second",), semantic_caps=(1,),
    )
    reg.register(
        code="DS_BLANG_G1", name="Vacant Fang",
        nation=Nation.DARK_STATES, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("blangdmire_g1_ride",), semantic_caps=(6,),
    )
    reg.register(
        code="DS_BLANG_G2", name="Hollow Raptor",
        nation=Nation.DARK_STATES, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("blangdmire_g2_ride",), semantic_caps=(1, 7),
    )
    reg.register(
        code="DS_BLANG_G3", name="Fated One of Zero, Blangdmire",
        nation=Nation.DARK_STATES, kind=CardKind.NORMAL_UNIT,
        grade=3, power=13000, shield=0, has_persona_ride=True, has_divine_skill=True,
        skills=("blangdmire_vc",), semantic_caps=(1, 2, 4, 5, 7, 9, 11),
    )
    reg.register(
        code="DS_VEIDROCK", name="Veidrock Dragon",
        nation=Nation.DARK_STATES, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("veidrock",), semantic_caps=(1, 4, 5, 6),
    )
    reg.register(
        code="DS_EVOKE", name="Evoke Alchemist",
        nation=Nation.DARK_STATES, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("evoke_bind_scale",), semantic_caps=(4, 7),
    )
    reg.register(
        code="DS_CYCLER", name="Alchemic Cycler, Swirler",
        nation=Nation.DARK_STATES, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("energy_cycler_draw",), semantic_caps=(1,),
    )
    reg.register(
        code="DS_ZERO_SHADE", name="Zero Shade Dragon",
        nation=Nation.DARK_STATES, kind=CardKind.NORMAL_UNIT,
        grade=3, power=13000, shield=0,
        skills=("zero_shade",), semantic_caps=(4, 7),
    )
    reg.register(
        code="DS_ZAMUUG", name="Zamuug, Harbinger of Zero",
        nation=Nation.DARK_STATES, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("zamuug_ramp",), semantic_caps=(6, 7),
    )
    reg.register(
        code="DS_SCARA", name="Steam Scara, Zamal",
        nation=Nation.DARK_STATES, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("steam_scara",), semantic_caps=(4, 6),
    )
    reg.register(
        code="DS_PG", name="Recusal Hate Dragon",
        nation=Nation.DARK_STATES, kind=CardKind.NORMAL_UNIT,
        grade=1, power=6000, shield=0, is_sentinel=True,
        skills=("pg_unit",), semantic_caps=(10,),
    )
    reg.register(
        code="DS_ORDER", name="Abyssal Void Pact",
        nation=Nation.DARK_STATES, kind=CardKind.NORMAL_ORDER,
        grade=1,
        skills=("abyssal_order",), semantic_caps=(6, 7, 8),
    )
    reg.register(
        code="DS_CRIT_1", name="Diabolos Girls, Natalia",
        nation=Nation.DARK_STATES, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=15000, trigger=TriggerType.CRITICAL,
        semantic_caps=(5,),
    )
    reg.register(
        code="DS_CRIT_2", name="Hades Psyqualia Imp",
        nation=Nation.DARK_STATES, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=15000, trigger=TriggerType.CRITICAL,
        semantic_caps=(5,),
    )
    reg.register(
        code="DS_DRAW", name="Demonic Stone Dragon, Rockargour",
        nation=Nation.DARK_STATES, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=4000, shield=5000, trigger=TriggerType.DRAW,
        skills=("effect_draw_10k",), semantic_caps=(1,),
    )
    reg.register(
        code="DS_HEAL", name="Cardinal Fang, Phobos",
        nation=Nation.DARK_STATES, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=15000, trigger=TriggerType.HEAL,
        skills=("effect_heal_counter",), semantic_caps=(),
    )
    reg.register(
        code="DS_OT", name="Hades Dragon Deity of Resentment, Gallmageheld",
        nation=Nation.DARK_STATES, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=50000, trigger=TriggerType.OVER,
        over_bonus=OverTriggerBonus.GALLMAGEHELD, max_copies=1,
        semantic_caps=(4, 5),
    )

    # =========================================================================
    # DECK 4: STOICHEIA — Grand March of Full Bloom, Lianorn
    # =========================================================================
    reg.register(
        code="ST_LIA_G0", name="Marching Sprout, Lianorn",
        nation=Nation.STOICHEIA, kind=CardKind.NORMAL_UNIT,
        grade=0, power=6000, shield=5000,
        skills=("starter_draw_second",), semantic_caps=(1,),
    )
    reg.register(
        code="ST_LIA_G1", name="Budding Melody, Lianorn",
        nation=Nation.STOICHEIA, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("lianorn_g1_ride",), semantic_caps=(6,),
    )
    reg.register(
        code="ST_LIA_G2", name="Flourishing Song, Lianorn",
        nation=Nation.STOICHEIA, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("lianorn_g2_ride",), semantic_caps=(1, 6),
    )
    reg.register(
        code="ST_LIA_G3", name="Grand March of Full Bloom, Lianorn",
        nation=Nation.STOICHEIA, kind=CardKind.NORMAL_UNIT,
        grade=3, power=13000, shield=0, has_persona_ride=True,
        skills=("lianorn_vc",), semantic_caps=(1, 3, 4),
    )
    reg.register(
        code="ST_ROSARIUM", name="Rosarium Fairy",
        nation=Nation.STOICHEIA, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("rosarium_restand",), semantic_caps=(0, 4),
    )
    reg.register(
        code="ST_DIANTHA", name="Performing Petal, Diantha",
        nation=Nation.STOICHEIA, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("diantha_revive",), semantic_caps=(3,),
    )
    reg.register(
        code="ST_BLOOMING", name="Blooming Resonance, Resonance",
        nation=Nation.STOICHEIA, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("blooming_15k",), semantic_caps=(4,),
    )
    reg.register(
        code="ST_CYCLER", name="Forest Symphony Cycler",
        nation=Nation.STOICHEIA, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("energy_cycler_draw",), semantic_caps=(1,),
    )
    reg.register(
        code="ST_SUCUSE", name="Congratulatory Performance, Sucuse",
        nation=Nation.STOICHEIA, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("sucuse_boost",), semantic_caps=(4, 6),
    )
    reg.register(
        code="ST_SYLVAN", name="Sylvan Harmony Flute",
        nation=Nation.STOICHEIA, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("sylvan_10k_boost",), semantic_caps=(4, 6),
    )
    reg.register(
        code="ST_PG", name="Planar Prevent Dragon",
        nation=Nation.STOICHEIA, kind=CardKind.NORMAL_UNIT,
        grade=1, power=6000, shield=0, is_sentinel=True,
        skills=("pg_unit",), semantic_caps=(10,),
    )
    reg.register(
        code="ST_ORDER", name="Spiritual Body Condensation",
        nation=Nation.STOICHEIA, kind=CardKind.NORMAL_ORDER,
        grade=2,
        skills=("condensation_order",), semantic_caps=(3, 4),
    )
    reg.register(
        code="ST_CRIT_1", name="Aspiration Maiden, Alana",
        nation=Nation.STOICHEIA, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=15000, trigger=TriggerType.CRITICAL,
        semantic_caps=(5,),
    )
    reg.register(
        code="ST_CRIT_2", name="Frenzied Heiress",
        nation=Nation.STOICHEIA, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=15000, trigger=TriggerType.CRITICAL,
        semantic_caps=(5,),
    )
    reg.register(
        code="ST_FRONT", name="Serene Petal Maiden",
        nation=Nation.STOICHEIA, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=4000, shield=15000, trigger=TriggerType.FRONT,
        skills=("effect_front_20k",), semantic_caps=(4,),
    )
    reg.register(
        code="ST_HEAL", name="Sylvan Horned Beast, Zlatorog",
        nation=Nation.STOICHEIA, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=15000, trigger=TriggerType.HEAL,
        skills=("effect_heal_counter",), semantic_caps=(),
    )
    reg.register(
        code="ST_OT", name="Source Dragon Deity of Blessings, Blessfavor",
        nation=Nation.STOICHEIA, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=50000, trigger=TriggerType.OVER,
        over_bonus=OverTriggerBonus.BLESSFAVOR, max_copies=1,
        semantic_caps=(1, 4, 5),
    )

    # =========================================================================
    # DECK 5: BRANDT GATE — Destined One of Exceedance, Impauldio (DZ-SS23)
    # =========================================================================
    reg.register(
        code="BG_IMP_G0", name="Falstather",
        nation=Nation.BRANDT_GATE, kind=CardKind.NORMAL_UNIT,
        grade=0, power=6000, shield=5000,
        skills=("starter_draw_second",), semantic_caps=(1,),
    )
    reg.register(
        code="BG_IMP_G1", name="Inno Progrett",
        nation=Nation.BRANDT_GATE, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("impauldio_g1_ride",), semantic_caps=(4, 7),
    )
    reg.register(
        code="BG_IMP_G2", name="Dras Evolia",
        nation=Nation.BRANDT_GATE, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("impauldio_g2_ride",), semantic_caps=(1, 7),
    )
    reg.register(
        code="BG_IMP_G3", name="Destined One of Exceedance, Impauldio",
        nation=Nation.BRANDT_GATE, kind=CardKind.NORMAL_UNIT,
        grade=3, power=13000, shield=0, has_persona_ride=True, has_divine_skill=True,
        skills=("impauldio_vc",), semantic_caps=(1, 3, 4, 5, 7, 11),
    )
    reg.register(
        code="BG_AD_VOREFRONT", name="Ad Vorefront",
        nation=Nation.BRANDT_GATE, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("ad_vorefront",), semantic_caps=(1, 4, 7),
    )
    reg.register(
        code="BG_HEADWAY", name="Headway Router Dragon",
        nation=Nation.BRANDT_GATE, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("headway_router",), semantic_caps=(3, 4, 7),
    )
    reg.register(
        code="BG_BREC_ZAALT", name="X-CeeDaNCe, Brec Zaalt",
        nation=Nation.BRANDT_GATE, kind=CardKind.NORMAL_UNIT,
        grade=1, power=8000, shield=5000,
        skills=("brec_zaalt",), semantic_caps=(1, 6, 7, 8),
    )
    reg.register(
        code="BG_CROODELIO", name="Disciple of Stern, Croodelio",
        nation=Nation.BRANDT_GATE, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("croodelio",), semantic_caps=(1, 4),
    )
    reg.register(
        code="BG_NEBULA", name="Nebula Invoke Dragon",
        nation=Nation.BRANDT_GATE, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("nebula_invoke",), semantic_caps=(4, 7),
    )
    reg.register(
        code="BG_VEARDOL", name="Veardol Heady",
        nation=Nation.BRANDT_GATE, kind=CardKind.NORMAL_UNIT,
        grade=2, power=10000, shield=5000,
        skills=("veardol_heady",), semantic_caps=(0, 1, 7),
    )
    reg.register(
        code="BG_VINDSCHTAR", name="Sky-leap Conversion, Vindschtar",
        nation=Nation.BRANDT_GATE, kind=CardKind.NORMAL_UNIT,
        grade=3, power=13000, shield=0, has_persona_ride=True,
        skills=("vindschtar",), semantic_caps=(0, 1, 4, 7),
    )
    reg.register(
        code="BG_FLUCTUATE", name="Fluctuate Buster Barrage",
        nation=Nation.BRANDT_GATE, kind=CardKind.BLITZ_ORDER,
        grade=2, power=0, shield=0,
        skills=("fluctuate_barrage",), semantic_caps=(3, 4),
    )
    reg.register(
        code="BG_SHROUD", name="Shroud in Darkness",
        nation=Nation.NONE, kind=CardKind.NORMAL_ORDER,
        grade=3, power=0, shield=0, max_copies=1,
        skills=("shroud_darkness",), semantic_caps=(3, 6),
    )
    reg.register(
        code="BG_PG", name="Planet Wall Dragon",
        nation=Nation.BRANDT_GATE, kind=CardKind.NORMAL_UNIT,
        grade=1, power=6000, shield=0, is_sentinel=True,
        skills=("pg_unit",), semantic_caps=(10,),
    )
    reg.register(
        code="BG_CRIT_CLUSTER", name="Chain-like Cluster",
        nation=Nation.BRANDT_GATE, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=15000, trigger=TriggerType.CRITICAL,
        semantic_caps=(5,),
    )
    reg.register(
        code="BG_CRIT_DEKARCOP", name="Patrol Robo, Dekarcop",
        nation=Nation.BRANDT_GATE, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=4000, shield=15000, trigger=TriggerType.CRITICAL,
        skills=("soul_crit_2k",), semantic_caps=(4, 5, 6),
    )
    reg.register(
        code="BG_FRONT_MATEYNA", name="Endearing Vendor, Mateyna",
        nation=Nation.BRANDT_GATE, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=0, shield=15000, trigger=TriggerType.FRONT,
        skills=("front_gc_soul",), semantic_caps=(4, 6),
    )
    reg.register(
        code="BG_HEAL_NABILEM", name="Cardinal Prima, Nabilem",
        nation=Nation.BRANDT_GATE, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=15000, trigger=TriggerType.HEAL,
        semantic_caps=(),
    )
    reg.register(
        code="BG_OT_ELDOBREATH", name="Star Dragon Deity of Infinitude, Eldobreath",
        nation=Nation.BRANDT_GATE, kind=CardKind.TRIGGER_UNIT,
        grade=0, power=5000, shield=50000, trigger=TriggerType.OVER,
        over_bonus=OverTriggerBonus.ELDOBREATH, max_copies=1,
        semantic_caps=(4, 5),
    )

    return reg


DEFAULT_REGISTRY: CardRegistry = build_default_registry()
