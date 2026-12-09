"""Competitive Standard (DivineZ) deck definitions, rule validator, and JSON deck loader."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from .cards import CardRegistry, DEFAULT_REGISTRY
from .constants import (
    CardKind,
    MAIN_DECK_SIZE,
    MAX_COPIES_PER_CARD,
    MAX_HEALS,
    MAX_OVER_TRIGGERS,
    MAX_SAME_TRIGGER_TYPE,
    MAX_SENTINELS,
    Nation,
    RIDE_DECK_UNITS,
    TOTAL_TRIGGERS,
    TriggerType,
)


@dataclass(frozen=True)
class DeckSpec:
    name: str
    nation: Nation
    ride_deck_ids: Tuple[int, int, int, int]  # (G0, G1, G2, G3)
    crest_id: int
    main_deck_ids: Tuple[int, ...]            # Exactly 50 card_ids


def validate_deck(deck: DeckSpec, registry: CardRegistry = DEFAULT_REGISTRY) -> None:
    """Strictly validate a deck against official Cardfight!! Vanguard Standard Fighter's Rules."""
    if len(deck.main_deck_ids) != MAIN_DECK_SIZE:
        raise ValueError(
            f"Deck '{deck.name}' main deck has {len(deck.main_deck_ids)} cards, expected {MAIN_DECK_SIZE}."
        )
    if len(deck.ride_deck_ids) != RIDE_DECK_UNITS:
        raise ValueError(
            f"Deck '{deck.name}' ride deck has {len(deck.ride_deck_ids)} units, expected {RIDE_DECK_UNITS}."
        )

    crest = registry.get(deck.crest_id)
    if crest.kind != CardKind.CREST:
        raise ValueError(f"Deck '{deck.name}' crest '{crest.name}' is not a CREST.")

    for expected_grade, cid in enumerate(deck.ride_deck_ids):
        card = registry.get(cid)
        if card.kind not in (CardKind.NORMAL_UNIT, CardKind.TRIGGER_UNIT):
            raise ValueError(f"Ride deck card '{card.name}' must be a unit.")
        if card.grade != expected_grade:
            raise ValueError(
                f"Ride deck slot {expected_grade} has grade {card.grade} card '{card.name}'."
            )
        if card.nation not in (deck.nation, Nation.NONE):
            raise ValueError(f"Ride deck card '{card.name}' nation mismatch.")

    all_ids = list(deck.main_deck_ids) + list(deck.ride_deck_ids)
    name_counts: Counter[str] = Counter()
    trigger_counts: Counter[TriggerType] = Counter()
    sentinels = 0

    for cid in all_ids:
        card = registry.get(cid)
        if card.nation not in (deck.nation, Nation.NONE):
            raise ValueError(
                f"Deck '{deck.name}' contains off-nation card '{card.name}' ({card.nation.name})."
            )
        name_counts[card.name] += 1
        if name_counts[card.name] > min(MAX_COPIES_PER_CARD, card.max_copies):
            raise ValueError(
                f"Deck '{deck.name}' exceeds copy limit for '{card.name}': {name_counts[card.name]}."
            )
        if card.is_sentinel:
            sentinels += 1
        if card.trigger != TriggerType.NONE:
            trigger_counts[card.trigger] += 1

    total_triggers = sum(trigger_counts.values())
    if total_triggers != TOTAL_TRIGGERS:
        raise ValueError(
            f"Deck '{deck.name}' has {total_triggers} triggers, expected {TOTAL_TRIGGERS}."
        )
    if trigger_counts[TriggerType.OVER] > MAX_OVER_TRIGGERS:
        raise ValueError(f"Deck '{deck.name}' has too many Over Triggers.")
    if trigger_counts[TriggerType.HEAL] > MAX_HEALS:
        raise ValueError(f"Deck '{deck.name}' has too many Heal Triggers.")
    for ttype in (TriggerType.CRITICAL, TriggerType.DRAW, TriggerType.FRONT):
        if trigger_counts[ttype] > MAX_SAME_TRIGGER_TYPE:
            raise ValueError(f"Deck '{deck.name}' has too many {ttype.name} triggers.")
    if sentinels > MAX_SENTINELS:
        raise ValueError(f"Deck '{deck.name}' has {sentinels} Sentinels, max {MAX_SENTINELS}.")


def _build_deck(
    name: str,
    nation: Nation,
    ride_codes: Tuple[str, str, str, str],
    main_counts: List[Tuple[str, int]],
    registry: CardRegistry = DEFAULT_REGISTRY,
) -> DeckSpec:
    ride_ids = tuple(registry.by_code(c).card_id for c in ride_codes)
    crest_id = registry.by_code("GEN_ENERGY").card_id
    main_ids: List[int] = []
    for code, count in main_counts:
        cid = registry.by_code(code).card_id
        main_ids.extend([cid] * count)
    deck = DeckSpec(
        name=name,
        nation=nation,
        ride_deck_ids=ride_ids,  # type: ignore[arg-type]
        crest_id=crest_id,
        main_deck_ids=tuple(main_ids),
    )
    validate_deck(deck, registry)
    return deck


def build_default_decks(registry: CardRegistry = DEFAULT_REGISTRY) -> Dict[str, DeckSpec]:
    """Return 4 tournament-legal Standard (DivineZ) decks spanning Aggro, Midrange, Control, Combo."""
    decks: Dict[str, DeckSpec] = {}

    decks["varga_dragres"] = _build_deck(
        name="varga_dragres",
        nation=Nation.DRAGON_EMPIRE,
        ride_codes=("DE_VARGA_G0", "DE_VARGA_G1", "DE_VARGA_G2", "DE_VARGA_G3"),
        main_counts=[
            ("DE_VARGA_G3", 3),
            ("DE_BOULDER", 4),
            ("DE_BLAZEMBAR", 4),
            ("DE_TWINPULSIVE", 4),
            ("DE_CYCLER", 4),
            ("DE_ORDER", 3),
            ("DE_MIDHAT", 4),
            ("DE_BOOSTER", 4),
            ("DE_PG", 3),
            ("GEN_ELEM", 1),
            ("DE_CRIT_1", 4),
            ("DE_CRIT_2", 4),
            ("DE_DRAW", 3),
            ("DE_HEAL", 4),
            ("DE_OT", 1),
        ],
        registry=registry,
    )

    decks["rezael"] = _build_deck(
        name="rezael",
        nation=Nation.KETER_SANCTUARY,
        ride_codes=("KS_REZ_G0", "KS_REZ_G1", "KS_REZ_G2", "KS_REZ_G3"),
        main_counts=[
            ("KS_REZ_G3", 3),
            ("KS_SAJESS", 4),
            ("KS_CADWALLA", 4),
            ("KS_TEITHFALLT", 4),
            ("KS_CYCLER", 4),
            ("KS_ORDER", 3),
            ("KS_PAINKILLER", 4),
            ("KS_NOBIA", 4),
            ("KS_PG", 3),
            ("GEN_ELEM", 1),
            ("KS_CRIT_1", 4),
            ("KS_CRIT_2", 4),
            ("KS_FRONT", 3),
            ("KS_HEAL", 4),
            ("KS_OT", 1),
        ],
        registry=registry,
    )

    decks["blangdmire"] = _build_deck(
        name="blangdmire",
        nation=Nation.DARK_STATES,
        ride_codes=("DS_BLANG_G0", "DS_BLANG_G1", "DS_BLANG_G2", "DS_BLANG_G3"),
        main_counts=[
            ("DS_BLANG_G3", 3),
            ("DS_ZERO_SHADE", 4),
            ("DS_VEIDROCK", 4),
            ("DS_EVOKE", 4),
            ("DS_CYCLER", 4),
            ("DS_ZAMUUG", 4),
            ("DS_SCARA", 4),
            ("DS_ORDER", 3),
            ("DS_PG", 3),
            ("GEN_ELEM", 1),
            ("DS_CRIT_1", 4),
            ("DS_CRIT_2", 4),
            ("DS_DRAW", 3),
            ("DS_HEAL", 4),
            ("DS_OT", 1),
        ],
        registry=registry,
    )

    decks["lianorn"] = _build_deck(
        name="lianorn",
        nation=Nation.STOICHEIA,
        ride_codes=("ST_LIA_G0", "ST_LIA_G1", "ST_LIA_G2", "ST_LIA_G3"),
        main_counts=[
            ("ST_LIA_G3", 3),
            ("ST_ROSARIUM", 4),
            ("ST_DIANTHA", 4),
            ("ST_BLOOMING", 4),
            ("ST_CYCLER", 4),
            ("ST_ORDER", 3),
            ("ST_SUCUSE", 4),
            ("ST_SYLVAN", 4),
            ("ST_PG", 3),
            ("GEN_ELEM", 1),
            ("ST_CRIT_1", 4),
            ("ST_CRIT_2", 4),
            ("ST_FRONT", 3),
            ("ST_HEAL", 4),
            ("ST_OT", 1),
        ],
        registry=registry,
    )

    decks["impauldio"] = _build_deck(
        name="impauldio",
        nation=Nation.BRANDT_GATE,
        ride_codes=("BG_IMP_G0", "BG_IMP_G1", "BG_IMP_G2", "BG_IMP_G3"),
        main_counts=[
            ("BG_IMP_G3", 3),
            ("BG_VINDSCHTAR", 1),
            ("BG_VEARDOL", 4),
            ("BG_CROODELIO", 4),
            ("BG_NEBULA", 3),
            ("BG_AD_VOREFRONT", 4),
            ("BG_HEADWAY", 4),
            ("BG_BREC_ZAALT", 4),
            ("BG_FLUCTUATE", 2),
            ("BG_SHROUD", 1),
            ("BG_PG", 3),
            ("GEN_ELEM", 1),
            ("BG_CRIT_CLUSTER", 4),
            ("BG_CRIT_DEKARCOP", 4),
            ("BG_FRONT_MATEYNA", 3),
            ("BG_HEAL_NABILEM", 4),
            ("BG_OT_ELDOBREATH", 1),
        ],
        registry=registry,
    )

    return decks


def load_deck_from_json(path: str | Path, registry: CardRegistry = DEFAULT_REGISTRY) -> DeckSpec:
    """Load and validate a custom user deck from a JSON file."""
    data = json.loads(Path(path).read_text())
    nation = Nation[data["nation"].upper()]
    ride_codes = tuple(data["ride_deck"])
    main_counts = [(item["code"], int(item["count"])) for item in data["main_deck"]]
    return _build_deck(
        name=data["name"],
        nation=nation,
        ride_codes=ride_codes,  # type: ignore[arg-type]
        main_counts=main_counts,
        registry=registry,
    )


DEFAULT_DECKS: Dict[str, DeckSpec] = build_default_decks(DEFAULT_REGISTRY)
DECK_NAMES: Tuple[str, ...] = tuple(DEFAULT_DECKS.keys())
