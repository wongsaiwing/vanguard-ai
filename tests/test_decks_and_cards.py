"""Tests for CardRegistry, structured card features, and official Standard Fighter's Rules deck validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vanguard_ai.engine.cards import CARD_FEAT_DIM, DEFAULT_REGISTRY
from vanguard_ai.engine.constants import MAIN_DECK_SIZE, Nation, TriggerType
from vanguard_ai.engine.decks import DECK_NAMES, DEFAULT_DECKS, DeckSpec, load_deck_from_json, validate_deck


def test_default_registry_integrity() -> None:
    assert len(DEFAULT_REGISTRY) >= 60
    mat = DEFAULT_REGISTRY.feature_matrix
    assert mat.shape == (len(DEFAULT_REGISTRY) + 1, CARD_FEAT_DIM)
    # Padding row must be all zeros
    assert float(mat[-1].sum()) == 0.0
    for c in DEFAULT_REGISTRY.cards:
        assert DEFAULT_REGISTRY.get(c.card_id) is c
        assert DEFAULT_REGISTRY.by_code(c.code) is c
        assert DEFAULT_REGISTRY.by_name(c.name) is c


def test_all_default_decks_pass_official_standard_rules() -> None:
    assert len(DECK_NAMES) == 5
    assert "impauldio" in DECK_NAMES
    for name, deck in DEFAULT_DECKS.items():
        validate_deck(deck, DEFAULT_REGISTRY)
        assert len(deck.main_deck_ids) == MAIN_DECK_SIZE
        assert len(deck.ride_deck_ids) == 4
        # Check exactly 16 triggers, 1 OverTrigger, 4 Heals, 4 Sentinels
        trigs = [DEFAULT_REGISTRY.get(cid).trigger for cid in deck.main_deck_ids]
        assert sum(1 for t in trigs if t != TriggerType.NONE) == 16
        assert sum(1 for t in trigs if t == TriggerType.OVER) == 1
        assert sum(1 for t in trigs if t == TriggerType.HEAL) == 4
        sents = sum(1 for cid in deck.main_deck_ids if DEFAULT_REGISTRY.get(cid).is_sentinel)
        assert sents == 4


def test_validate_deck_rejects_illegal_decks() -> None:
    varga = DEFAULT_DECKS["varga_dragres"]
    # Wrong deck size (49 cards)
    bad_size = DeckSpec(
        name="bad_size",
        nation=varga.nation,
        ride_deck_ids=varga.ride_deck_ids,
        crest_id=varga.crest_id,
        main_deck_ids=varga.main_deck_ids[:-1],
    )
    with pytest.raises(ValueError, match="main deck"):
        validate_deck(bad_size, DEFAULT_REGISTRY)

    # Off-nation card
    ks_card = DEFAULT_REGISTRY.by_code("KS_CADWALLA").card_id
    bad_nation = DeckSpec(
        name="bad_nation",
        nation=varga.nation,
        ride_deck_ids=varga.ride_deck_ids,
        crest_id=varga.crest_id,
        main_deck_ids=(ks_card,) + varga.main_deck_ids[1:],
    )
    with pytest.raises(ValueError, match="off-nation"):
        validate_deck(bad_nation, DEFAULT_REGISTRY)

    # Exceeds 4 copies (replace 1 card with 4th main copy of Varga G3 -> 5 total with ride deck!)
    varga_g3 = DEFAULT_REGISTRY.by_code("DE_VARGA_G3").card_id
    boulder = DEFAULT_REGISTRY.by_code("DE_BOULDER").card_id
    mod_list = list(varga.main_deck_ids)
    mod_list[mod_list.index(boulder)] = varga_g3
    bad_copies = DeckSpec(
        name="bad_copies",
        nation=varga.nation,
        ride_deck_ids=varga.ride_deck_ids,
        crest_id=varga.crest_id,
        main_deck_ids=tuple(mod_list),
    )
    with pytest.raises(ValueError, match="copy limit"):
        validate_deck(bad_copies, DEFAULT_REGISTRY)


def test_load_custom_deck_from_json(tmp_path: Path) -> None:
    custom = {
        "name": "custom_varga",
        "nation": "DRAGON_EMPIRE",
        "ride_deck": ["DE_VARGA_G0", "DE_VARGA_G1", "DE_VARGA_G2", "DE_VARGA_G3"],
        "main_deck": [
            {"code": "DE_VARGA_G3", "count": 3},
            {"code": "DE_BOULDER", "count": 4},
            {"code": "DE_BLAZEMBAR", "count": 4},
            {"code": "DE_TWINPULSIVE", "count": 4},
            {"code": "DE_CYCLER", "count": 4},
            {"code": "DE_ORDER", "count": 3},
            {"code": "DE_MIDHAT", "count": 4},
            {"code": "DE_BOOSTER", "count": 4},
            {"code": "DE_PG", "count": 3},
            {"code": "GEN_ELEM", "count": 1},
            {"code": "DE_CRIT_1", "count": 4},
            {"code": "DE_CRIT_2", "count": 4},
            {"code": "DE_DRAW", "count": 3},
            {"code": "DE_HEAL", "count": 4},
            {"code": "DE_OT", "count": 1},
        ],
    }
    p = tmp_path / "custom_varga.json"
    p.write_text(json.dumps(custom))
    deck = load_deck_from_json(p, DEFAULT_REGISTRY)
    assert deck.name == "custom_varga"
    assert deck.nation == Nation.DRAGON_EMPIRE
    assert len(deck.main_deck_ids) == 50
