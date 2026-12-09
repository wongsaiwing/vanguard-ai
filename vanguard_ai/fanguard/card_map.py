"""Exact card ID, name, and board-slot mapping between FanGuard (fanguard-d.pages.dev) and VanguardEngine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from vanguard_ai.engine.cards import CardRegistry, DEFAULT_REGISTRY
from vanguard_ai.engine.constants import (
    CIRCLE_BC,
    CIRCLE_BL,
    CIRCLE_BR,
    CIRCLE_FL,
    CIRCLE_FR,
    CIRCLE_VC,
)

# Verified live on https://fanguard-d.pages.dev/ via DOM bounding-box inspection:
# FanGuard slot 0 = Front-Left, 1 = VC (.vg), 2 = Front-Right, 3 = Back-Left, 4 = Back-Center, 5 = Back-Right
FG_SLOT_TO_CIRCLE: Dict[int, int] = {
    0: CIRCLE_FL,
    1: CIRCLE_VC,
    2: CIRCLE_FR,
    3: CIRCLE_BL,
    4: CIRCLE_BC,
    5: CIRCLE_BR,
}

CIRCLE_TO_FG_SLOT: Dict[int, int] = {v: k for k, v in FG_SLOT_TO_CIRCLE.items()}

# Default bundled FanGuard JSON decklist matching the user's exact Impauldio DZ-SS23 deck
IMPAULDIO_FANGUARD_DECK_PATH: Path = (
    Path(__file__).resolve().parent.parent.parent / "decks" / "impauldio_fanguard.json"
)

# Verified FanGuard card IDs (including common reprints) -> VanguardEngine internal card codes
FANGUARD_ID_TO_CODE: Dict[str, str] = {
    # Universal
    "DZ-SD01/005": "GEN_ENERGY",
    "energy-generator": "GEN_ENERGY",
    "D-PR/264": "GEN_ELEM",
    "DZ-SS01/004": "GEN_ELEM",
    "D-SS05/001": "GEN_ELEM",
    "DZ-SS07/018": "GEN_ELEM",
    # Brandt Gate — Impauldio DZ-SS23 (all 21 deck cards verified in FanGuard catalog!)
    "DZ-BT04/092": "BG_IMP_G0",       # Falstather
    "DZ-BT04/088": "BG_IMP_G1",       # Inno Progrett
    "DZ-BT04/087": "BG_IMP_G2",       # Dras Evolia
    "DZ-BT04/008": "BG_IMP_G3",       # Destined One of Exceedance, Impauldio
    "DZ-SS22/139": "BG_IMP_G3",       # Impauldio reprint
    "DZ-BT11/029": "BG_AD_VOREFRONT", # Ad Vorefront
    "DZ-BT05/009": "BG_HEADWAY",      # Headway Router Dragon
    "DZ-SS22/179": "BG_HEADWAY",      # Headway Router Dragon reprint
    "DZ-SS23/036": "BG_BREC_ZAALT",   # X-CeeDaNCe, Brek Zaalt
    "DZ-SS23/016": "BG_CROODELIO",    # Saint of Stern Frost, Crudelio / Disciple of Stern, Croodelio
    "DZ-BT04/029": "BG_NEBULA",       # Nebula Invoke Dragon
    "DZ-BT10/007": "BG_VEARDOL",      # Veardol Heady
    "DZ-BT04/007": "BG_VINDSCHTAR",   # Sky-leap Conversion, Vindschtar
    "DZ-SS22/142": "BG_VINDSCHTAR",   # Vindschtar reprint
    "D-BT11/046": "BG_FLUCTUATE",     # Fluctuate Buster Barrage
    "DZ-SS10/019": "BG_SHROUD",       # Shroud in Darkness
    "DZ-SS07/019": "BG_SHROUD",       # Shroud in Darkness (EN set code)
    "D-BT06/047": "BG_PG",            # Planet Wall Dragon
    "D-SS05/044": "BG_CRIT_CLUSTER",  # Chain-like Cluster
    "D-PR/450": "BG_CRIT_CLUSTER",    # Chain-like Cluster PR
    "D-BT03/042": "BG_CRIT_DEKARCOP", # Patrol Robo, Dekarcop
    "D-SS12/102": "BG_CRIT_DEKARCOP", # Dekarcop reprint
    "DZ-BT07/056": "BG_CRIT_DEKARCOP",
    "DZ-BT13/062": "BG_CRIT_DEKARCOP",
    "DZ-BT06/033": "BG_FRONT_MATEYNA",# Endearing Vendor, Mateyna
    "DZ-SS15/041": "BG_FRONT_MATEYNA",
    "D-BT01/091": "BG_HEAL_NABILEM",  # Cardinal Prima, Nabilem
    "D-SS08/015": "BG_HEAL_NABILEM",
    "D-BT01/019": "BG_OT_ELDOBREATH", # Star Dragon Deity of Infinitude, Eldobreath
    "D-BT06/018": "BG_OT_ELDOBREATH",
    "DZ-BT01/021": "BG_OT_ELDOBREATH",
    "DZ-BT13/023": "BG_OT_ELDOBREATH",
    # Other well-known DivineZ Bosses (for exact opponent recognition when encountered on FanGuard!)
    "DZ-BT01/001": "DE_VARGA_G3",     # Fated One of Unparalleled, Varga Dragres
    "DZ-BT01/010": "KS_REZ_G3",       # Fated One of Miracles, Rezael
    "DZ-BT02/004": "DS_BLANG_G3",     # Fated One of Zero, Blangdmire
}

# Lowercase name aliases (English + FanGuard spellings + Japanese names) -> engine card codes
NAME_ALIAS_TO_CODE: Dict[str, str] = {
    "falstather": "BG_IMP_G0",
    "inno progrett": "BG_IMP_G1",
    "dras evolia": "BG_IMP_G2",
    "destined one of exceedance, impauldio": "BG_IMP_G3",
    "凌駕の宿命者 インバルディオ": "BG_IMP_G3",
    "ad vorefront": "BG_AD_VOREFRONT",
    "headway router dragon": "BG_HEADWAY",
    "x-ceedance, brek zaalt": "BG_BREC_ZAALT",
    "x-ceedance, brec zaalt": "BG_BREC_ZAALT",
    "x-ceedance, brec zault": "BG_BREC_ZAALT",
    "x-ceedance ブレク・ザールト": "BG_BREC_ZAALT",
    "saint of stern frost, crudelio": "BG_CROODELIO",
    "disciple of stern, croodelio": "BG_CROODELIO",
    "冷厳の聖徒 クルーデリオ": "BG_CROODELIO",
    "nebula invoke dragon": "BG_NEBULA",
    "veardol heady": "BG_VEARDOL",
    "ヴィアードル・ヘイデイ": "BG_VEARDOL",
    "sky-leap conversion, vindschtar": "BG_VINDSCHTAR",
    "飛空変形 ヴィンスター": "BG_VINDSCHTAR",
    "fluctuate buster barrage": "BG_FLUCTUATE",
    "shroud in darkness": "BG_SHROUD",
    "planet wall dragon": "BG_PG",
    "elementaria sanctitude": "GEN_ELEM",
    "chain-like cluster": "BG_CRIT_CLUSTER",
    "patrol robo, dekarcop": "BG_CRIT_DEKARCOP",
    "endearing vendor, mateyna": "BG_FRONT_MATEYNA",
    "cardinal prima, nabilem": "BG_HEAL_NABILEM",
    "star dragon deity of infinitude, eldobreath": "BG_OT_ELDOBREATH",
}

# Generic same-grade proxy codes so the AI plays cleanly against ANY of FanGuard's 7,853 D Standard cards!
_PROXY_BY_GRADE: Dict[int, str] = {
    0: "DE_VARGA_G0",
    1: "DE_BOOSTER",
    2: "DE_TWINPULSIVE",
    3: "DE_VARGA_G3",
}


def _strip_lang_suffix(fg_id: str) -> str:
    s = fg_id.strip()
    for suf in ("EN", "JP", "KR", "TH"):
        if s.endswith(suf) and len(s) > len(suf) + 3 and "/" in s:
            return s[: -len(suf)]
    return s


def resolve_fanguard_card_id(
    fg_id: str = "",
    name: str = "",
    grade: int = 1,
    is_trigger: bool = False,
    is_sentinel: bool = False,
    registry: CardRegistry = DEFAULT_REGISTRY,
) -> int:
    """Resolve a FanGuard card ID or name to a VanguardEngine card_id (with exact-grade proxy fallback)."""
    # 1. Exact FanGuard ID lookup (with or without EN/JP suffix)
    if fg_id:
        base_id = _strip_lang_suffix(fg_id)
        code = FANGUARD_ID_TO_CODE.get(fg_id) or FANGUARD_ID_TO_CODE.get(base_id)
        if code is not None:
            return registry.by_code(code).card_id

    # 2. Exact / alias name lookup
    if name:
        low = name.strip().lower()
        code = NAME_ALIAS_TO_CODE.get(low)
        if code is not None:
            return registry.by_code(code).card_id
        for c in registry.cards:
            if c.name.lower() == low:
                return c.card_id

    # 3. Clean grade/role proxy for unseen opponent cards across FanGuard's 7,853-card catalog
    if is_sentinel:
        return registry.by_code("DE_PG").card_id
    if is_trigger:
        return registry.by_code("DE_CRIT_1").card_id
    g = max(0, min(3, int(grade)))
    return registry.by_code(_PROXY_BY_GRADE[g]).card_id


def load_impauldio_fanguard_deck_json() -> dict:
    """Load the verified Impauldio FanGuard JSON decklist."""
    return json.loads(IMPAULDIO_FANGUARD_DECK_PATH.read_text(encoding="utf-8"))
