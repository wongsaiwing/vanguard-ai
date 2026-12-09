"""Model configuration presets for CPU testing and Google Colab T4 / L4 / A100 GPUs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

from vanguard_ai.engine.cards import DEFAULT_REGISTRY
from vanguard_ai.engine.env import BELIEF_DIM, ENTITY_FEAT_DIM, GLOBAL_FEAT_DIM, PRIV_FEAT_DIM


@dataclass
class ModelConfig:
    preset: str = "base"
    num_cards: int = len(DEFAULT_REGISTRY)
    entity_feat_dim: int = ENTITY_FEAT_DIM
    global_feat_dim: int = GLOBAL_FEAT_DIM
    priv_feat_dim: int = PRIV_FEAT_DIM
    belief_dim: int = BELIEF_DIM
    card_embed_dim: int = 32
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    ffn_mult: int = 4
    dropout: float = 0.05
    card_id_dropout: float = 0.10  # Forces generalization via structured card features

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> ModelConfig:
        return cls(**d)

    @classmethod
    def from_preset(cls, preset: str, num_cards: int = len(DEFAULT_REGISTRY)) -> ModelConfig:
        presets = {
            "tiny": dict(d_model=96, n_heads=4, n_layers=2, card_embed_dim=16, ffn_mult=2, dropout=0.0),
            "fast": dict(d_model=128, n_heads=4, n_layers=3, card_embed_dim=20, ffn_mult=2, dropout=0.05),
            "small": dict(d_model=160, n_heads=4, n_layers=3, card_embed_dim=24, ffn_mult=3, dropout=0.05),
            "base": dict(d_model=256, n_heads=8, n_layers=4, card_embed_dim=32, ffn_mult=4, dropout=0.05),
            "large": dict(d_model=384, n_heads=8, n_layers=6, card_embed_dim=48, ffn_mult=4, dropout=0.05),
        }
        if preset not in presets:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {list(presets.keys())}.")
        return cls(preset=preset, num_cards=num_cards, **presets[preset])
