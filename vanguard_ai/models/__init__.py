"""Neural network models, configuration presets, and fast CPU/FP16 inference utilities."""

from .config import ModelConfig
from .fast_export import (
    export_compact_fp16_checkpoint,
    load_fast_inference_model,
    optimize_model_for_cpu,
)
from .network import NetworkOutput, VanguardTransformerNet

__all__ = [
    "ModelConfig",
    "NetworkOutput",
    "VanguardTransformerNet",
    "export_compact_fp16_checkpoint",
    "load_fast_inference_model",
    "optimize_model_for_cpu",
]
