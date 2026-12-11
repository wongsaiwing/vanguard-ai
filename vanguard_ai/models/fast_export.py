"""Fast inference optimization & compact FP16/INT8 export for low-latency Windows PC deployment."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from vanguard_ai.models.config import ModelConfig
from vanguard_ai.models.network import VanguardTransformerNet


def optimize_model_for_cpu(
    model: VanguardTransformerNet,
    quantize_int8: bool = True,
    num_threads: int = 4,
) -> Tuple[nn.Module, bool]:
    """Optimize a trained VanguardTransformerNet for ultra-fast Windows/Linux CPU inference.

    Returns (optimized_model, quantized_ok).
    - Sets optimal CPU thread count (prevents OpenMP oversubscription on small batch=1..8 matmuls).
    - Applies PyTorch dynamic INT8 quantization on nn.Linear layers when supported (~1.8x-2.8x faster on x86).
    """
    model = copy.deepcopy(model).cpu().eval()
    if num_threads > 0:
        try:
            torch.set_num_threads(min(num_threads, max(1, torch.get_num_threads())))
        except Exception:
            pass

    if not quantize_int8:
        return model, False

    try:
        # Select best available quantization engine on Windows/Linux (fbgemm on x86_64, qnnpack on ARM)
        engines = list(torch.backends.quantized.supported_engines)
        if "fbgemm" in engines:
            torch.backends.quantized.engine = "fbgemm"
        elif "qnnpack" in engines:
            torch.backends.quantized.engine = "qnnpack"
        elif "onednn" in engines:
            torch.backends.quantized.engine = "onednn"
        else:
            return model, False

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.simplefilter("ignore", UserWarning)
            qmodel = torch.ao.quantization.quantize_dynamic(
                model,
                {nn.Linear},
                dtype=torch.qint8,
            )
        # Preserve `.config` attribute on quantized copy
        qmodel.config = model.config
        qmodel.eval()
        return qmodel, True
    except Exception:
        return model, False


def export_compact_fp16_checkpoint(
    src_checkpoint: str | Path,
    dst_path: str | Path,
) -> Dict[str, Any]:
    """Strip optimizer/training state & store FP16 inference weights (~5x-15x smaller for fast download!)."""
    src = Path(src_checkpoint)
    dst = Path(dst_path)
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict") or ckpt["model_state"]
    fp16_sd = {
        k: (v.half() if torch.is_floating_point(v) else v)
        for k, v in state_dict.items()
    }
    compact = {
        "model_config": ckpt["model_config"],
        "model_state_dict": fp16_sd,
        "dtype": "float16",
        "iteration": ckpt.get("iteration", 0),
        "learner_elo": ckpt.get("learner_elo", 1400.0),
        "best_vs_heuristic": ckpt.get("best_vs_heuristic", 0.0),
        "focus_deck": ckpt.get("focus_deck", "impauldio"),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(compact, dst)
    src_mb = src.stat().st_size / (1024 * 1024)
    dst_mb = dst.stat().st_size / (1024 * 1024)
    return {
        "src": str(src),
        "dst": str(dst),
        "src_mb": round(src_mb, 2),
        "dst_mb": round(dst_mb, 2),
        "compression_ratio": round(src_mb / max(1e-6, dst_mb), 2),
    }


def load_fast_inference_model(
    checkpoint_path: str | Path,
    device: str = "cpu",
    quantize_cpu_int8: Optional[bool] = None,
) -> Tuple[nn.Module, Dict[str, Any], bool]:
    """Load either a full checkpoint or a compact FP16 checkpoint, and auto-optimize for speed.

    Empirically on x86 CPUs, compact models (`tiny`/`fast`/`small`, d_model < 256) run ~1.6x faster
    in native L2-cached FP32 (~4.3 ms) than eager dynamic INT8 (~7.2 ms), so `quantize_cpu_int8=None`
    automatically uses FP32 for small models and INT8 for larger (`base`/`large`) models.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    mcfg = ModelConfig.from_dict(ckpt["model_config"])
    model = VanguardTransformerNet(mcfg)
    raw_sd = ckpt.get("model_state_dict") or ckpt["model_state"]
    # Cast FP16 compact weights cleanly back to FP32 before device/INT8 placement
    fp32_sd = {
        k: (v.float() if torch.is_floating_point(v) else v)
        for k, v in raw_sd.items()
    }
    model.load_state_dict(fp32_sd)
    model.eval()

    dev = torch.device(device)
    if dev.type == "cpu":
        use_q = (mcfg.d_model >= 256) if quantize_cpu_int8 is None else bool(quantize_cpu_int8)
        opt_model, is_q = optimize_model_for_cpu(model, quantize_int8=use_q)
        return opt_model, ckpt, is_q

    model.to(dev)
    return model, ckpt, False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a lightweight FP16 inference checkpoint (~1-3 MB) & benchmark Windows CPU latency."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Source best_model.pt or latest_checkpoint.pt")
    parser.add_argument("--out", type=str, default=None, help="Destination path (default: <src>_fast.pt)")
    parser.add_argument("--no-int8", action="store_true", help="Disable INT8 quantization benchmark")
    args = parser.parse_args()

    src = Path(args.checkpoint)
    dst = Path(args.out) if args.out else src.with_name(f"{src.stem}_fast.pt")
    info = export_compact_fp16_checkpoint(src, dst)
    print(
        f"[FastExport] 匯出完成：{info['dst']} "
        f"({info['src_mb']:.2f} MB -> {info['dst_mb']:.2f} MB, 縮小 {info['compression_ratio']:.1f}x)"
    )

    # Quick single-move latency benchmark
    from vanguard_ai.engine.env import encode_observation
    from vanguard_ai.engine.game import VanguardEngine

    eng = VanguardEngine()
    st = eng.new_game("impauldio", "varga_dragres")
    obs = encode_observation(eng, st, 0, include_privileged=False)

    model_fp32, _, _ = load_fast_inference_model(dst, device="cpu", quantize_cpu_int8=False)
    model_opt, _, is_q = load_fast_inference_model(dst, device="cpu", quantize_cpu_int8=not args.no_int8)

    def _bench(m: nn.Module, n: int = 40) -> float:
        g_dim = m.config.global_feat_dim
        eids = torch.from_numpy(obs.entity_ids).unsqueeze(0)
        ef = torch.from_numpy(obs.entity_feats).unsqueeze(0)
        em = torch.from_numpy(obs.entity_mask).unsqueeze(0)
        gf = torch.from_numpy(obs.global_feats[:g_dim]).unsqueeze(0)
        lm = torch.from_numpy(obs.legal_mask).unsqueeze(0)
        with torch.inference_mode():
            for _ in range(5):
                m(eids, ef, em, gf, lm)
            t0 = time.perf_counter()
            for _ in range(n):
                m(eids, ef, em, gf, lm)
            return (time.perf_counter() - t0) * 1000.0 / n

    ms_fp32 = _bench(model_fp32)
    ms_opt = _bench(model_opt)
    print(
        f"[FastExport] CPU 單次推論延遲：FP32 = {ms_fp32:.2f} ms | "
        f"{'INT8' if is_q else 'FP32'} = {ms_opt:.2f} ms ({ms_fp32 / max(1e-6, ms_opt):.2f}x 加速)"
    )


if __name__ == "__main__":
    main()
