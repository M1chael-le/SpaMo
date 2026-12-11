"""Post-training FP8 (e4m3) quantization of the T5 model with real FP8 storage (torchao).

Variants (no retraining, no calibration data):
  none       bf16 baseline (LoRA merged, like the others)
  fp8_w      weight-only: every T5 linear layer except lm_head is stored in FP8 with
             one scale per output channel and dequantized for the matmul (bf16 compute)
  fp8_w_all  fp8_w + lm_head and the shared token embedding in FP8 (one scale per
             output channel / per token row)
  fp8_w8a8   weights as fp8_w, and the inputs of those layers quantized to FP8 at run
             time with one scale per token, so the matmuls run as FP8 GEMMs on the GPU

torchao is not part of the SpaMo env; the FP8 jobs put it on PYTHONPATH
(see Batch/fp8_eval.sbatch).
"""
import time

import torch
from torch import nn

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max  # 448
VARIANTS = ("none", "fp8_w", "fp8_w_all", "fp8_w8a8")
ACT_SCALE_LB = 1e-12  # lower bound on max|row| for the dynamic activation scales


class FP8Embedding(nn.Module):
    """Token embedding stored in FP8 (e4m3) with one fp32 scale per token row."""

    def __init__(self, emb: nn.Embedding):
        super().__init__()
        w = emb.weight.detach()
        scale = w.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_MAX
        # stored as uint8 (the FP8 bit pattern): row indexing works for any dtype
        self.register_buffer("qweight", (w.float() / scale).to(FP8).view(torch.uint8))
        self.register_buffer("scale", scale)
        self.out_dtype = w.dtype
        self.num_embeddings, self.embedding_dim = w.shape
        self.padding_idx = emb.padding_idx

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        rows = self.qweight[ids].view(FP8).float() * self.scale[ids]
        return rows.to(self.out_dtype)


def _linear_filter(include_lm_head: bool):
    def keep(module, fqn):
        return (
            isinstance(module, nn.Linear)
            and "lora" not in fqn
            and (include_lm_head or "lm_head" not in fqn)
        )
    return keep


def tensor_bytes(t: torch.Tensor) -> int:
    """Bytes a tensor really occupies; quantized torchao tensors count their inner
    tensors (FP8 data + scales), not numel x the dtype they present to the outside."""
    if hasattr(t, "__tensor_flatten__"):
        names, _ = t.__tensor_flatten__()
        return sum(tensor_bytes(getattr(t, n)) for n in names)
    return t.numel() * t.element_size()


def model_bytes(module: nn.Module) -> int:
    # parameters()/buffers() skip duplicates, so shared/tied tensors count once
    return sum(tensor_bytes(t) for t in [*module.parameters(), *module.buffers()])


@torch.no_grad()
def quantize_t5(t5: nn.Module, variant: str) -> dict:
    """Quantize a (LoRA-merged) T5ForConditionalGeneration in place; returns statistics."""
    assert variant in VARIANTS, variant
    n_linear = sum(isinstance(m, nn.Linear) for m in t5.modules())
    if variant == "none":
        return {"quantized_linear_layers": 0, "linear_layers": n_linear}

    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Float8WeightOnlyConfig,
        PerRow,
        quantize_,
    )

    if variant == "fp8_w8a8":
        # activation_value_lb: torchao's per-token scale is max|row| / 448 with no lower
        # bound, so an all-zero row (e.g. a padded position) gets scale 0 and turns into
        # NaN (0/0), which attention then spreads over the whole sequence
        config = Float8DynamicActivationFloat8WeightConfig(
            granularity=PerRow(), activation_value_lb=ACT_SCALE_LB)
    else:
        config = Float8WeightOnlyConfig()
    include_head = variant == "fp8_w_all"
    names = [n for n, m in t5.named_modules() if _linear_filter(include_head)(m, n)]
    quantize_(t5, config, filter_fn=_linear_filter(include_head))

    if variant == "fp8_w_all":
        emb = t5.get_input_embeddings()
        assert t5.lm_head.weight is not emb.weight, "tied lm_head/embedding not supported"
        t5.set_input_embeddings(FP8Embedding(emb))  # shared, encoder and decoder
    return {"quantized_linear_layers": len(names), "linear_layers": n_linear}


def compress(model, variant: str) -> dict:
    """Merge LoRA into the T5 weights and quantize; times the whole step on the GPU."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if hasattr(model.t5_model, "merge_and_unload"):
        model.t5_model = model.t5_model.merge_and_unload()
    n_params = sum(p.numel() for p in model.t5_model.parameters())
    stats = quantize_t5(model.t5_model, variant)
    torch.cuda.synchronize()
    stats["compress_time_s"] = time.perf_counter() - t0
    stats["t5_size_gb"] = model_bytes(model.t5_model) / 1e9
    stats["model_size_gb"] = model_bytes(model) / 1e9
    stats["t5_params_m"] = n_params / 1e6
    return stats
