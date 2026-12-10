import torch
from torch import nn

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max  # 448


@torch.no_grad()
def quantize_fp8_weights(model, skip=("lora", "lm_head")):
    """Post-training FP8 (e4m3) weight-only quantization of a model's linear layers.

    Each weight is scaled per output channel so its largest value maps to the FP8
    maximum, rounded to float8_e4m3fn and dequantized back into the weight's own dtype
    ("fake quantization"). The model's outputs are those of a model that stores the
    weights in FP8 (1 byte + one scale per output channel) and dequantizes them for the
    matmul, but this works on any GPU and needs no FP8 kernels.

    Linear layers whose name contains one of `skip` are kept as they are: unmerged LoRA
    layers and lm_head (the output projection, sensitive to precision). FlanT5SLT merges
    LoRA into the base weights first (as pruning does), so those get quantized too.

    Returns the number of quantized layers and weights, plus the weight bytes stored in
    the weights' current dtype and as FP8 (weights + fp32 scales).
    """
    layers, params, bytes_before, bytes_fp8 = 0, 0, 0, 0
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or any(s in name for s in skip):
            continue
        w = module.weight
        scale = w.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_MAX
        q = (w.float() / scale).to(FP8)
        w.copy_((q.float() * scale).to(w.dtype))
        layers += 1
        params += w.numel()
        bytes_before += w.numel() * w.element_size()
        bytes_fp8 += q.numel() * q.element_size() + scale.numel() * 4
    return {
        "layers": layers,
        "params": params,
        "bytes_before": bytes_before,
        "bytes_fp8": bytes_fp8,
    }
