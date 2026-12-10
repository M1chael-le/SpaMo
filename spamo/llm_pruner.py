"""
LLM-Pruner (Ma, Fang, Wang, NeurIPS 2023), block-wise variant, for the T5 of SpaMo.

Follows the official implementation (github.com/horseee/LLM-Pruner):
  - hf_prune.py               calibration and gradient computation
  - hf_llama_pruner.py        TaylorImportance
  - torch_pruning MetaPruner  prune_local (number of pruned channels, head grouping)

Groups (block-wise, paper Sec. 3.1 / Appendix B.1):
  attention head h: rows of q, k, v and columns of o that belong to h
  FFN neuron i:     row i of wi_0 and wi_1 (gate / up) and column i of wo (down)

Importance of a group (TaylorImportance, taylor=...):
  param_first   sum over elements of |w * dL/dw|                   (Element^1, code default)
  param_second  sum over elements of |w * acc_grad * w|            (acc_grad = mean of per-sample dL/dw^2)
  param_mix     sum over elements of |w * dL/dw - 0.5 w * acc_grad * w|  (Element^2)
  vectorize     |sum over elements of w * dL/dw| per channel        (Vector)
Per channel the values of all matrices in the group are combined with the group
reduction (default sum); for heads the channels of a head are then summed.

Adaptations to T5 / SpaMo (everything else follows the code above):
  - the loss is SpaMo's teacher-forced translation loss on training samples
    (LLM-Pruner: language-modelling loss on BookCorpus)
  - per-sample gradients for param_second / param_mix come from per-sample losses
    of one batched forward pass instead of batch-size-1 forwards (SpaMo's in-context
    prompt needs >= 2 samples); T5 treats samples independently, so the gradients are the same
  - the number of calibration samples is chosen so that the loss covers as many target
    tokens as the paper's 10 x 128 tokens (translations are much shorter than 128 tokens);
    the samples are processed in chunks and the gradient of the loss over all target tokens
    is accumulated, which equals one backward over the whole batch
  - bf16 instead of fp16 (T5 overflows in fp16)
  - layer ranges apply to the encoder and the decoder stack; the decoder's
    cross-attention heads are pruned like self-attention heads (optional)
"""
import random
import re
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from spamo.pruning import collect_prunable

TAYLOR_VARIANTS = ("param_first", "param_second", "param_mix", "vectorize")
_BLOCK_RE = re.compile(r"^(encoder|decoder)\.block\.(\d+)\.")


def _base(t5: nn.Module) -> nn.Module:
    return t5.get_base_model() if hasattr(t5, "get_base_model") else t5


def _ffn_matrices(ffn: nn.Module) -> List[nn.Linear]:
    """Out-channel matrices of the FFN (gate, up), as in the LLM-Pruner MLP group."""
    return [getattr(ffn, w) for w in ("wi_0", "wi_1", "wi") if hasattr(ffn, w)]


def calibration_batches(dataset, num_examples: int, seed: int, chunk_size: int) -> List[List]:
    """num_examples random training samples (no repeats), split into chunks of >= 2 samples."""
    idx = random.Random(seed).sample(range(len(dataset)), num_examples)
    chunks = [idx[i:i + chunk_size] for i in range(0, len(idx), chunk_size)]
    if len(chunks) > 1 and len(chunks[-1]) < 2:  # SpaMo's in-context prompt needs >= 2 samples
        last = chunks.pop()
        chunks[-1] = chunks[-1] + last
    return [dataset.collate_fn([dataset[i] for i in c]) for c in chunks]


def _forward(model, batch):
    """Teacher-forced T5 forward on SpaMo's visual prompt. Returns (outputs, targets)."""
    inputs = model.get_inputs(batch)
    visual_outputs, visual_masks = model.prepare_visual_inputs(inputs)
    visual_outputs = model.fusion_proj(visual_outputs)
    input_embeds, input_masks, output_tokens, targets = model.prepare_inputs(
        visual_outputs, visual_masks, inputs, "train", 0
    )
    outputs = model.t5_model(
        inputs_embeds=input_embeds,
        attention_mask=input_masks,
        decoder_attention_mask=output_tokens.attention_mask,
        labels=targets,
        return_dict=True,
    )
    return outputs, targets


def _token_losses(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of every target token, [batch, length] (0 at ignored positions)."""
    return F.cross_entropy(logits.float().transpose(1, 2), targets, ignore_index=-100, reduction="none")


def _per_sample_losses(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Token-mean cross-entropy of every sample, i.e. the loss of that sample alone."""
    n_tokens = (targets != -100).sum(1).clamp(min=1)
    return _token_losses(logits, targets).sum(1) / n_tokens


def _channel_importance(salience: torch.Tensor, dim: int, taylor: str) -> torch.Tensor:
    """
    dim=1: out-channels (rows of a Linear weight), dim=0: in-channels (columns).
    hf_llama_pruner.TaylorImportance: 'param*' -> salience.abs().sum(dim); 'vectorize' -> salience.sum(dim).abs()
    """
    if taylor == "vectorize":
        return salience.sum(dim).abs()
    return salience.abs().sum(dim)


def _reduce(group_imp: torch.Tensor, reduction: str) -> torch.Tensor:
    """TaylorImportance._reduce over the matrices of a group (dim 0; the root matrix comes first)."""
    if reduction == "sum":
        return group_imp.sum(0)
    if reduction == "mean":
        return group_imp.mean(0)
    if reduction == "max":
        return group_imp.max(0)[0]
    if reduction == "prod":
        return group_imp.prod(0)
    if reduction == "first":
        return group_imp[0]
    raise ValueError(f"Unknown group reduction: {reduction}")


def compute_importance(
    model,
    dataset,
    num_examples: int = 10,
    taylor: str = "param_first",
    group_reduction: str = "sum",
    seed: int = 42,
    chunk_size: int = 16,
) -> Dict:
    """
    LLM-Pruner Taylor importance of every attention head and FFN neuron of model.t5_model.

    A LoRA adapter is merged into the weights first, since the importance uses the
    effective weights W. Returns {"heads": {name: [n_heads]}, "ffn": {name: [d_ff]},
    "meta": {...}} in the format of spamo.pruning, so the same prune spec / apply code is used.
    """
    if taylor not in TAYLOR_VARIANTS:
        raise ValueError(f"taylor must be one of {TAYLOR_VARIANTS}, got {taylor}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if hasattr(model.t5_model, "merge_and_unload"):
        model.t5_model = model.t5_model.merge_and_unload()
    model.eval()  # hf_prune.py never calls model.train(); from_pretrained leaves the model in eval mode

    heads, ffns = collect_prunable(model.t5_model)
    weights = []
    for attn in heads.values():
        weights += [attn.q.weight, attn.k.weight, attn.v.weight, attn.o.weight]
    for ffn in ffns.values():
        weights += [m.weight for m in _ffn_matrices(ffn)] + [ffn.wo.weight]

    # Gradients only for the matrices of the groups (hf_prune.py enables all; same values here)
    requires_grad = {p: p.requires_grad for p in model.parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    for w in weights:
        w.requires_grad_(True)
    model.zero_grad(set_to_none=True)

    chunks = calibration_batches(dataset, num_examples, seed, chunk_size)
    acc_grad, grad = {}, {}

    def reseed():
        # identical random crops / in-context pairings in every pass over the chunks
        random.seed(seed)
        torch.manual_seed(seed)

    def forward(chunk):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            return _forward(model, model.transfer_batch_to_device(chunk, device, 0))

    try:
        if taylor in ("param_second", "param_mix"):
            # hf_prune.py: per sample, grad = grad * grad / num_examples, summed into acc_grad
            reseed()
            for chunk in chunks:
                outputs, targets = forward(chunk)
                losses = _per_sample_losses(outputs.logits, targets)
                for j in range(len(losses)):
                    losses[j].backward(retain_graph=j < len(losses) - 1)
                    for w in weights:
                        g = w.grad.float()
                        acc = g * g / num_examples
                        acc_grad[w] = acc_grad[w] + acc if w in acc_grad else acc
                        w.grad = None
                del outputs, losses

        # hf_prune.py: one loss over all examples (mean over all target tokens), used by every
        # variant; accumulated over chunks as sum of token losses / total number of target tokens
        reseed()
        total_loss, total_tokens = 0.0, 0
        for chunk in chunks:
            outputs, targets = forward(chunk)
            token_loss = _token_losses(outputs.logits, targets).sum()
            token_loss.backward()  # divided by the total token count below
            for w in weights:  # sum in fp32, not in the bf16 .grad
                g = w.grad.float()
                grad[w] = grad[w] + g if w in grad else g
                w.grad = None
            total_loss += token_loss.item()
            total_tokens += int((targets != -100).sum())
            del outputs, token_loss
        for w in weights:
            grad[w].div_(total_tokens)
        print(f"LLM-Pruner calibration loss = {total_loss / total_tokens:.4f} "
              f"({num_examples} samples, {total_tokens} target tokens, {len(chunks)} chunks)")

        def salience(w: torch.Tensor) -> torch.Tensor:
            wf = w.detach().float()
            first = wf * grad[w]
            if taylor in ("param_first", "vectorize"):
                return first
            second = wf * acc_grad[w] * wf
            if taylor == "param_second":
                return second
            return first - 0.5 * second  # param_mix (Linear branch of TaylorImportance)

        scores = {"heads": {}, "ffn": {}}
        with torch.no_grad():
            for name, attn in heads.items():
                per_channel = torch.stack([
                    _channel_importance(salience(attn.q.weight), 1, taylor),
                    _channel_importance(salience(attn.k.weight), 1, taylor),
                    _channel_importance(salience(attn.v.weight), 1, taylor),
                    _channel_importance(salience(attn.o.weight), 0, taylor),
                ])
                per_channel = _reduce(per_channel, group_reduction)
                # MetaPruner.prune_local: imp.view(-1, consecutive_groups).sum(1), consecutive_groups = head_dim
                scores["heads"][name] = per_channel.view(attn.n_heads, attn.key_value_proj_dim).sum(1).cpu()
            for name, ffn in ffns.items():
                per_channel = torch.stack(
                    [_channel_importance(salience(m.weight), 1, taylor) for m in _ffn_matrices(ffn)]
                    + [_channel_importance(salience(ffn.wo.weight), 0, taylor)]
                )
                scores["ffn"][name] = _reduce(per_channel, group_reduction).cpu()
    finally:
        for w in weights:
            w.grad = None
        acc_grad.clear()
        grad.clear()
        for p, flag in requires_grad.items():
            p.requires_grad_(flag)

    first_attn = next(iter(heads.values()))
    scores["meta"] = {
        "method": "llm_pruner",
        "taylor": taylor,
        "group_reduction": group_reduction,
        "num_examples": num_examples,
        "seed": seed,
        "chunk_size": chunk_size,
        "head_dim": first_attn.key_value_proj_dim,
    }
    return scores


def _block(name: str):
    m = _BLOCK_RE.match(name)
    return m.group(1), int(m.group(2))


def _n_pruned(n_channels: int, ratio: float) -> int:
    """MetaPruner.prune_local: current_channels - int(init_channels * (1 - target_sparsity))."""
    return n_channels - int(n_channels * (1 - ratio))


def select_to_prune(
    scores: Dict,
    ratio: float,
    attention_layers: Dict[str, List[int]],
    mlp_layers: Dict[str, List[int]],
    prune_cross_attention: bool = True,
) -> Dict:
    """
    LLM-Pruner block-wise selection: in every attention module / FFN of the chosen layers,
    remove the same fraction `ratio` of channels (local pruning, no global ranking).

    attention_layers / mlp_layers: {"encoder": [start, end], "decoder": [start, end]},
    half-open like range(block_*_layer_start, block_*_layer_end) in hf_prune.py.
    """
    head_dim = scores["meta"]["head_dim"]
    spec = {"heads": {}, "ffn": {}}

    for name, s in scores["heads"].items():
        stack, idx = _block(name)
        start, end = attention_layers[stack]
        if not start <= idx < end or ("EncDecAttention" in name and not prune_cross_attention):
            continue
        n_channels = s.numel() * head_dim
        # n_pruned // consecutive_groups heads; T5 needs at least one head per module
        k = min(_n_pruned(n_channels, ratio) // head_dim, s.numel() - 1)
        if k > 0:
            spec["heads"][name] = sorted(torch.argsort(s)[:k].tolist())

    for name, s in scores["ffn"].items():
        stack, idx = _block(name)
        start, end = mlp_layers[stack]
        if not start <= idx < end:
            continue
        k = min(_n_pruned(s.numel(), ratio), s.numel() - 1)
        if k > 0:
            spec["ffn"][name] = sorted(torch.argsort(s)[:k].tolist())
    return spec
