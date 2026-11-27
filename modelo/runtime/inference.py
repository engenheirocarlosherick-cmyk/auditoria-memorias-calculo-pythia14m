"""Batched greedy inference for the fixed standalone Pythia-14M implementation.

The public API defaults to the historical uncached computation. Optional cache
use is an explicit development-only numerical optimization for this campaign:
it matched greedy IDs on 32 historical sequences, but its maximum FP32 logit
differences of approximately 1.55e-3 exceeded both proposed parity tolerances.
Final development confirmation and final-test inference use the default path.
No retrieval, reference answers, data files, or holdout access occurs here.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


def _rotary(model, positions):
    """Match neox_torch.hidden's float32 rotary computation exactly."""
    inv = 1.0 / (model.theta ** (
        torch.arange(0, model.rot, 2, dtype=torch.float32,
                     device=positions.device) / model.rot))
    frequencies = positions.to(torch.float32)[..., None] * inv
    angles = torch.cat((frequencies, frequencies), dim=-1)
    # positions is [batch, sequence]; broadcast over attention heads.
    return angles.cos()[:, None], angles.sin()[:, None]


def _qkv(block, x, cos, sin):
    batch, width, _ = x.shape
    qkv = block.attention.query_key_value(block.input_layernorm(x))
    qkv = qkv.view(batch, width, block.n, 3 * block.d)
    q, k, v = torch.split(qkv, block.d, dim=-1)
    q, k, v = (value.permute(0, 2, 1, 3) for value in (q, k, v))

    def apply_rotation(value):
        rotating, remainder = value[..., :block.rot], value[..., block.rot:]
        first, second = rotating.chunk(2, dim=-1)
        rotated_half = torch.cat((-second, first), dim=-1)
        return torch.cat((rotating * cos + rotated_half * sin, remainder), dim=-1)

    return apply_rotation(q), apply_rotation(k), v


def _residual(block, x, attention):
    batch, width, hidden = x.shape
    attention = attention.transpose(1, 2).contiguous().view(batch, width, hidden)
    attention = block.attention.dense(attention)
    mlp = block.mlp.dense_4h_to_h(
        F.gelu(block.mlp.dense_h_to_4h(block.post_attention_layernorm(x))))
    return x + attention + mlp


def _prefill(model, input_ids, lengths, capacity):
    """Return last-real-token logits and fixed-capacity layer KV tensors."""
    batch, width = input_ids.shape
    if capacity < width or capacity > model.max_ctx:
        raise ValueError("Invalid KV capacity for the model context")
    positions = torch.arange(width, device=input_ids.device)[None, :]
    cos, sin = _rotary(model, positions)
    x = model.gpt_neox.embed_in(input_ids)
    caches = []
    for block in model.gpt_neox.layers:
        q, k, v = _qkv(block, x, cos, sin)
        # Masked cache slots stay finite; uninitialized NaNs could otherwise
        # propagate through some attention backends despite a zero weight.
        keys = torch.zeros((batch, block.n, capacity, block.d),
                           dtype=k.dtype, device=k.device)
        values = torch.zeros((batch, block.n, capacity, block.d),
                             dtype=v.dtype, device=v.device)
        keys[:, :, :width] = k
        values[:, :, :width] = v
        caches.append((keys, values))
        attention = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=0.0)
        x = _residual(block, x, attention)
    x = model.gpt_neox.final_layer_norm(x)
    batch_indices = torch.arange(batch, device=input_ids.device)
    logits = model.embed_out(x[batch_indices, lengths - 1])
    return logits, caches


def _decode_one(model, token_ids, positions, caches):
    """Insert one token at each sequence's own position, then predict its next."""
    batch = token_ids.shape[0]
    batch_indices = torch.arange(batch, device=token_ids.device)
    width = int(positions.max().item()) + 1
    if int(positions.min().item()) < 0 or width > caches[0][0].shape[2]:
        raise ValueError("Decode position exceeds cache capacity")
    cos, sin = _rotary(model, positions[:, None])
    # True means this key is visible. Padding after each real prefix is hidden.
    visible = (torch.arange(width, device=token_ids.device)[None, :]
               <= positions[:, None])[:, None, None, :]
    x = model.gpt_neox.embed_in(token_ids[:, None])
    for block, (keys, values) in zip(model.gpt_neox.layers, caches):
        q, k, v = _qkv(block, x, cos, sin)
        keys[batch_indices, :, positions, :] = k[:, :, 0, :]
        values[batch_indices, :, positions, :] = v[:, :, 0, :]
        attention = F.scaled_dot_product_attention(
            q, keys[:, :, :width], values[:, :, :width],
            attn_mask=visible, is_causal=False, dropout_p=0.0)
        x = _residual(block, x, attention)
    return model.embed_out(model.gpt_neox.final_layer_norm(x[:, 0]))


def _generate_chunk_cached(model, tokenizer, prompts, max_new_tokens):
    encoded = [tokenizer.encode(prompt).ids for prompt in prompts]
    if not all(encoded):
        raise ValueError("Empty tokenized prompt")
    max_prefix = max(map(len, encoded))
    capacity = max_prefix + max_new_tokens
    if capacity > model.max_ctx:
        raise ValueError("Generation would exceed context; no truncation is allowed")
    device = model.gpt_neox.embed_in.weight.device
    pad = tokenizer.token_to_id("<|padding|>")
    pad = 1 if pad is None else pad
    eos = int(model.config.get("eos_token_id", 0))
    input_ids = torch.full((len(prompts), max_prefix), pad,
                           dtype=torch.long, device=device)
    lengths = torch.tensor([len(ids) for ids in encoded],
                           dtype=torch.long, device=device)
    for index, ids in enumerate(encoded):
        input_ids[index, :len(ids)] = torch.tensor(ids, dtype=torch.long,
                                                  device=device)
    logits, caches = _prefill(model, input_ids, lengths, capacity)
    done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    output_ids = [[] for _ in prompts]
    for step in range(max_new_tokens):
        next_ids = logits.argmax(dim=-1)
        # Finished rows retain their EOS and length while active rows advance.
        next_ids = torch.where(done, torch.full_like(next_ids, eos), next_ids)
        active = ~done
        for index, token in enumerate(next_ids.tolist()):
            if bool(active[index]) and token != eos:
                output_ids[index].append(token)
        lengths = lengths + active.to(torch.long)
        done = done | (next_ids == eos)
        if bool(done.all()) or step + 1 == max_new_tokens:
            break
        logits = _decode_one(model, next_ids, lengths - 1, caches)
    return [dict(text=tokenizer.decode(ids, skip_special_tokens=False),
                 generated_token_ids=ids, stopped_on_eos=bool(finished),
                 hit_token_limit=not bool(finished))
            for ids, finished in zip(output_ids, done.tolist())]


def _generate_chunk_uncached(model, tokenizer, prompts, max_new_tokens):
    """Original right-padded algorithm, with the canonical tokenizer backend."""
    prefixes = [tokenizer.encode(prompt).ids for prompt in prompts]
    if not all(prefixes):
        raise ValueError("Empty tokenized prompt")
    width = max(map(len, prefixes)) + max_new_tokens
    if width > model.max_ctx:
        raise ValueError("Generation would exceed context; no truncation is allowed")
    device = model.gpt_neox.embed_in.weight.device
    pad = tokenizer.token_to_id("<|padding|>")
    pad = 1 if pad is None else pad
    eos = int(model.config.get("eos_token_id", 0))
    tokens = torch.full((len(prompts), width), pad, dtype=torch.long, device=device)
    lengths = torch.tensor(list(map(len, prefixes)), dtype=torch.long, device=device)
    for index, prefix in enumerate(prefixes):
        tokens[index, :len(prefix)] = torch.tensor(prefix, dtype=torch.long, device=device)
    done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    output_ids = [[] for _ in prompts]
    indices = torch.arange(len(prompts), device=device)
    for _ in range(max_new_tokens):
        hidden = model.hidden(tokens[:, :int(lengths.max().item())])
        logits = model.embed_out(hidden[indices, lengths - 1])
        next_ids = logits.argmax(dim=-1)
        for index, token in enumerate(next_ids.tolist()):
            if bool(done[index]):
                continue
            tokens[index, lengths[index]] = token
            lengths[index] += 1
            if token == eos:
                done[index] = True
            else:
                output_ids[index].append(token)
        if bool(done.all()):
            break
    return [dict(text=tokenizer.decode(ids, skip_special_tokens=False),
                 generated_token_ids=ids, stopped_on_eos=bool(finished),
                 hit_token_limit=not bool(finished))
            for ids, finished in zip(output_ids, done.tolist())]


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts, max_new_tokens=64, batch_size=16,
                   *, use_cache=False):
    """Generate greedy answers; input/output order is preserved.

    tokenizer must be the official tokenizers.Tokenizer loaded from the frozen
    JSON. EOS is excluded from generated_token_ids, matching the historical API.
    The model's original train/eval state is restored after inference.
    use_cache=True explicitly opts into the numerically different KV path;
    campaign use is limited to intermediate development evaluations, followed
    by full development confirmation without cache before final selection.
    """
    if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(use_cache, bool):
        raise TypeError("use_cache must be a boolean")
    prompts = list(prompts)
    if not all(isinstance(prompt, str) for prompt in prompts):
        raise TypeError("All prompts must be strings")
    was_training = model.training
    model.eval()
    try:
        results = []
        generate_chunk = _generate_chunk_cached if use_cache else _generate_chunk_uncached
        for start in range(0, len(prompts), batch_size):
            results.extend(generate_chunk(
                model, tokenizer, prompts[start:start + batch_size], max_new_tokens))
        return results
    finally:
        model.train(was_training)
