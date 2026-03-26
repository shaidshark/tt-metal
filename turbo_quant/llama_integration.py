"""Integration hooks for applying TurboQuant KV cache to HuggingFace Llama models."""

from __future__ import annotations

import torch
from typing import Optional

from turbo_quant.kv_cache import TurboQuantCache


def apply_turbo_quant_to_llama(
    model,
    bits: int = 3,
    variant: str = "mse",
    seed: int = 42,
) -> None:
    """Monkey-patch a HuggingFace LlamaForCausalLM to use TurboQuant KV cache.

    After calling this, model.generate() and manual forward passes will
    automatically compress the KV cache using TurboQuant.

    Args:
        model: A LlamaForCausalLM (or similar) model instance.
        bits: Quantization bit-width.
        variant: "mse" or "prod".
        seed: Random seed for quantizer initialization.
    """
    config = model.config
    num_layers = config.num_hidden_layers
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    # Store quantizer config on the model for cache creation
    model._turbo_quant_config = {
        "num_layers": num_layers,
        "head_dim": head_dim,
        "bits": bits,
        "variant": variant,
        "seed": seed,
        "device": device,
        "dtype": dtype,
    }

    # Patch the model's _get_cache or prepare_inputs_for_generation
    _patch_prepare_inputs(model)


def create_turbo_quant_cache(model) -> TurboQuantCache:
    """Create a TurboQuantCache from a patched model's config.

    Args:
        model: A model previously patched with apply_turbo_quant_to_llama().

    Returns:
        A new TurboQuantCache instance.
    """
    cfg = model._turbo_quant_config
    return TurboQuantCache(
        num_layers=cfg["num_layers"],
        head_dim=cfg["head_dim"],
        bits=cfg["bits"],
        variant=cfg["variant"],
        seed=cfg["seed"],
        device=cfg["device"],
        dtype=cfg["dtype"],
    )


def _patch_prepare_inputs(model) -> None:
    """Patch prepare_inputs_for_generation to inject TurboQuantCache."""
    original_prepare = model.prepare_inputs_for_generation

    def patched_prepare(input_ids, past_key_values=None, **kwargs):
        # On first call (no cache yet), create our TurboQuantCache
        if past_key_values is None:
            past_key_values = create_turbo_quant_cache(model)

        return original_prepare(
            input_ids,
            past_key_values=past_key_values,
            **kwargs,
        )

    model.prepare_inputs_for_generation = patched_prepare


def generate_with_turbo_quant(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    bits: int = 3,
    variant: str = "mse",
    seed: int = 42,
    **generate_kwargs,
) -> str:
    """Convenience function: generate text with TurboQuant-compressed KV cache.

    Args:
        model: HuggingFace LlamaForCausalLM.
        tokenizer: Corresponding tokenizer.
        prompt: Input text.
        max_new_tokens: Maximum tokens to generate.
        bits: Quantization bit-width.
        variant: "mse" or "prod".
        seed: Random seed.
        **generate_kwargs: Additional kwargs passed to model.generate().

    Returns:
        Generated text string.
    """
    apply_turbo_quant_to_llama(model, bits=bits, variant=variant, seed=seed)

    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    cache = create_turbo_quant_cache(model)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            past_key_values=cache,
            **generate_kwargs,
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)
