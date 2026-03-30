"""Perplexity evaluation with TurboQuant-compressed KV cache.

Measures perplexity on WikiText-2 (or any HF dataset) comparing FP16 baseline
against various TurboQuant configurations.

Usage:
    # With a real model (requires HF access + sufficient RAM):
    python -m turbo_quant.benchmarks.eval_perplexity \
        --model meta-llama/Meta-Llama-3-8B-Instruct \
        --max-samples 100

    # With a smaller model for quick testing:
    python -m turbo_quant.benchmarks.eval_perplexity \
        --model gpt2 --max-samples 50

    # Synthetic mode (no model download, tests quantizer distortion on random attention):
    python -m turbo_quant.benchmarks.eval_perplexity --synthetic
"""

from __future__ import annotations

import argparse
import json
import math
import time
import torch
import torch.nn.functional as F

from turbo_quant.quantizer import TurboQuantMSE, TurboQuantProd, OutlierAwareTurboQuant
from turbo_quant.kv_cache import TurboQuantCache


def compute_perplexity_with_model(
    model_name: str,
    dataset_name: str = "wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    split: str = "test",
    max_samples: int = 100,
    max_seq_len: int = 512,
    stride: int = 256,
    quant_configs: list[dict] | None = None,
) -> dict[str, float]:
    """Compute perplexity on a dataset with FP16 baseline and TurboQuant variants.

    Args:
        model_name: HuggingFace model ID.
        dataset_name: HuggingFace dataset name.
        dataset_config: Dataset configuration.
        split: Dataset split.
        max_samples: Maximum number of text samples to evaluate.
        max_seq_len: Maximum sequence length per window.
        stride: Sliding window stride.
        quant_configs: List of quantizer config dicts. Each should have keys
                       like {"name": "...", "variant": "mse", "bits": 3, ...}.

    Returns:
        Dict mapping config name to perplexity.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset

    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float32, device_map="cpu"
    )
    model.eval()

    config = model.config
    num_layers = config.num_hidden_layers
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)

    print(f"Loading dataset: {dataset_name}/{dataset_config} ({split})")
    dataset = load_dataset(dataset_name, dataset_config, split=split)

    # Concatenate all text and tokenize
    text = "\n\n".join(dataset["text"][:max_samples])
    encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_seq_len * max_samples)
    input_ids = encodings.input_ids

    if quant_configs is None:
        quant_configs = [
            {"name": "fp16_baseline", "variant": None},
            {"name": "mse_2bit", "variant": "mse", "bits": 2},
            {"name": "mse_3bit", "variant": "mse", "bits": 3},
            {"name": "mse_4bit", "variant": "mse", "bits": 4},
            {"name": "outlier_2.25bit", "variant": "outlier", "outlier_bits": 3, "normal_bits": 2, "num_outlier_channels": 32},
        ]

    results = {}

    for qcfg in quant_configs:
        name = qcfg["name"]
        variant = qcfg.get("variant")
        print(f"\nEvaluating: {name}")

        nlls = []
        total_tokens = 0

        # Create cache if quantizing
        cache = None
        if variant is not None:
            cache = TurboQuantCache(
                num_layers=num_layers,
                head_dim=head_dim,
                bits=qcfg.get("bits", 3),
                variant=variant,
                device="cpu",
                dtype=torch.float32,
                outlier_bits=qcfg.get("outlier_bits", 3),
                normal_bits=qcfg.get("normal_bits", 2),
                num_outlier_channels=qcfg.get("num_outlier_channels", 32),
            )

        # Sliding window perplexity
        seq_len = input_ids.size(1)
        prev_end = 0

        for begin in range(0, seq_len - 1, stride):
            end = min(begin + max_seq_len, seq_len)
            target_len = end - prev_end if begin > 0 else end - begin

            input_chunk = input_ids[:, begin:end]

            with torch.no_grad():
                outputs = model(
                    input_chunk,
                    past_key_values=cache if variant else None,
                    use_cache=variant is not None,
                )
                logits = outputs.logits

            # Only compute loss on the new (non-overlapping) tokens
            shift_logits = logits[:, -target_len:-1, :].contiguous()
            shift_labels = input_ids[:, begin + (end - begin - target_len) + 1:end].contiguous()

            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="sum",
            )
            nlls.append(loss.item())
            total_tokens += shift_labels.numel()
            prev_end = end

            if end >= seq_len:
                break

            # Reset cache for each window (non-contiguous evaluation)
            if variant is not None:
                cache = TurboQuantCache(
                    num_layers=num_layers,
                    head_dim=head_dim,
                    bits=qcfg.get("bits", 3),
                    variant=variant,
                    device="cpu",
                    dtype=torch.float32,
                    outlier_bits=qcfg.get("outlier_bits", 3),
                    normal_bits=qcfg.get("normal_bits", 2),
                    num_outlier_channels=qcfg.get("num_outlier_channels", 32),
                )

        ppl = math.exp(sum(nlls) / total_tokens) if total_tokens > 0 else float("inf")
        results[name] = ppl
        print(f"  {name}: perplexity = {ppl:.2f} ({total_tokens} tokens)")

    return results


def synthetic_perplexity_simulation(
    num_layers: int = 32,
    num_heads: int = 8,
    head_dim: int = 128,
    seq_lens: list[int] | None = None,
    quant_configs: list[dict] | None = None,
) -> dict:
    """Simulate the effect of KV cache quantization on attention output quality.

    Instead of running a full model, this:
    1. Generates random Q, K, V tensors
    2. Computes ground-truth attention output
    3. Quantizes K, V via TurboQuant, recomputes attention
    4. Measures output MSE and attention score correlation

    This isolates the quantizer's impact on attention computation.
    """
    if seq_lens is None:
        seq_lens = [64, 256, 1024]

    if quant_configs is None:
        quant_configs = [
            {"name": "mse_2bit", "variant": "mse", "bits": 2},
            {"name": "mse_3bit", "variant": "mse", "bits": 3},
            {"name": "mse_4bit", "variant": "mse", "bits": 4},
            {"name": "prod_3bit", "variant": "prod", "bits": 3},
            {"name": "outlier_2.25bit", "variant": "outlier", "outlier_bits": 3, "normal_bits": 2, "num_outlier_channels": 32},
            {"name": "outlier_3.5bit", "variant": "outlier", "outlier_bits": 4, "normal_bits": 3, "num_outlier_channels": 64},
        ]

    results = {}
    torch.manual_seed(42)

    for seq_len in seq_lens:
        print(f"\n--- seq_len = {seq_len} ---")
        results[seq_len] = {}

        # Generate random Q, K, V for one layer, one head
        Q = torch.randn(1, num_heads, 1, head_dim)       # single query token
        K = torch.randn(1, num_heads, seq_len, head_dim)  # cached keys
        V = torch.randn(1, num_heads, seq_len, head_dim)  # cached values

        # Ground truth attention
        scale = head_dim ** -0.5
        scores_true = (Q @ K.transpose(-2, -1)) * scale  # [1, heads, 1, seq]
        attn_true = F.softmax(scores_true, dim=-1)
        out_true = attn_true @ V  # [1, heads, 1, head_dim]

        for qcfg in quant_configs:
            name = qcfg["name"]
            variant = qcfg["variant"]

            # Create quantizer
            if variant == "outlier":
                quantizer = OutlierAwareTurboQuant(
                    head_dim=head_dim,
                    outlier_bits=qcfg.get("outlier_bits", 3),
                    normal_bits=qcfg.get("normal_bits", 2),
                    num_outlier_channels=qcfg.get("num_outlier_channels", 32),
                    device="cpu", dtype=torch.float32,
                )
                k_idx, k_norms = quantizer.quantize(K)
                K_q = quantizer.dequantize(k_idx, k_norms)
                v_idx, v_norms = quantizer.quantize(V)
                V_q = quantizer.dequantize(v_idx, v_norms)
            elif variant == "prod":
                quantizer = TurboQuantProd(
                    head_dim=head_dim, bits=qcfg.get("bits", 3),
                    device="cpu", dtype=torch.float32,
                )
                ki, kn, ks, kr = quantizer.quantize(K)
                K_q = quantizer.dequantize(ki, kn, ks, kr)
                vi, vn, vs, vr = quantizer.quantize(V)
                V_q = quantizer.dequantize(vi, vn, vs, vr)
            else:
                quantizer = TurboQuantMSE(
                    head_dim=head_dim, bits=qcfg.get("bits", 3),
                    device="cpu", dtype=torch.float32,
                )
                k_idx, k_norms = quantizer.quantize(K)
                K_q = quantizer.dequantize(k_idx, k_norms)
                v_idx, v_norms = quantizer.quantize(V)
                V_q = quantizer.dequantize(v_idx, v_norms)

            # Quantized attention
            scores_q = (Q @ K_q.transpose(-2, -1)) * scale
            attn_q = F.softmax(scores_q, dim=-1)
            out_q = attn_q @ V_q

            # Metrics
            output_mse = ((out_true - out_q) ** 2).mean().item()
            score_cosine = F.cosine_similarity(
                scores_true.flatten().unsqueeze(0),
                scores_q.flatten().unsqueeze(0),
            ).item()
            attn_kl = F.kl_div(
                attn_q.log().clamp(min=-100),
                attn_true,
                reduction="batchmean",
                log_target=False,
            ).item()

            results[seq_len][name] = {
                "output_mse": output_mse,
                "score_cosine_sim": score_cosine,
                "attention_kl_div": attn_kl,
            }
            print(f"  {name:25s}  output_MSE={output_mse:.6f}  score_cos={score_cosine:.6f}  attn_KL={attn_kl:.6f}")

    return results


def main():
    parser = argparse.ArgumentParser(description="TurboQuant perplexity evaluation")
    parser.add_argument("--model", type=str, default="gpt2", help="HuggingFace model ID")
    parser.add_argument("--dataset", type=str, default="wikitext")
    parser.add_argument("--dataset-config", type=str, default="wikitext-2-raw-v1")
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic simulation instead of real model")
    parser.add_argument("--output", type=str, default=None, help="Save results to JSON file")

    args = parser.parse_args()

    if args.synthetic:
        results = synthetic_perplexity_simulation()
    else:
        results = compute_perplexity_with_model(
            model_name=args.model,
            dataset_name=args.dataset,
            dataset_config=args.dataset_config,
            max_samples=args.max_samples,
            max_seq_len=args.max_seq_len,
            stride=args.stride,
        )

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
