"""HuggingFace-compatible KV cache with TurboQuant compression."""

from __future__ import annotations

import torch
from typing import Optional

from turbo_quant.quantizer import TurboQuantMSE, TurboQuantProd, OutlierAwareTurboQuant
from turbo_quant.bitpack import pack, unpack


class TurboQuantCache:
    """Drop-in replacement for HuggingFace's DynamicCache that stores
    key/value tensors in TurboQuant-compressed form.

    Compatible with transformers' Cache protocol: provides update() and
    property accessors for key_cache / value_cache that dequantize on read.
    """

    def __init__(
        self,
        num_layers: int = 32,
        head_dim: int = 128,
        bits: int = 3,
        variant: str = "mse",
        seed: int = 42,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float16,
        outlier_bits: int = 3,
        normal_bits: int = 2,
        num_outlier_channels: int = 32,
        outlier_mode: str = "static",
        use_bitpack: bool = True,
    ):
        """
        Args:
            num_layers: Number of transformer layers.
            head_dim: Dimension of each attention head.
            bits: Quantization bit-width (2, 3, or 4). Used for "mse" and "prod" variants.
            variant: "mse" for TurboQuantMSE, "prod" for TurboQuantProd,
                     "outlier" for OutlierAwareTurboQuant.
            seed: Random seed for rotation/projection matrices.
            device: Target device.
            dtype: Computation dtype.
            outlier_bits: Bit-width for outlier channels (only used when variant="outlier").
            normal_bits: Bit-width for normal channels (only used when variant="outlier").
            num_outlier_channels: Number of outlier channels (only used when variant="outlier").
            outlier_mode: "static" or "calibration" (only used when variant="outlier").
            use_bitpack: If True, pack indices into fewer bytes for real memory savings.
                         Disabled for "outlier" variant (mixed bit-widths) and "prod" variant
                         (QJL signs are already int8).
        """
        self.num_layers = num_layers
        self.head_dim = head_dim
        self.bits = bits
        self.variant = variant
        self.device = device
        self.dtype = dtype
        # Bit-packing is supported for mse variant (uniform bit-width indices).
        # Outlier variant has mixed bit-widths per channel, prod has extra QJL signs.
        self.use_bitpack = use_bitpack and variant == "mse"

        # Create quantizer
        if variant == "outlier":
            self.quantizer = OutlierAwareTurboQuant(
                head_dim=head_dim,
                outlier_bits=outlier_bits,
                normal_bits=normal_bits,
                num_outlier_channels=num_outlier_channels,
                outlier_mode=outlier_mode,
                seed=seed,
                device=device,
                dtype=dtype,
            )
        elif variant == "prod":
            self.quantizer = TurboQuantProd(
                head_dim=head_dim,
                bits=bits,
                seed=seed,
                device=device,
                dtype=dtype,
            )
        else:
            self.quantizer = TurboQuantMSE(
                head_dim=head_dim,
                bits=bits,
                seed=seed,
                device=device,
                dtype=dtype,
            )

        # Storage for compressed KV per layer
        # Each entry is a dict with quantized components
        self._key_cache: list[dict | None] = [None] * num_layers
        self._value_cache: list[dict | None] = [None] * num_layers
        self._seen_tokens = 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize and store new key/value states, return full dequantized cache.

        Args:
            key_states: New keys [batch, num_kv_heads, seq_len, head_dim].
            value_states: New values [batch, num_kv_heads, seq_len, head_dim].
            layer_idx: Which transformer layer this belongs to.
            cache_kwargs: Unused, kept for API compatibility.

        Returns:
            (keys, values) — full dequantized cache for this layer including new tokens.
        """
        if layer_idx == 0:
            self._seen_tokens += key_states.shape[2]

        # Quantize the new tokens
        new_key_q = self._quantize_tensor(key_states)
        new_val_q = self._quantize_tensor(value_states)

        # Append to existing cache
        self._key_cache[layer_idx] = self._append_quantized(self._key_cache[layer_idx], new_key_q)
        self._value_cache[layer_idx] = self._append_quantized(self._value_cache[layer_idx], new_val_q)

        # Return full dequantized cache
        full_keys = self._dequantize_cache(self._key_cache[layer_idx])
        full_values = self._dequantize_cache(self._value_cache[layer_idx])

        return full_keys, full_values

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self._key_cache[layer_idx] is None:
            return 0
        return self._key_cache[layer_idx]["indices"].shape[2]

    def get_max_cache_length(self) -> Optional[int]:
        return None

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        """Reorder cache for beam search."""
        for layer_idx in range(self.num_layers):
            if self._key_cache[layer_idx] is not None:
                self._key_cache[layer_idx] = self._reorder_quantized(
                    self._key_cache[layer_idx], beam_idx
                )
                self._value_cache[layer_idx] = self._reorder_quantized(
                    self._value_cache[layer_idx], beam_idx
                )

    @property
    def seen_tokens(self) -> int:
        return self._seen_tokens

    def __len__(self) -> int:
        return sum(1 for c in self._key_cache if c is not None)

    def __getitem__(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return dequantized (keys, values) for a layer."""
        if self._key_cache[layer_idx] is None:
            raise IndexError(f"Layer {layer_idx} has no cached data")
        keys = self._dequantize_cache(self._key_cache[layer_idx])
        values = self._dequantize_cache(self._value_cache[layer_idx])
        return keys, values

    def __iter__(self):
        for layer_idx in range(self.num_layers):
            if self._key_cache[layer_idx] is not None:
                yield self[layer_idx]

    # --- Internal helpers ---

    def _quantize_tensor(self, x: torch.Tensor) -> dict:
        """Quantize a tensor and return a dict of compressed components."""
        if self.variant == "prod":
            mse_idx, mse_norms, qjl_signs, res_norms = self.quantizer.quantize(x)
            return {
                "indices": mse_idx,
                "norms": mse_norms,
                "qjl_signs": qjl_signs,
                "residual_norms": res_norms,
            }
        else:
            # Works for both "mse" and "outlier" — both return (indices, norms)
            indices, norms = self.quantizer.quantize(x)
            if self.use_bitpack:
                indices = pack(indices, self.bits)
            return {"indices": indices, "norms": norms}

    def _dequantize_cache(self, cache_dict: dict) -> torch.Tensor:
        """Dequantize a compressed cache dict back to a full tensor."""
        if self.variant == "prod":
            return self.quantizer.dequantize(
                cache_dict["indices"],
                cache_dict["norms"],
                cache_dict["qjl_signs"],
                cache_dict["residual_norms"],
            )
        else:
            indices = cache_dict["indices"]
            if self.use_bitpack:
                indices = unpack(indices, self.bits, self.head_dim)
            return self.quantizer.dequantize(indices, cache_dict["norms"])

    def _append_quantized(self, existing: dict | None, new: dict) -> dict:
        """Concatenate quantized representations along the sequence dimension (dim=2)."""
        if existing is None:
            return new
        result = {}
        for key in new:
            result[key] = torch.cat([existing[key], new[key]], dim=2)
        return result

    def _reorder_quantized(self, cache_dict: dict, beam_idx: torch.Tensor) -> dict:
        """Reorder batch dimension for beam search."""
        return {key: val.index_select(0, beam_idx) for key, val in cache_dict.items()}

    def memory_usage_bytes(self, layer_idx: int = 0) -> int:
        """Estimate memory usage of the compressed cache for one layer."""
        if self._key_cache[layer_idx] is None:
            return 0
        total = 0
        for cache in [self._key_cache[layer_idx], self._value_cache[layer_idx]]:
            for val in cache.values():
                total += val.nelement() * val.element_size()
        return total
