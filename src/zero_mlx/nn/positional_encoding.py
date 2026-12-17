"""Positional encoding layers (`ALiBi`, `RoPE`, `SinusoidalPositionalEncoding`) for `mlx.nn`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ml_switcheroo_compiler.core.config import ConfigContext

from zero_mlx._narrow import SymbolicDim
from zero_mlx._types import ArrayInput
from zero_mlx.array import array
from zero_mlx.dtypes import float32
from zero_mlx.nn.base import Module
import zero_mlx.ops as mx


class ALiBi(Module):
    """Attention with Linear Biases (`ALiBi`) positional encoding."""

    @staticmethod
    def create_alibi_slopes(num_heads: int) -> array:
        """Compute the head-specific geometric slope array for `num_heads`.

        Args:
            num_heads: Number of attention heads.

        Returns:
            Slope `array` of shape `(num_heads, 1, 1)`.

        """
        closest_power = 2 ** math.floor(math.log2(max(1, num_heads)))
        base = 2.0 ** (-(2.0 ** -(math.log2(closest_power) - 3.0)))
        slopes: list[float] = [base ** (i + 1) for i in range(closest_power)]
        extra_base = 2.0 ** (-(2.0 ** -(math.log2(2 * closest_power) - 3.0)))
        num_rem = min(closest_power, num_heads - closest_power)
        for i in range(num_rem):
            slopes.append(extra_base ** (2 * i + 1))
        return array(slopes, dtype=float32).reshape((num_heads, 1, 1))

    create_alibi_slope = create_alibi_slopes

    @staticmethod
    def create_alibi_matrix(
        q_sequence_length: int,
        k_sequence_length: int,
        num_heads: int,
        offset: int = 0,
    ) -> array:
        """Create the `(num_heads, q_sequence_length, k_sequence_length)` ALiBi bias matrix.

        Args:
            q_sequence_length: Query sequence length.
            k_sequence_length: Key sequence length.
            num_heads: Number of attention heads.
            offset: Query position offset.

        Returns:
            ALiBi bias `array` of shape `(num_heads, q_sequence_length, k_sequence_length)`.

        """
        q_idx = mx.expand_dims(mx.arange(offset, offset + q_sequence_length, dtype=float32), axis=1)
        k_idx = mx.expand_dims(mx.arange(0, k_sequence_length, dtype=float32), axis=0)
        rel_dist = -mx.abs(q_idx - k_idx)
        slopes = ALiBi.create_alibi_slopes(num_heads)
        return mx.expand_dims(rel_dist, axis=0) * slopes

    def __call__(
        self,
        attention_scores: array,
        offset: int = 0,
        mask: array | None = None,
    ) -> array:
        """Add ALiBi positional bias (and optional `mask`) to `attention_scores`.

        Args:
            attention_scores: Attention logits of shape `(..., H, L_q, L_k)` or `(L_q, L_k)`.
            offset: Query position offset.
            mask: Optional additive attention mask.

        Returns:
            Biased attention score `array`.

        """
        if attention_scores.ndim < 3:
            return attention_scores + mask if mask is not None else attention_scores
        num_heads = attention_scores.shape[-3]
        q_len = attention_scores.shape[-2]
        k_len = attention_scores.shape[-1]
        alibi_bias = self.create_alibi_matrix(q_len, k_len, num_heads, offset=offset)
        out = attention_scores + alibi_bias
        return (out + mask) if mask is not None else out


class RoPE(Module):
    """Rotary Positional Encoding (`RoPE`) layer."""

    if TYPE_CHECKING:
        _cos_cache: array | None
        _sin_cache: array | None

    def __init__(
        self,
        dims: int,
        traditional: bool = False,
        base: float = 10000.0,
        scale: float = 1.0,
        freqs: array | None = None,
        partial_rotary_factor: float | None = None,
        max_seq_len: int = 2048,
    ) -> None:
        """Initialize `RoPE`.

        Args:
            dims: Number of feature dimensions to rotate.
            traditional: Whether to rotate consecutive pairs rather than first/second halves.
            base: Exponential frequency base.
            scale: Position scaling factor.
            freqs: Optional explicit wavelength array of shape `(rot_dims // 2,)` overriding `base`.
            partial_rotary_factor: Optional fraction in `(0, 1]` of `dims` to rotate.
            max_seq_len: Precomputed cosine/sine buffer length along sequence axis.

        Raises:
            ValueError: If `partial_rotary_factor` is not in `(0, 1]`.

        """
        super().__init__()
        if partial_rotary_factor is not None and (
            partial_rotary_factor <= 0.0 or partial_rotary_factor > 1.0
        ):
            raise ValueError("partial_rotary_factor must be in (0, 1]")
        self.dims: int = dims
        self.traditional: bool = traditional
        self.base: float = base
        self.scale: float = scale
        self._freqs: array | None = freqs
        self.partial_rotary_factor: float | None = partial_rotary_factor
        self.max_seq_len: int = max_seq_len

        raw_rot_dims: int = (
            int(dims * partial_rotary_factor) if partial_rotary_factor is not None else dims
        )
        half: int = raw_rot_dims // 2
        rot_dims: int = half * 2
        if rot_dims == 0 or max_seq_len <= 0:
            self._register_buffer("_cos_cache", None)
            self._register_buffer("_sin_cache", None)
        else:
            with ConfigContext(eager_mode=True):
                if freqs is not None:
                    raw_f = freqs.astype(float32).reshape(-1).tolist()
                    f_items = raw_f if isinstance(raw_f, list) else [raw_f]
                    inv_freqs: list[float] = [
                        1.0 / float(v.real)
                        for v in f_items[:half]
                        if isinstance(v, (int, float, complex, bool))
                    ]
                else:
                    inv_freqs = [
                        math.exp(float(2 * idx) * (-math.log(base) / float(rot_dims)))
                        for idx in range(half)
                    ]
                cos_rows: list[list[float]] = []
                sin_rows: list[list[float]] = []
                for pos in range(max_seq_len):
                    scaled_pos = float(pos) * scale
                    cos_rows.append([math.cos(scaled_pos * w) for w in inv_freqs])
                    sin_rows.append([math.sin(scaled_pos * w) for w in inv_freqs])
                self._register_buffer("_cos_cache", array(cos_rows, dtype=float32))
                self._register_buffer("_sin_cache", array(sin_rows, dtype=float32))

    def __call__(self, x: array, offset: int | ArrayInput = 0) -> array:
        """Apply Rotary Positional Encoding to `x`.

        Args:
            x: Input `array` of shape `(..., T, D)`.
            offset: Starting sequence position offset (`int` or scalar/1D `array`).

        Returns:
            Rotated `array` of shape `x.shape`.

        """
        raw_rot_dims: int = (
            int(self.dims * self.partial_rotary_factor)
            if self.partial_rotary_factor is not None
            else self.dims
        )
        half: int = raw_rot_dims // 2
        rot_dims: int = half * 2
        if rot_dims == 0:
            return x
        seq_len = x.shape[-2]
        cos_buf = self._cos_cache
        sin_buf = self._sin_cache
        if (
            isinstance(offset, int)
            and not isinstance(offset, bool)
            and not isinstance(seq_len, SymbolicDim)
            and offset >= 0
            and offset + int(seq_len) <= self.max_seq_len
            and isinstance(cos_buf, array)
            and isinstance(sin_buf, array)
        ):
            cos_pe = cos_buf[offset : offset + int(seq_len)]
            sin_pe = sin_buf[offset : offset + int(seq_len)]
        else:
            base_pos = mx.arange(0, seq_len, dtype=float32)
            if isinstance(offset, int) and not isinstance(offset, bool):
                position = (base_pos + float(offset)) * self.scale
            else:
                off_arr = (offset if isinstance(offset, array) else array(offset)).astype(float32)
                if off_arr.ndim > 0:
                    extra_axes = x.ndim - 1 - off_arr.ndim
                    if extra_axes > 0:
                        off_arr = off_arr.reshape((*off_arr.shape, *(1 for _ in range(extra_axes))))
                position = (base_pos + off_arr) * self.scale
            if self._freqs is not None:
                div_term = (1.0 / self._freqs.astype(float32).reshape(-1))[:half]
            else:
                div_term = mx.exp(
                    mx.arange(0, rot_dims, 2, dtype=float32)
                    * (-math.log(self.base) / float(rot_dims))
                )
            pe = mx.expand_dims(position, axis=-1) * div_term
            sin_pe = mx.sin(pe)
            cos_pe = mx.cos(pe)

        x_rot = x[..., :rot_dims] if rot_dims < x.shape[-1] else x
        x_pass = x[..., rot_dims:] if rot_dims < x.shape[-1] else None
        target_half_rank = x_rot.ndim
        if target_half_rank > cos_pe.ndim:
            lead_ones = tuple(1 for _ in range(target_half_rank - cos_pe.ndim))
            cos_pe = mx.reshape(cos_pe, (*lead_ones, *cos_pe.shape))
            sin_pe = mx.reshape(sin_pe, (*lead_ones, *sin_pe.shape))

        if self.traditional:
            pair_view_shape = (*x_rot.shape[:-1], half, 2)
            x_pairs = mx.reshape(x_rot, pair_view_shape)
            x_r = x_pairs[..., 0:1]
            x_i = x_pairs[..., 1:2]
            cos_p = mx.reshape(cos_pe, (*cos_pe.shape, 1))
            sin_p = mx.reshape(sin_pe, (*sin_pe.shape, 1))
            out_r = mx.subtract(mx.multiply(x_r, cos_p), mx.multiply(x_i, sin_p))
            out_i = mx.add(mx.multiply(x_r, sin_p), mx.multiply(x_i, cos_p))
            out = mx.reshape(mx.concatenate([out_r, out_i], axis=-1), x_rot.shape)
        else:
            x1 = x_rot[..., :half]
            x2 = x_rot[..., half:]
            out_1 = mx.subtract(mx.multiply(x1, cos_pe), mx.multiply(x2, sin_pe))
            out_2 = mx.add(mx.multiply(x1, sin_pe), mx.multiply(x2, cos_pe))
            out = mx.concatenate([out_1, out_2], axis=-1)

        out_typed = out if out.dtype == x.dtype else out.astype(x.dtype)
        if x_pass is not None:
            return mx.concatenate([out_typed, x_pass], axis=-1)
        return out_typed


class SinusoidalPositionalEncoding(Module):
    """Fixed Sinusoidal Positional Encoding layer."""

    def __init__(
        self,
        dims: int,
        min_freq: float = 0.0001,
        max_freq: float = 1.0,
        scale: float | None = None,
        cos_first: bool = False,
        full_turns: bool = False,
    ) -> None:
        """Initialize `SinusoidalPositionalEncoding`.

        Args:
            dims: Embedding dimensionality (must be even).
            min_freq: Minimum frequency.
            max_freq: Maximum frequency.
            scale: Optional multiplicative scale (defaults to `sqrt(2 / dims)` or `1.0`).
            cos_first: If True, place `cos` channels before `sin` channels.
            full_turns: If True, multiply frequencies by `2 * pi`.

        """
        super().__init__()
        self.dims: int = dims
        self.min_freq: float = min_freq
        self.max_freq: float = max_freq
        self.scale: float = scale if scale is not None else 1.0
        self.cos_first: bool = cos_first
        self.full_turns: bool = full_turns

    def __call__(self, x: array) -> array:
        """Compute sinusoidal positional encoding for positions or add to sequence `x`.

        Args:
            x: Input sequence `array` of shape `(..., L, dims)` or 1D position indices.

        Returns:
            Positionally encoded `array`.

        """
        seq_len = x.shape[1] if x.ndim > 1 else x.shape[0]
        position = mx.arange(0, seq_len, dtype=float32)
        if self.full_turns:
            position = position * (2.0 * math.pi)
        div_term = (
            mx.exp(
                mx.arange(0, self.dims, 2, dtype=float32)
                * (-math.log(self.max_freq / self.min_freq) / float(self.dims))
            )
            * self.max_freq
        )
        pe = mx.matmul(mx.expand_dims(position, axis=1), mx.expand_dims(div_term, axis=0))

        sin_pe = mx.sin(pe)
        cos_pe = mx.cos(pe)

        if self.cos_first:
            out = mx.concatenate(
                [mx.expand_dims(cos_pe, axis=-1), mx.expand_dims(sin_pe, axis=-1)],
                axis=-1,
            )
        else:
            out = mx.concatenate(
                [mx.expand_dims(sin_pe, axis=-1), mx.expand_dims(cos_pe, axis=-1)],
                axis=-1,
            )

        out = mx.reshape(out, (seq_len, self.dims)) * self.scale
        if x.ndim >= 2 and x.shape[-1] == self.dims:
            return mx.add(x, out)
        return out


__all__ = ["ALiBi", "RoPE", "SinusoidalPositionalEncoding"]
