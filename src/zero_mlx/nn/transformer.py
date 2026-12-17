"""Transformer attention, encoder, and decoder modules (`mlx.nn.transformer`) for zero_mlx."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable

from ml_switcheroo_compiler.core.config import ConfigContext

from zero_mlx._narrow import SymbolicDim
from zero_mlx._types import DTypeLike
from zero_mlx.array import array
from zero_mlx.dtypes import float32
import zero_mlx.fast as mx_fast
from zero_mlx.nn.activations import relu
from zero_mlx.nn.base import Module
from zero_mlx.nn.dropout import Dropout
from zero_mlx.nn.linear import Linear
from zero_mlx.nn.normalization import LayerNorm, RMSNorm
from zero_mlx.nn.positional_encoding import RoPE
from zero_mlx.nn.utils import checkpoint as nn_checkpoint
import zero_mlx.ops as mx


def _build_causal_bias_buffer(max_seq_len: int) -> array:
    """Build a `(1, 1, max_seq_len, max_seq_len)` float32 additive causal attention bias buffer.

    Args:
        max_seq_len: Maximum sequence length supported by the precomputed causal mask.

    Returns:
        Precomputed `float32` `array` with `0.0` on/below diagonal and `-1e9` strictly above diagonal.

    """
    with ConfigContext(eager_mode=True):
        rows: list[list[float]] = [
            [0.0 if col <= row else -1e9 for col in range(max_seq_len)]
            for row in range(max_seq_len)
        ]
        return array([[rows]], dtype=float32)


class MultiHeadAttention(Module):
    """Computes scaled dot-product attention across multiple parallel heads."""

    if TYPE_CHECKING:
        _causal_bias: array | None

    def __init__(
        self,
        dims: int,
        num_heads: int,
        query_input_dims: int | None = None,
        key_input_dims: int | None = None,
        value_input_dims: int | None = None,
        value_dims: int | None = None,
        value_output_dims: int | None = None,
        bias: bool = False,
        *,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        use_qk_norm: bool = False,
        qk_norm_eps: float = 1e-6,
        qk_zero_centered_rmsnorm: bool = False,
        rope_theta: float | None = None,
        rope_traditional: bool = False,
        max_seq_len: int = 2048,
        is_causal: bool = False,
    ) -> None:
        """Initialize `MultiHeadAttention`.

        Args:
            dims: Model query/key total dimensionality.
            num_heads: Number of attention heads.
            query_input_dims: Input dimension for queries (defaults to `dims`).
            key_input_dims: Input dimension for keys (defaults to `dims`).
            value_input_dims: Input dimension for values (defaults to `key_input_dims`).
            value_dims: Internal value projection dimension (defaults to `dims`).
            value_output_dims: Final output projection dimension (defaults to `dims`).
            bias: Whether linear projections include additive bias.
            num_kv_heads: Optional grouped-query key/value head count (defaults to `num_heads`).
            head_dim: Optional explicit per-head dimension (defaults to `dims // num_heads`).
            use_qk_norm: Whether to apply `RMSNorm` to per-head queries and keys.
            qk_norm_eps: Epsilon for query/key `RMSNorm`.
            qk_zero_centered_rmsnorm: Whether query/key `RMSNorm` uses `(1.0 + weight)` scaling.
            rope_theta: Optional `RoPE` base frequency (`None` disables rotary embeddings).
            rope_traditional: Whether optional `RoPE` rotates consecutive pairs.
            max_seq_len: Maximum sequence length for precomputed RoPE and causal mask buffers.
            is_causal: Whether to apply a precomputed buffer-backed causal attention mask.

        Raises:
            ValueError: If `dims`, `value_dims`, or `num_heads` violates head divisibility invariants.

        """
        super().__init__()
        eff_kv_heads: int = num_heads if num_kv_heads is None else num_kv_heads
        if num_heads <= 0 or eff_kv_heads <= 0 or num_heads % eff_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be positive and divisible by num_kv_heads ({eff_kv_heads})"
            )
        if head_dim is None:
            if dims % num_heads != 0:
                raise ValueError(f"dims ({dims}) must be divisible by num_heads ({num_heads})")
            eff_head_dim: int = dims // num_heads
        else:
            eff_head_dim = head_dim

        self.dims: int = dims
        self.num_heads: int = num_heads
        self.num_kv_heads: int = eff_kv_heads
        self.head_dim: int = eff_head_dim
        self.is_causal: bool = is_causal
        self.max_seq_len: int = max_seq_len

        q_in = query_input_dims if query_input_dims is not None else dims
        k_in = key_input_dims if key_input_dims is not None else dims
        v_in = value_input_dims if value_input_dims is not None else k_in
        q_proj_out = num_heads * eff_head_dim
        kv_proj_out = eff_kv_heads * eff_head_dim
        if value_dims is not None:
            if value_dims % eff_kv_heads != 0:
                raise ValueError(
                    f"value_dims ({value_dims}) must be divisible by num_kv_heads ({eff_kv_heads})"
                )
            v_head_dim = value_dims // eff_kv_heads
            v_proj_out = value_dims
            out_proj_in = num_heads * v_head_dim
        else:
            v_proj_out = kv_proj_out
            out_proj_in = q_proj_out
        v_out = value_output_dims if value_output_dims is not None else dims

        self.query_proj: Linear = Linear(q_in, q_proj_out, bias=bias)
        self.key_proj: Linear = Linear(k_in, kv_proj_out, bias=bias)
        self.value_proj: Linear = Linear(v_in, v_proj_out, bias=bias)
        self.out_proj: Linear = Linear(out_proj_in, v_out, bias=bias)
        self.q_norm: RMSNorm | None = (
            RMSNorm(eff_head_dim, eps=qk_norm_eps, zero_centered=qk_zero_centered_rmsnorm)
            if use_qk_norm
            else None
        )
        self.k_norm: RMSNorm | None = (
            RMSNorm(eff_head_dim, eps=qk_norm_eps, zero_centered=qk_zero_centered_rmsnorm)
            if use_qk_norm
            else None
        )
        self.rope: RoPE | None = (
            RoPE(
                eff_head_dim,
                traditional=rope_traditional,
                base=rope_theta,
                max_seq_len=max_seq_len,
            )
            if rope_theta is not None
            else None
        )
        if is_causal and max_seq_len > 0:
            self._register_buffer("_causal_bias", _build_causal_bias_buffer(max_seq_len))
        else:
            self._register_buffer("_causal_bias", None)
        self.bias: bool = bias

    @staticmethod
    def create_additive_causal_mask(n: int, dtype: DTypeLike = float32) -> array:
        """Create an `n x n` upper-triangular additive causal attention mask (`0` and `-inf`).

        Args:
            n: Sequence length.
            dtype: Output floating-point data type.

        Returns:
            Additive causal mask `array` of shape `(n, n)`.

        """
        indices = mx.arange(0, n)
        mask = mx.expand_dims(indices, axis=1) < mx.expand_dims(indices, axis=0)
        return mx.where(mask, float("-inf"), 0.0).astype(dtype)

    def __call__(
        self,
        queries: array,
        keys: array,
        values: array,
        mask: array | None = None,
    ) -> array:
        """Compute multi-head attention over `(queries, keys, values)`.

        Args:
            queries: Query tensor of shape `(B, L, D_q)`.
            keys: Key tensor of shape `(B, S, D_k)`.
            values: Value tensor of shape `(B, S, D_v)`.
            mask: Optional additive mask of shape broadcastable to `(B, H, L, S)`.

        Returns:
            Attention output `array` of shape `(B, L, value_output_dims)`.

        """
        b_sz, l_len, _ = queries.shape
        _, s_len, _ = keys.shape

        q = mx.reshape(self.query_proj(queries), (b_sz, l_len, self.num_heads, -1))
        k = mx.reshape(self.key_proj(keys), (b_sz, s_len, self.num_kv_heads, -1))
        v = mx.reshape(self.value_proj(values), (b_sz, s_len, self.num_kv_heads, -1))

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q = mx.transpose(q, (0, 2, 1, 3))
        k = mx.transpose(k, (0, 2, 1, 3))
        v = mx.transpose(v, (0, 2, 1, 3))

        if self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)

        eff_mask: array | str | None = mask
        if self.is_causal:
            c_buf = self._causal_bias
            if (
                isinstance(c_buf, array)
                and not isinstance(l_len, SymbolicDim)
                and not isinstance(s_len, SymbolicDim)
                and int(l_len) <= self.max_seq_len
                and int(s_len) <= self.max_seq_len
            ):
                c_slice = c_buf[:, :, : int(l_len), : int(s_len)]
                eff_mask = c_slice if mask is None else mx.add(c_slice, mask)
            else:
                eff_mask = "causal" if mask is None else mask

        scale = 1.0 / math.sqrt(float(q.shape[-1]))
        out = mx_fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=eff_mask)
        out = mx.transpose(out, (0, 2, 1, 3))
        out = mx.reshape(out, (b_sz, l_len, -1))
        return self.out_proj(out)


class GroupedQueryAttention(Module):
    """Grouped-Query Attention (`GQA`) layer with optional QK-RMSNorm, RoPE, and buffer-backed causal mask."""

    if TYPE_CHECKING:
        _causal_bias: array | None

    def __init__(
        self,
        dims: int,
        num_heads: int,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        bias: bool = False,
        use_qk_norm: bool = False,
        qk_norm_eps: float = 1e-6,
        qk_zero_centered_rmsnorm: bool = False,
        rope_theta: float | None = None,
        max_seq_len: int = 2048,
        is_causal: bool = False,
        *,
        rope_traditional: bool = False,
    ) -> None:
        """Initialize `GroupedQueryAttention`.

        Args:
            dims: Input and output hidden dimensionality.
            num_heads: Number of query attention heads.
            num_kv_heads: Number of key/value attention heads (defaults to `num_heads`).
            head_dim: Per-head projection dimension (defaults to `dims // num_heads`).
            bias: Whether linear projections include additive bias.
            use_qk_norm: Whether to apply per-head `RMSNorm` to queries and keys before RoPE.
            qk_norm_eps: Numerical stability epsilon for query/key `RMSNorm`.
            qk_zero_centered_rmsnorm: Whether query/key `RMSNorm` uses `(1.0 + weight)` scaling.
            rope_theta: Optional `RoPE` base frequency (`None` disables rotary embeddings).
            max_seq_len: Precomputed sequence buffer capacity for RoPE and `_causal_bias`.
            is_causal: Whether to apply a frozen `_causal_bias` additive mask.
            rope_traditional: Whether `RoPE` rotates consecutive feature pairs.

        Raises:
            ValueError: If `num_heads` is not divisible by `num_kv_heads` or `dims` is invalid.

        """
        super().__init__()
        eff_kv_heads: int = num_heads if num_kv_heads is None else num_kv_heads
        if num_heads <= 0 or eff_kv_heads <= 0 or num_heads % eff_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be positive and divisible by num_kv_heads ({eff_kv_heads})"
            )
        if head_dim is None:
            if dims % num_heads != 0:
                raise ValueError(f"dims ({dims}) must be divisible by num_heads ({num_heads})")
            eff_head_dim: int = dims // num_heads
        else:
            eff_head_dim = head_dim

        self.dims: int = dims
        self.num_heads: int = num_heads
        self.num_kv_heads: int = eff_kv_heads
        self.head_dim: int = eff_head_dim
        self.bias: bool = bias
        self.use_qk_norm: bool = use_qk_norm
        self.is_causal: bool = is_causal
        self.max_seq_len: int = max_seq_len

        q_dim: int = num_heads * eff_head_dim
        kv_dim: int = eff_kv_heads * eff_head_dim
        self.query_proj: Linear = Linear(dims, q_dim, bias=bias)
        self.key_proj: Linear = Linear(dims, kv_dim, bias=bias)
        self.value_proj: Linear = Linear(dims, kv_dim, bias=bias)
        self.out_proj: Linear = Linear(q_dim, dims, bias=bias)

        self.q_norm: RMSNorm | None = (
            RMSNorm(eff_head_dim, eps=qk_norm_eps, zero_centered=qk_zero_centered_rmsnorm)
            if use_qk_norm
            else None
        )
        self.k_norm: RMSNorm | None = (
            RMSNorm(eff_head_dim, eps=qk_norm_eps, zero_centered=qk_zero_centered_rmsnorm)
            if use_qk_norm
            else None
        )
        self.rope: RoPE | None = (
            RoPE(
                eff_head_dim,
                traditional=rope_traditional,
                base=rope_theta,
                max_seq_len=max_seq_len,
            )
            if rope_theta is not None
            else None
        )
        if is_causal and max_seq_len > 0:
            self._register_buffer("_causal_bias", _build_causal_bias_buffer(max_seq_len))
        else:
            self._register_buffer("_causal_bias", None)

    @property
    def q_proj(self) -> Linear:
        """Alias returning `self.query_proj`.

        Returns:
            Query `Linear` projection module.

        """
        return self.query_proj

    @q_proj.setter
    def q_proj(self, value: Linear) -> None:
        """Assign `self.query_proj`.

        Args:
            value: Replacement query `Linear` projection module.

        """
        self.query_proj = value

    @property
    def k_proj(self) -> Linear:
        """Alias returning `self.key_proj`.

        Returns:
            Key `Linear` projection module.

        """
        return self.key_proj

    @k_proj.setter
    def k_proj(self, value: Linear) -> None:
        """Assign `self.key_proj`.

        Args:
            value: Replacement key `Linear` projection module.

        """
        self.key_proj = value

    @property
    def v_proj(self) -> Linear:
        """Alias returning `self.value_proj`.

        Returns:
            Value `Linear` projection module.

        """
        return self.value_proj

    @v_proj.setter
    def v_proj(self, value: Linear) -> None:
        """Assign `self.value_proj`.

        Args:
            value: Replacement value `Linear` projection module.

        """
        self.value_proj = value

    @property
    def o_proj(self) -> Linear:
        """Alias returning `self.out_proj`.

        Returns:
            Output `Linear` projection module.

        """
        return self.out_proj

    @o_proj.setter
    def o_proj(self, value: Linear) -> None:
        """Assign `self.out_proj`.

        Args:
            value: Replacement output `Linear` projection module.

        """
        self.out_proj = value

    def __call__(
        self,
        queries: array,
        keys: array | None = None,
        values: array | None = None,
        mask: array | None = None,
        *,
        offset: int = 0,
    ) -> array:
        """Compute grouped-query attention over `queries` (and optional `keys`, `values`).

        Args:
            queries: Query tensor of shape `(B, L, dims)`.
            keys: Optional key tensor of shape `(B, S, dims)` (defaults to `queries` for self-attention).
            values: Optional value tensor of shape `(B, S, dims)` (defaults to `keys`).
            mask: Optional additive attention mask broadcastable to `(B, H, L, S)`.
            offset: Starting sequence offset forwarded to `RoPE` and causal mask slicing.

        Returns:
            Projected attention output `array` of shape `(B, L, dims)`.

        """
        k_in: array = queries if keys is None else keys
        v_in: array = k_in if values is None else values
        b_sz, l_len, _ = queries.shape
        _, s_len, _ = k_in.shape

        q = mx.reshape(self.query_proj(queries), (b_sz, l_len, self.num_heads, self.head_dim))
        k = mx.reshape(self.key_proj(k_in), (b_sz, s_len, self.num_kv_heads, self.head_dim))
        v = mx.reshape(self.value_proj(v_in), (b_sz, s_len, self.num_kv_heads, self.head_dim))

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q = mx.transpose(q, (0, 2, 1, 3))
        k = mx.transpose(k, (0, 2, 1, 3))
        v = mx.transpose(v, (0, 2, 1, 3))

        if self.rope is not None:
            q = self.rope(q, offset=offset)
            k = self.rope(k, offset=offset)

        eff_mask: array | str | None = mask
        if self.is_causal:
            c_buf = self._causal_bias
            if (
                isinstance(c_buf, array)
                and not isinstance(l_len, SymbolicDim)
                and not isinstance(s_len, SymbolicDim)
                and offset >= 0
                and offset + int(l_len) <= self.max_seq_len
                and int(s_len) <= self.max_seq_len
            ):
                c_slice = c_buf[:, :, offset : offset + int(l_len), : int(s_len)]
                eff_mask = c_slice if mask is None else mx.add(c_slice, mask)
            else:
                eff_mask = "causal" if mask is None else mask

        scale = 1.0 / math.sqrt(float(self.head_dim))
        attn_out = mx_fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=eff_mask)
        merged = mx.reshape(
            mx.transpose(attn_out, (0, 2, 1, 3)),
            (b_sz, l_len, self.num_heads * self.head_dim),
        )
        return self.out_proj(merged)


class TransformerEncoderLayer(Module):
    """A single Transformer encoder layer with self-attention and feed-forward network."""

    def __init__(
        self,
        dims: int,
        num_heads: int,
        mlp_dims: int | None = None,
        dropout: float = 0.0,
        activation: Callable[[array], array] = relu,
        norm_first: bool = True,
    ) -> None:
        """Initialize `TransformerEncoderLayer`.

        Args:
            dims: Model feature dimension.
            num_heads: Number of attention heads.
            mlp_dims: Hidden dimension of the feed-forward MLP (defaults to `4 * dims`).
            dropout: Dropout probability.
            activation: Activation function in the MLP block.
            norm_first: If True, apply pre-LayerNorm; otherwise post-LayerNorm.

        """
        super().__init__()
        self.dims: int = dims
        ff_dims: int = mlp_dims if mlp_dims is not None else dims * 4
        self.attention: MultiHeadAttention = MultiHeadAttention(dims, num_heads)
        self.ln1: LayerNorm = LayerNorm(dims)
        self.ln2: LayerNorm = LayerNorm(dims)
        self.linear1: Linear = Linear(dims, ff_dims)
        self.linear2: Linear = Linear(ff_dims, dims)
        self.dropout1: Dropout = Dropout(dropout)
        self.dropout2: Dropout = Dropout(dropout)
        self.activation: Callable[[array], array] = activation
        self.norm_first: bool = norm_first

    def __call__(self, x: array, mask: array | None = None) -> array:
        """Apply the Transformer encoder layer to `x`.

        Args:
            x: Input sequence `array` of shape `(B, L, dims)`.
            mask: Optional self-attention mask.

        Returns:
            Encoded `array` of shape `(B, L, dims)`.

        """
        if self.norm_first:
            y = self.ln1(x)
            y = self.attention(y, y, y, mask)
            x = x + self.dropout1(y)
            y = self.ln2(x)
            y = self.linear2(self.dropout2(self.activation(self.linear1(y))))
            return x + y

        y = self.attention(x, x, x, mask)
        x = self.ln1(x + self.dropout1(y))
        y = self.linear2(self.dropout2(self.activation(self.linear1(x))))
        return self.ln2(x + y)


class TransformerEncoder(Module):
    """A stack of `num_layers` `TransformerEncoderLayer` blocks."""

    def __init__(
        self,
        num_layers: int,
        dims: int,
        num_heads: int,
        mlp_dims: int | None = None,
        dropout: float = 0.0,
        activation: Callable[[array], array] = relu,
        norm_first: bool = True,
        checkpoint: bool = False,
    ) -> None:
        """Initialize `TransformerEncoder`.

        Args:
            num_layers: Number of stacked encoder layers.
            dims: Model dimension.
            num_heads: Number of attention heads per layer.
            mlp_dims: Feed-forward hidden dimension.
            dropout: Dropout probability.
            activation: MLP activation function.
            norm_first: Whether to use pre-norm.
            checkpoint: Whether to enable gradient checkpointing.

        """
        super().__init__()
        self.dims: int = dims
        self.checkpoint: bool = checkpoint
        self.layers: list[TransformerEncoderLayer] = [
            TransformerEncoderLayer(
                dims,
                num_heads,
                mlp_dims=mlp_dims,
                dropout=dropout,
                activation=activation,
                norm_first=norm_first,
            )
            for _ in range(num_layers)
        ]
        self.ln: LayerNorm = LayerNorm(dims)

    def __call__(self, x: array, mask: array | None = None) -> array:
        """Run the encoder stack on `x`.

        Args:
            x: Input `array` of shape `(B, L, dims)`.
            mask: Optional attention mask.

        Returns:
            Encoded output `array`.

        """
        for layer in self.layers:
            if self.checkpoint:
                res = nn_checkpoint(layer)(x) if mask is None else nn_checkpoint(layer)(x, mask)
                x = res[0] if isinstance(res, tuple) else res
            else:
                x = layer(x, mask)
        return self.ln(x)


class TransformerDecoderLayer(Module):
    """A single Transformer decoder layer with self-attention, cross-attention, and MLP."""

    def __init__(
        self,
        dims: int,
        num_heads: int,
        mlp_dims: int | None = None,
        dropout: float = 0.0,
        activation: Callable[[array], array] = relu,
        norm_first: bool = True,
    ) -> None:
        """Initialize `TransformerDecoderLayer`.

        Args:
            dims: Model feature dimension.
            num_heads: Number of attention heads.
            mlp_dims: Hidden dimension of the feed-forward MLP (defaults to `4 * dims`).
            dropout: Dropout probability.
            activation: Activation function in the MLP block.
            norm_first: Whether to apply LayerNorm before attention/MLP sublayers.

        """
        super().__init__()
        self.dims: int = dims
        ff_dims: int = mlp_dims if mlp_dims is not None else dims * 4
        self.self_attn: MultiHeadAttention = MultiHeadAttention(dims, num_heads)
        self.cross_attn: MultiHeadAttention = MultiHeadAttention(dims, num_heads)
        self.ln1: LayerNorm = LayerNorm(dims)
        self.ln2: LayerNorm = LayerNorm(dims)
        self.ln3: LayerNorm = LayerNorm(dims)
        self.linear1: Linear = Linear(dims, ff_dims)
        self.linear2: Linear = Linear(ff_dims, dims)
        self.dropout1: Dropout = Dropout(dropout)
        self.dropout2: Dropout = Dropout(dropout)
        self.dropout3: Dropout = Dropout(dropout)
        self.activation: Callable[[array], array] = activation
        self.norm_first: bool = norm_first

    def __call__(
        self,
        x: array,
        memory: array,
        x_mask: array | None = None,
        memory_mask: array | None = None,
    ) -> array:
        """Apply the Transformer decoder layer to `(x, memory)`.

        Args:
            x: Target sequence `array` of shape `(B, T, dims)`.
            memory: Encoded memory `array` of shape `(B, S, dims)`.
            x_mask: Optional target self-attention mask.
            memory_mask: Optional encoder-decoder cross-attention mask.

        Returns:
            Decoded `array` of shape `(B, T, dims)`.

        """
        if self.norm_first:
            y = self.ln1(x)
            x = x + self.dropout1(self.self_attn(y, y, y, x_mask))
            y = self.ln2(x)
            x = x + self.dropout2(self.cross_attn(y, memory, memory, memory_mask))
            y = self.ln3(x)
            y = self.linear2(self.dropout3(self.activation(self.linear1(y))))
            return x + y

        x = self.ln1(x + self.dropout1(self.self_attn(x, x, x, x_mask)))
        x = self.ln2(x + self.dropout2(self.cross_attn(x, memory, memory, memory_mask)))
        y = self.linear2(self.dropout3(self.activation(self.linear1(x))))
        return self.ln3(x + y)


class TransformerDecoder(Module):
    """A stack of `num_layers` `TransformerDecoderLayer` blocks."""

    def __init__(
        self,
        num_layers: int,
        dims: int,
        num_heads: int,
        mlp_dims: int | None = None,
        dropout: float = 0.0,
        activation: Callable[[array], array] = relu,
        norm_first: bool = True,
        checkpoint: bool = False,
    ) -> None:
        """Initialize `TransformerDecoder`.

        Args:
            num_layers: Number of stacked decoder layers.
            dims: Model dimension.
            num_heads: Number of attention heads.
            mlp_dims: Feed-forward hidden dimension.
            dropout: Dropout probability.
            activation: MLP activation function.
            norm_first: Whether to use pre-norm.
            checkpoint: Whether to enable gradient checkpointing.

        """
        super().__init__()
        self.dims: int = dims
        self.checkpoint: bool = checkpoint
        self.layers: list[TransformerDecoderLayer] = [
            TransformerDecoderLayer(
                dims,
                num_heads,
                mlp_dims=mlp_dims,
                dropout=dropout,
                activation=activation,
                norm_first=norm_first,
            )
            for _ in range(num_layers)
        ]
        self.ln: LayerNorm = LayerNorm(dims)

    def __call__(
        self,
        x: array,
        memory: array,
        x_mask: array | None = None,
        memory_mask: array | None = None,
    ) -> array:
        """Run the decoder stack on `(x, memory)`.

        Args:
            x: Target sequence `array`.
            memory: Encoder memory `array`.
            x_mask: Optional target self-attention mask.
            memory_mask: Optional cross-attention mask.

        Returns:
            Decoded `array`.

        """
        for layer in self.layers:
            if self.checkpoint:
                res = nn_checkpoint(layer)(x, memory)
                x = res[0] if isinstance(res, tuple) else res
            else:
                x = layer(x, memory, x_mask, memory_mask)
        return self.ln(x)


class Transformer(Module):
    """Standard encoder-decoder Transformer model."""

    def __init__(
        self,
        dims: int = 512,
        num_heads: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        mlp_dims: int | None = None,
        dropout: float = 0.0,
        activation: Callable[[array], array] = relu,
        custom_encoder: Module | None = None,
        custom_decoder: Module | None = None,
        norm_first: bool = True,
        checkpoint: bool = False,
    ) -> None:
        """Initialize `Transformer`.

        Args:
            dims: Model feature dimension.
            num_heads: Number of attention heads.
            num_encoder_layers: Number of encoder layers.
            num_decoder_layers: Number of decoder layers.
            mlp_dims: Feed-forward hidden dimension.
            dropout: Dropout probability.
            activation: MLP activation function.
            custom_encoder: Optional custom encoder `Module`.
            custom_decoder: Optional custom decoder `Module`.
            norm_first: Whether to use pre-norm.
            checkpoint: Whether to use gradient checkpointing.

        """
        super().__init__()
        self.dims: int = dims
        self.encoder: Module = (
            custom_encoder
            if custom_encoder is not None
            else TransformerEncoder(
                num_encoder_layers,
                dims,
                num_heads,
                mlp_dims=mlp_dims,
                dropout=dropout,
                activation=activation,
                norm_first=norm_first,
                checkpoint=checkpoint,
            )
        )
        self.decoder: Module = (
            custom_decoder
            if custom_decoder is not None
            else TransformerDecoder(
                num_decoder_layers,
                dims,
                num_heads,
                mlp_dims=mlp_dims,
                dropout=dropout,
                activation=activation,
                norm_first=norm_first,
                checkpoint=checkpoint,
            )
        )

    def __call__(
        self,
        src: array,
        tgt: array,
        src_mask: array | None = None,
        tgt_mask: array | None = None,
        memory_mask: array | None = None,
    ) -> array:
        """Run encoder-decoder forward pass on `(src, tgt)`.

        Args:
            src: Source sequence `array` of shape `(B, S, dims)`.
            tgt: Target sequence `array` of shape `(B, T, dims)`.
            src_mask: Optional source self-attention mask.
            tgt_mask: Optional target self-attention mask.
            memory_mask: Optional encoder-decoder cross-attention mask.

        Returns:
            Decoded output `array` of shape `(B, T, dims)`.

        """
        mem_res: array | tuple[array, ...] = self.encoder._call_forward(src, src_mask)
        memory: array = mem_res[0] if isinstance(mem_res, tuple) else mem_res
        out_res: array | tuple[array, ...] = self.decoder._call_forward(
            tgt, memory, tgt_mask, memory_mask
        )
        return out_res[0] if isinstance(out_res, tuple) else out_res


__all__ = [
    "GroupedQueryAttention",
    "MultiHeadAttention",
    "Transformer",
    "TransformerDecoder",
    "TransformerDecoderLayer",
    "TransformerEncoder",
    "TransformerEncoderLayer",
]
