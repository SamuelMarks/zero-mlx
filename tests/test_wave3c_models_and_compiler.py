"""End-to-end Wave 3C tests for general `nn.Module` tree capture, compiler autodiff, and Eager+AoT IR routing."""

from __future__ import annotations

import copy
import importlib
import os
import pathlib
import subprocess
import sys
from typing import Sequence

from ml_switcheroo_compiler import FrozenTensorArchive
from ml_switcheroo_compiler.backends.eager_registry import ShapeProtocol
from ml_switcheroo_compiler.backends.registry import BackendRegistry, get_active_backend
from ml_switcheroo_compiler.contracts.conversion_pipeline import (
    trace_functionalized_module_to_proven_graph,
)
from ml_switcheroo_compiler.core.config import ConfigContext, config as compiler_config
from ml_switcheroo_compiler.core.dtype import DType as CDType
from ml_switcheroo_compiler.core.errors import AutodiffFault
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.grad.typeclasses import DifferentiableOpDictionary
from ml_switcheroo_compiler.interpreter.eager_ir import (
    eager_ir_audit_scope,
    get_eager_ir_proven_graphs,
    get_eager_ir_step_count,
    reset_eager_ir_telemetry,
)
import ml_switcheroo_compiler.ops as sops
from ml_switcheroo_compiler.tracing import ProxyTensor, TracerSession
from ml_switcheroo_compiler.transforms.autodiff_rules.common import (
    UnconnectedGradients,
    _DIFFERENTIABLE_OP_WITNESSES,
)
from ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry import _JVP_REGISTRY
from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import _VJP_REGISTRY
from ml_switcheroo_compiler.verification import lower_and_verify_backend, trace_and_verify_module
from ml_switcheroo_ir import (
    DType as IrDType,
    LogicalEdge,
    LogicalGraph,
    LogicalNode,
    SymVar,
    TensorShape,
    TensorSpec,
)
from ml_switcheroo_ir.typeclasses import Err, Ok
from ml_switcheroo_ir.validation.grounding import audit_graph_grounding
import pytest

import zero_mlx as mx
from zero_mlx._contracts import (
    ZERO_MLX_DIALECT_CONTRACT,
    _assign_container_path_leaf,
    _canonicalize_traced_graph_nodes,
    _infer_constant_onnx_dtype_code,
    _resolve_node_alias,
    functionalize_mlx_module,
    hydrate_mlx_module_from_archive,
)
from zero_mlx._narrow import (
    SymbolicDim,
    array_from_pytree_leaf,
    narrow_compiler_tensor,
    narrow_static_dim,
    shape_tuple,
)
from zero_mlx._types import NestedSequence, PyTree, Scalar
from zero_mlx.array import _restore_getitem_symbolic_dims, _unwrap_nested_arrays, array
from zero_mlx.export import TracedFunctionRecord, TracedNodeOutputSpec, _evaluate_trace_record
import zero_mlx.fast as mx_fast
import zero_mlx.new_ops as mx_new_ops
import zero_mlx.nn as nn
from zero_mlx.nn.utils import LossCallable
import zero_mlx.optimizers as optim
from zero_mlx.utils import tree_flatten


class MlxMLP(nn.Module):
    """Multi-layer perceptron using arbitrary `fc1`, `bn`, `fc2`, `out_proj` attribute names."""

    def __init__(self, in_dim: int = 8, hidden_dim: int = 16, out_dim: int = 4) -> None:
        """Initialize `MlxMLP`.

        Args:
            in_dim: Input feature dimension.
            hidden_dim: Hidden layer dimension.
            out_dim: Output logit dimension.

        """
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn = nn.BatchNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def __call__(self, x: array) -> array:
        """Run forward pass through `MlxMLP`.

        Args:
            x: Input tensor of shape `(B, in_dim)`.

        Returns:
            Logit tensor of shape `(B, out_dim)`.

        """
        h = nn.relu(self.bn(self.fc1(x)))
        h = nn.silu(self.fc2(h))
        return self.out_proj(h)


class MlxCNN(nn.Module):
    """NHWC convolutional classifier verifying `(B, 4, 4, 2)` -> `(B, 32)` -> `(B, 2)`."""

    def __init__(self) -> None:
        """Initialize `MlxCNN` with `conv1`, `bn`, and `fc` layers."""
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=2, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm(2)
        self.fc = nn.Linear(32, 2)

    def __call__(self, x: array) -> array:
        """Run forward pass through `MlxCNN`.

        Args:
            x: NHWC input tensor of shape `(B, 4, 4, 3)`.

        Returns:
            Logit tensor of shape `(B, 2)`.

        """
        h = nn.relu(self.bn(self.conv1(x)))
        bsz = h.shape[0]
        flat = h.reshape(bsz, -1)
        return self.fc(flat)


class NanoGPTBlock(nn.Module):
    """Single causal self-attention + MLP block for `MlxNanoGPT`."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        """Initialize `NanoGPTBlock`.

        Args:
            d_model: Model hidden dimension.
            n_heads: Number of attention heads.

        """
        super().__init__()
        self.n_heads: int = n_heads
        self.head_dim: int = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp_fc = nn.Linear(d_model, 2 * d_model)
        self.mlp_proj = nn.Linear(2 * d_model, d_model)

    def __call__(self, x: array) -> array:
        """Apply pre-norm causal attention and feed-forward residual block.

        Args:
            x: Hidden state tensor of shape `(B, T, D)`.

        Returns:
            Updated hidden state tensor of shape `(B, T, D)`.

        """
        bsz, seq_len, d_model = x.shape[0], x.shape[1], x.shape[2]
        h = self.norm1(x)
        qkv = self.qkv_proj(h)
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        attn_out = mx_fast.scaled_dot_product_attention(
            q,
            k,
            v,
            scale=1.0 / (float(self.head_dim) ** 0.5),
            mask="causal",
        )
        merged = attn_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, d_model)
        x = x + self.c_proj(merged)
        m = self.mlp_proj(nn.gelu(self.mlp_fc(self.norm2(x))))
        return x + m


class MlxNanoGPT(nn.Module):
    """Compact NanoGPT language model with token/position embeddings, block list, and `lm_head`."""

    def __init__(
        self, vocab_size: int = 16, max_seq: int = 8, d_model: int = 8, n_heads: int = 2
    ) -> None:
        """Initialize `MlxNanoGPT`.

        Args:
            vocab_size: Vocabulary size.
            max_seq: Maximum sequence length.
            d_model: Hidden dimension.
            n_heads: Attention head count.

        """
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq, d_model)
        self.blocks = [NanoGPTBlock(d_model, n_heads)]
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def __call__(self, idx: array) -> array:
        """Compute token logits for integer token IDs `idx`.

        Args:
            idx: Token index tensor of shape `(B, T)`.

        Returns:
            Logit tensor of shape `(B, T, vocab_size)`.

        """
        seq_len = idx.shape[1]
        pos = mx.arange(0, seq_len, dtype=mx.int32)
        x = self.emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


class Gemma4Attention(nn.Module):
    """Grouped-Query Attention with RMSNorm and 4-D RoPE for `MlxGemma4`."""

    def __init__(self, d_model: int = 16, num_heads: int = 4, num_kv_heads: int = 2) -> None:
        """Initialize `Gemma4Attention`.

        Args:
            d_model: Hidden dimension.
            num_heads: Query head count.
            num_kv_heads: Key/value head count.

        """
        super().__init__()
        self.num_heads: int = num_heads
        self.num_kv_heads: int = num_kv_heads
        self.head_dim: int = d_model // num_heads
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=10000.0)

    def __call__(self, x: array) -> array:
        """Run GQA attention with RoPE over `x`.

        Args:
            x: Input tensor of shape `(B, T, D)`.

        Returns:
            Projected attention output of shape `(B, T, D)`.

        """
        bsz, seq_len = x.shape[0], x.shape[1]
        q = (
            self.q_proj(x)
            .reshape(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        k = (
            self.k_proj(x)
            .reshape(bsz, seq_len, self.num_kv_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        v = (
            self.v_proj(x)
            .reshape(bsz, seq_len, self.num_kv_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        q = self.rope(q)
        k = self.rope(k)
        attn = mx_fast.scaled_dot_product_attention(
            q,
            k,
            v,
            scale=1.0 / (float(self.head_dim) ** 0.5),
            mask="causal",
        )
        merged = attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(merged)


class MlxGemma4(nn.Module):
    """Compact Gemma 4 decoder model with RMSNorm, RoPE, GQA, and GeGLU (`gate_proj`/`up_proj`/`down_proj`)."""

    def __init__(self, vocab_size: int = 16, d_model: int = 16, ffn_dim: int = 24) -> None:
        """Initialize `MlxGemma4`.

        Args:
            vocab_size: Vocabulary size.
            d_model: Hidden dimension.
            ffn_dim: Intermediate GeGLU dimension.

        """
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = Gemma4Attention(d_model=d_model, num_heads=4, num_kv_heads=2)
        self.norm2 = nn.RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def __call__(self, tokens: array) -> array:
        """Run `MlxGemma4` forward pass on token indices.

        Args:
            tokens: Integer token tensor of shape `(B, T)`.

        Returns:
            Logit tensor of shape `(B, T, vocab_size)`.

        """
        x = self.embed(tokens)
        x = x + self.attn(self.norm1(x))
        h = self.norm2(x)
        geglu = nn.gelu(self.gate_proj(h)) * self.up_proj(h)
        x = x + self.down_proj(geglu)
        return self.lm_head(self.final_norm(x))


class Qwen3Attention(nn.Module):
    """Qwen 3 GQA attention with QK-RMSNorm, custom-theta RoPE, and traced `offset` support."""

    def __init__(self, d_model: int = 16, num_heads: int = 4, num_kv_heads: int = 2) -> None:
        """Initialize `Qwen3Attention`.

        Args:
            d_model: Hidden dimension.
            num_heads: Query head count.
            num_kv_heads: Key/value head count.

        """
        super().__init__()
        self.num_heads: int = num_heads
        self.num_kv_heads: int = num_kv_heads
        self.head_dim: int = d_model // num_heads
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.rope = nn.RoPE(self.head_dim, traditional=True, base=1000000.0)

    def __call__(self, x: array, offset: int | array = 0) -> array:
        """Run QK-normalized GQA attention with custom-theta RoPE.

        Args:
            x: Input tensor of shape `(B, T, D)`.
            offset: Scalar integer or traced `array` position offset.

        Returns:
            Output tensor of shape `(B, T, D)`.

        """
        bsz, seq_len = x.shape[0], x.shape[1]
        q = self.q_norm(self.q_proj(x).reshape(bsz, seq_len, self.num_heads, self.head_dim))
        k = self.k_norm(self.k_proj(x).reshape(bsz, seq_len, self.num_kv_heads, self.head_dim))
        v = self.v_proj(x).reshape(bsz, seq_len, self.num_kv_heads, self.head_dim)
        q = self.rope(q.transpose(0, 2, 1, 3), offset=offset)
        k = self.rope(k.transpose(0, 2, 1, 3), offset=offset)
        v = v.transpose(0, 2, 1, 3)
        attn = mx_fast.scaled_dot_product_attention(
            q,
            k,
            v,
            scale=1.0 / (float(self.head_dim) ** 0.5),
            mask="causal",
        )
        merged = attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(merged)


class MlxQwen3(nn.Module):
    """Compact Qwen 3 decoder model with QK-norm, custom-theta RoPE, GQA, and SwiGLU."""

    def __init__(self, vocab_size: int = 16, d_model: int = 16, ffn_dim: int = 24) -> None:
        """Initialize `MlxQwen3`.

        Args:
            vocab_size: Vocabulary size.
            d_model: Hidden dimension.
            ffn_dim: Intermediate SwiGLU dimension.

        """
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = Qwen3Attention(d_model=d_model, num_heads=4, num_kv_heads=2)
        self.norm2 = nn.RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def __call__(self, tokens: array, offset: int | array = 0) -> array:
        """Run `MlxQwen3` forward pass on `tokens` with optional traced `offset`.

        Args:
            tokens: Integer token tensor of shape `(B, T)`.
            offset: Starting position offset (`int` or traced `array`).

        Returns:
            Logit tensor of shape `(B, T, vocab_size)`.

        """
        x = self.embed(tokens)
        x = x + self.attn(self.norm1(x), offset=offset)
        h = self.norm2(x)
        swiglu = nn.silu(self.gate_proj(h)) * self.up_proj(h)
        x = x + self.down_proj(swiglu)
        return self.lm_head(self.final_norm(x))


def test_eager_ir_routing_and_import_respects_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify eager ops build/evaluate `ProvenGraph`s and `SWITCHEROO_EAGER_MODE=0` preserves non-eager mode.

    Args:
        monkeypatch: Pytest environment monkeypatch fixture.

    """
    reset_eager_ir_telemetry()
    with eager_ir_audit_scope():
        a = array([[1.0, 2.0], [3.0, 4.0]])
        b = array([[0.5, -1.0], [2.0, 1.5]])
        out = mx.matmul(a, b) + mx.sin(a)
        assert out.shape == (2, 2)
        steps = get_eager_ir_step_count()
        graphs = get_eager_ir_proven_graphs()
    assert steps > 0
    assert len(graphs) > 0

    monkeypatch.setenv("SWITCHEROO_EAGER_MODE", "0")
    prev_eager = compiler_config.eager_mode
    try:
        compiler_config.eager_mode = False
        importlib.reload(mx)
        assert compiler_config.eager_mode is False
    finally:
        monkeypatch.delenv("SWITCHEROO_EAGER_MODE", raising=False)
        compiler_config.eager_mode = prev_eager
        importlib.reload(mx)
        assert compiler_config.eager_mode is True


def test_general_module_tree_capture_and_batchnorm_freeze() -> None:
    """Verify arbitrary attribute names, nested containers, orphan child tracking, and frozen BatchNorm buffers."""
    mlp = MlxMLP(in_dim=4, hidden_dim=6, out_dim=2)
    all_flat = dict(tree_flatten(mlp.parameters()))
    train_flat = dict(tree_flatten(mlp.trainable_parameters()))
    assert "fc1.weight" in train_flat
    assert "fc2.weight" in train_flat
    assert "out_proj.weight" in train_flat
    assert "bn.weight" in train_flat
    assert "bn.bias" in train_flat
    assert "bn.running_mean" in all_flat
    assert "bn.running_var" in all_flat
    assert "bn.running_mean" not in train_flat
    assert "bn.running_var" not in train_flat

    mlp.eval()
    assert mlp.training is False
    assert mlp.bn.training is False
    mlp.train()
    assert mlp.training is True
    assert mlp.bn.training is True

    class ContainerAndOrphanNet(nn.Module):
        """Module exercising tuple/dict submodule containers, orphan construction, and re-entrant init."""

        def __init__(self) -> None:
            """Initialize `ContainerAndOrphanNet`."""
            super().__init__()
            self.child_0 = nn.Linear(2, 2)
            _ = nn.Linear(2, 2)
            self.tuple_blocks = (nn.BatchNorm(2), nn.Linear(2, 2))
            self.dict_blocks = {"proj": nn.Linear(2, 2), "scale": array([1.0, 2.0])}
            self.nested_seq = [[nn.BatchNorm(2)], [nn.Linear(2, 2)]]
            self.nested_dict = {"sub": {"lin": nn.Linear(2, 2)}}

        def __call__(self, x: array) -> array:
            """Run forward pass through tuple and dict submodules.

            Args:
                x: Input tensor of shape `(B, 2)`.

            Returns:
                Output tensor of shape `(B, 2)`.

            """
            bn_layer = self.tuple_blocks[0]
            lin_layer = self.tuple_blocks[1]
            proj_layer = self.dict_blocks["proj"]
            scale_param = self.dict_blocks["scale"]
            if (
                isinstance(bn_layer, nn.BatchNorm)
                and isinstance(lin_layer, nn.Linear)
                and isinstance(proj_layer, nn.Linear)
                and isinstance(scale_param, array)
            ):
                return proj_layer(lin_layer(bn_layer(x))) * scale_param
            return x

    cnet = ContainerAndOrphanNet()
    c_all = dict(tree_flatten(cnet.parameters()))
    c_train = dict(tree_flatten(cnet.trainable_parameters()))
    assert "child_0.weight" in c_train
    assert "child_1.weight" in c_train
    assert "tuple_blocks.0.running_mean" in c_all
    assert "tuple_blocks.0.running_mean" not in c_train
    assert "tuple_blocks.1.weight" in c_train
    assert "dict_blocks.proj.weight" in c_train
    assert "dict_blocks.scale" in c_train
    assert "nested_seq.0.0.running_mean" in c_all
    assert "nested_dict.sub.lin.weight" in c_train
    cnet.apply(lambda p: p * 1.0)

    cnet.eval()
    assert cnet.tuple_blocks[0].training is False
    cnet.train()
    assert cnet.tuple_blocks[0].training is True

    spec = TensorSpec(dtype=IrDType.float32, shape=TensorShape((2, 2)))
    proven = trace_functionalized_module_to_proven_graph(
        ZERO_MLX_DIALECT_CONTRACT,
        cnet,
        [spec],
        name="ContainerNet",
    )
    assert isinstance(proven, Ok)

    cnet["mixed_list"] = [nn.Linear(2, 2), "tag"]
    cnet["mixed_dict"] = {"lin": nn.Linear(2, 2), "tag": "meta"}
    _ = cnet.parameters()
    _ = cnet.filter_and_map(nn.Module.valid_parameter_filter)


def test_aot_proven_graph_and_analytical_grads_across_all_five_models() -> None:
    """Verify `trace_functionalized_module_to_proven_graph` -> `Ok(ProvenGraph)` and `nn.value_and_grad` across all 5 models."""
    mx.random.seed(42)

    # 1. MlxMLP
    mlp = MlxMLP(in_dim=4, hidden_dim=8, out_dim=3)
    mlp_spec = TensorSpec(dtype=IrDType.float32, shape=TensorShape((2, 4)))
    assert mlp.bn.running_mean is not None
    mlp_mean_before = mlp.bn.running_mean.tolist()
    mlp_proven = trace_functionalized_module_to_proven_graph(
        ZERO_MLX_DIALECT_CONTRACT,
        mlp,
        [mlp_spec],
        name="MlxMLP",
    )
    assert isinstance(mlp_proven, Ok)
    assert mlp.bn.running_mean is not None
    assert mlp.bn.running_mean.tolist() == mlp_mean_before

    # Verify functionalize_mlx_module returns updated non-trainable BatchNorm buffers
    func_mlp_res = functionalize_mlx_module(mlp)
    assert isinstance(func_mlp_res, Ok)
    f_mlp = func_mlp_res.value
    x_mlp = mx.ones((2, 4))
    fwd_res = f_mlp.pure_forward(
        f_mlp.trainable_params, f_mlp.non_trainable_buffers, (x_mlp._tensor,)
    )
    assert isinstance(fwd_res, Ok)
    _, updated_bufs = fwd_res.value
    assert isinstance(updated_bufs, dict) and "bn" in updated_bufs

    # 2. MlxCNN ((B, 4, 4, 3) -> Conv2d (B, 4, 4, 2) -> reshape (B, 32) -> Linear (B, 2)) + dilated Conv2d
    cnn = MlxCNN()
    cnn_spec = TensorSpec(
        dtype=IrDType.float32,
        shape=TensorShape(("B", 4, 4, 3)),
    )
    cnn_proven = trace_functionalized_module_to_proven_graph(
        ZERO_MLX_DIALECT_CONTRACT,
        cnn,
        [cnn_spec],
        name="MlxCNN",
    )
    assert isinstance(cnn_proven, Ok)
    x_img = mx.random.normal((2, 4, 4, 3))
    assert cnn(x_img).shape == (2, 2)

    dilated_conv = nn.Conv2d(in_channels=2, out_channels=2, kernel_size=3, padding=0, dilation=2)
    x_dil = mx.ones((1, 5, 5, 2))
    assert dilated_conv(x_dil).shape == (1, 1, 1, 2)
    dil_spec = TensorSpec(
        dtype=IrDType.float32,
        shape=TensorShape((1, 5, 5, 2)),
    )
    assert isinstance(
        trace_functionalized_module_to_proven_graph(
            ZERO_MLX_DIALECT_CONTRACT, dilated_conv, [dil_spec], name="DilatedConv2d"
        ),
        Ok,
    )

    # 3. MlxNanoGPT
    gpt = MlxNanoGPT(vocab_size=12, max_seq=6, d_model=8, n_heads=2)
    tok_spec = TensorSpec(dtype=IrDType.int32, shape=TensorShape((2, 4)))
    gpt_proven = trace_functionalized_module_to_proven_graph(
        ZERO_MLX_DIALECT_CONTRACT,
        gpt,
        [tok_spec],
        name="MlxNanoGPT",
    )
    assert isinstance(gpt_proven, Ok)

    # 4. MlxGemma4
    gemma = MlxGemma4(vocab_size=12, d_model=16, ffn_dim=24)
    gemma_proven = trace_functionalized_module_to_proven_graph(
        ZERO_MLX_DIALECT_CONTRACT,
        gemma,
        [tok_spec],
        name="MlxGemma4",
    )
    assert isinstance(gemma_proven, Ok)

    # 5. MlxQwen3 (including traced offset!)
    qwen = MlxQwen3(vocab_size=12, d_model=16, ffn_dim=24)
    off_spec = TensorSpec(dtype=IrDType.int32, shape=TensorShape(()))
    qwen_proven = trace_functionalized_module_to_proven_graph(
        ZERO_MLX_DIALECT_CONTRACT,
        qwen,
        [tok_spec, off_spec],
        name="MlxQwen3",
    )
    assert isinstance(qwen_proven, Ok)

    # Verify analytical compiler nn.value_and_grad produces full non-empty gradients on all 5 models
    toks = array([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=mx.int32)
    for model, sample_in in (
        (mlp, mx.random.normal((2, 4))),
        (cnn, x_img),
        (gpt, toks),
        (gemma, toks),
        (qwen, toks),
    ):
        flat_tr = tree_flatten(model.trainable_parameters())
        expected_keys = {k for k, _ in (flat_tr if isinstance(flat_tr, list) else [])}
        assert len(expected_keys) >= 4

        def _make_loss(cur_mod: nn.Module) -> LossCallable:
            """Bind `cur_mod` into a `LossCallable`-conforming mean-squared loss function.

            Args:
                cur_mod: Target `nn.Module` instance.

            Returns:
                Variadic `LossCallable`.

            """

            def _sum_sq_loss(*args: array | nn.Module, **kwargs: array) -> array:
                """Compute mean squared output loss for gradient verification.

                Args:
                    *args: Positional input batch `array`.
                    **kwargs: Unused keyword arguments.

                Returns:
                    Scalar loss `array`.

                """
                _ = kwargs
                x_batch = args[0]
                if not isinstance(x_batch, array):
                    return array(0.0)
                preds = cur_mod._call_forward(x_batch)
                out_arr = preds[0] if isinstance(preds, tuple) else preds
                return mx.mean(out_arr * out_arr)

            return _sum_sq_loss

        loss_val, grads_tree = nn.value_and_grad(model, _make_loss(model))(sample_in)
        assert loss_val.ndim == 0
        raw_g_flat = tree_flatten(grads_tree)
        grad_flat = dict(raw_g_flat if isinstance(raw_g_flat, list) else [])
        assert set(grad_flat.keys()) == expected_keys
        assert any(
            isinstance(g, array) and float(mx.sum(mx.abs(g)).item().real) > 0.0
            for g in grad_flat.values()
        )


def test_mnist_sgd_and_adam_training_convergence() -> None:
    """Verify synthetic MNIST-style classification loss strictly decreases under both SGD and Adam."""
    mx.random.seed(7)
    images = mx.random.normal((8, 4, 4, 1))
    targets = mx.random.normal((8, 4))

    class TinyMnistNet(nn.Module):
        """Compact conv+MLP classifier for synthetic 4x4x1 MNIST batches."""

        def __init__(self) -> None:
            """Initialize `TinyMnistNet`."""
            super().__init__()
            self.conv1 = nn.Conv2d(1, 2, kernel_size=3, padding=1)
            self.fc1 = nn.Linear(32, 8)
            self.fc2 = nn.Linear(8, 4)

        def __call__(self, x: array) -> array:
            """Forward pass producing class scores.

            Args:
                x: Image batch `(B, 4, 4, 1)`.

            Returns:
                Scores `(B, 4)`.

            """
            h = nn.relu(self.conv1(x)).reshape(x.shape[0], -1)
            return self.fc2(nn.relu(self.fc1(h)))

    for opt_kind in ("sgd", "adam"):
        mx.random.seed(11)
        net = TinyMnistNet()
        optimizer: optim.Optimizer = (
            optim.SGD(learning_rate=0.05) if opt_kind == "sgd" else optim.Adam(learning_rate=0.02)
        )

        def _make_mse(m: TinyMnistNet) -> LossCallable:
            """Bind `m` into a `LossCallable` MSE training objective.

            Args:
                m: Target `TinyMnistNet` instance.

            Returns:
                Variadic `LossCallable`.

            """

            def _mse_loss(*args: array | nn.Module, **kwargs: array) -> array:
                """Mean squared error training objective.

                Args:
                    *args: `(x_in, y_in)` positional batch arrays.
                    **kwargs: Unused keyword arguments.

                Returns:
                    Scalar MSE loss.

                """
                _ = kwargs
                x_in, y_in = args[0], args[1]
                if not isinstance(x_in, array) or not isinstance(y_in, array):
                    return array(0.0)
                diff = m(x_in) - y_in
                return mx.mean(diff * diff)

            return _mse_loss

        step_fn = nn.value_and_grad(net, _make_mse(net))
        first_loss = 0.0
        last_loss = 0.0
        for step in range(6):
            loss_arr, grads = step_fn(images, targets)
            clipped_grads, norm_arr = optim.clip_grad_norm(grads, max_norm=5.0)
            assert float(norm_arr.item().real) > 0.0
            optimizer.update(net, clipped_grads if isinstance(clipped_grads, dict) else grads)
            cur = float(loss_arr.item().real)
            if step == 0:
                first_loss = cur
            last_loss = cur
        assert last_loss < first_loss


def test_compile_shapeless_nested_autodiff_export_and_tracing_ops(tmp_path: pathlib.Path) -> None:
    """Test `mx.compile` (caching, `shapeless=True`, PyTree outputs, nested AD), AoT `export_function`, and traced ops.

    Args:
        tmp_path: Temporary pytest directory fixture.

    """
    trace_calls: list[int] = []
    closed_const = array(3.0)

    def _traced_fn(*args: array, **kwargs: array) -> PyTree:
        """Function exercising reshape with symbolic batch dim, RoPE, slice, and PyTree dict/tuple output.

        Args:
            *args: Positional input `(B, 4)` tensor and scalar offset.
            **kwargs: Optional keyword `bias` tensor.

        Returns:
            Nested dict/tuple/list `PyTree` output.

        """
        trace_calls.append(1)
        x = args[0]
        off = args[1]
        b_kw = kwargs.get("bias", array(1.0))
        bsz = x.shape[0]
        h = x.reshape(bsz, 1, 4)
        rot = mx_fast.rope(h, dims=4, traditional=True, offset=off)
        flat = rot.reshape(bsz, -1) + b_kw
        mx.eval(flat)
        return {"sum": (flat, [flat * 2.0]), "const": closed_const, "lit": 7, "none": None}

    compiled_shapeless = mx.compile(_traced_fn, shapeless=True)
    out_b2 = compiled_shapeless(mx.ones((2, 4)), array(1), bias=array(0.5))
    out_b5 = compiled_shapeless(mx.ones((5, 4)), array(2), bias=array(0.5))
    assert len(trace_calls) == 1
    assert isinstance(out_b2, dict) and isinstance(out_b5, dict)
    tup2 = out_b2["sum"]
    tup5 = out_b5["sum"]
    assert isinstance(tup2, tuple) and isinstance(tup2[0], array) and tup2[0].shape == (2, 4)
    assert isinstance(tup5, tuple) and isinstance(tup5[0], array) and tup5[0].shape == (5, 4)

    # Nested mx.compile + mx.grad + mx.vjp + mx.jvp + mx.vmap + mx.checkpoint inside mx.compile
    inner_compiled = mx.compile(lambda *a, **kw: a[0] * a[0] + 2.0 * a[0])

    def _outer_ad(*args: array, **kwargs: array) -> array:
        """Exercise reverse-mode `grad`/`vjp`, forward-mode `jvp`, `vmap`, and `checkpoint` inside `mx.compile`.

        Args:
            *args: Input 1-D `array` of shape `(3,)`.
            **kwargs: Unused keyword arguments.

        Returns:
            Combined `array` of shape `(3,)`.

        """
        _ = kwargs
        x = args[0]
        ckpt_sq = mx.checkpoint(lambda *a, **kw: inner_compiled(a[0]))

        def _ckpt_loss(*c_args: array, **c_kw: array) -> array:
            """Compute scalar sum over checkpointed `inner_compiled`.

            Args:
                *c_args: Positional input array.
                **c_kw: Unused keyword arguments.

            Returns:
                Scalar sum `array`.

            """
            _ = c_kw
            c_out = ckpt_sq(c_args[0])
            return mx.sum(c_out) if isinstance(c_out, array) else array(0.0)

        g_x = mx.grad(_ckpt_loss)(x)
        _, vjp_g = mx.vjp(lambda *p: p[0] * 3.0, [x], [mx.ones_like(x)])
        _, jvp_t = mx.jvp(lambda *p: p[0] * 4.0, [x], [mx.ones_like(x)])
        vm = mx.vmap(lambda *a, **kw: a[0] + 1.0)(x)
        if isinstance(g_x, array):
            return g_x + vjp_g[0] + jvp_t[0] + vm
        return x

    outer_compiled = mx.compile(_outer_ad)
    ad_res = outer_compiled(array([1.0, 2.0, 3.0]))
    assert isinstance(ad_res, array)
    # g_x = 2x + 2, vjp = 3, jvp = 4, vm = x + 1 -> 3x + 10 -> [13, 16, 19]
    assert bool(mx.allclose(ad_res, array([13.0, 16.0, 19.0])).item()) is True

    # Non-differentiable integer grad returns zeros_like
    int_v, int_g = mx.value_and_grad(lambda *a, **kw: mx.sum(a[0]))(array([1, 2], dtype=mx.int32))
    assert int_v.item() == 3
    assert isinstance(int_g, array) and int_g.tolist() == [0, 0]
    with pytest.raises(ValueError):
        mx.grad(lambda *a, **kw: a[0])(array([1, 2], dtype=mx.int32))

    # Empty parameter module in nn.value_and_grad
    ident = nn.Identity()

    def _ident_loss(*args: array | nn.Module, **kwargs: array) -> array:
        """Identity module sum loss.

        Args:
            *args: Positional input `array`.
            **kwargs: Unused keyword arguments.

        Returns:
            Scalar sum `array`.

        """
        _ = kwargs
        first = args[0]
        return mx.sum(ident(first)) if isinstance(first, array) else array(0.0)

    id_val, id_grads = nn.value_and_grad(ident, _ident_loss)(array([2.0, 3.0]))
    assert float(id_val.item().real) == 5.0 and id_grads == {}

    # AoT tracing of random.split, array.at, slice, slice_update, put_along_axis, pad, full, copy/deepcopy
    def _traced_array_ops(*args: array, **kwargs: array) -> tuple[array, array]:
        """Exercise traced PRNG split, `.at`, `slice`, `slice_update`, `put_along_axis`, `pad`, and `full`.

        Args:
            *args: `(x_vec, key_arr, idx_arr, start_arr, fill_scalar)`.
            **kwargs: Optional keyword `scale_kw`.

        Returns:
            2-tuple of updated `(vec_out, subkeys)`.

        """
        x_vec, key_arr, idx_arr, start_arr, fill_sc = args[0], args[1], args[2], args[3], args[4]
        kw_sc = kwargs.get("scale_kw", array(1.0))
        cloned_x = copy.deepcopy(x_vec)
        subkeys = mx.random.split(key_arr, num=3)
        at_set = cloned_x.at[0].set(5.0)
        at_dyn = at_set.at[idx_arr].add(2.0)
        slc = mx.slice(at_dyn, start_arr, [0], [2])
        upd = mx.slice_update(at_dyn, slc * 2.0, start_arr, [0])
        put = mx.put_along_axis(upd, idx_arr, array([9.0]), axis=0)
        padded = mx.pad(put, (1, 1), constant_values=fill_sc)
        filled = mx.full((6,), fill_sc)
        return (padded + filled) * kw_sc, subkeys

    fn_file = str(tmp_path / "aot_ops.mlxfn")
    mx.export_function(
        fn_file,
        _traced_array_ops,
        array([1.0, 2.0, 3.0, 4.0]),
        mx.random.key(9),
        array([1], dtype=mx.int32),
        array([1], dtype=mx.int32),
        array(0.5),
        scale_kw=array(2.0),
        unused_kw=array(3.0),
    )
    imported_fn = mx.import_function(fn_file)
    assert not isinstance(imported_fn, tuple)
    imp_vec, imp_keys = imported_fn(
        array([1.0, 2.0, 3.0, 4.0]),
        mx.random.key(9),
        array([1], dtype=mx.int32),
        array([1], dtype=mx.int32),
        array(0.5),
        scale_kw=array(2.0),
        unused_kw=array(3.0),
    )
    assert imp_vec.shape == (6,)
    assert imp_keys.shape == (3, 2)


def test_symbolic_dim_and_nested_array_stack_without_tolist() -> None:
    """Exercise `SymbolicDim`, `shape_tuple`, `_stack_nested_arrays`, `ShapeProtocol`, and `at_mocker` ND paths."""
    sym_b = SymbolicDim("B")
    assert str(sym_b) == "B"
    assert repr(sym_b) == "SymbolicDim('B')"
    assert isinstance(narrow_static_dim(sym_b), Err)
    shp = shape_tuple([sym_b, "T", 4])
    assert isinstance(shp[0], SymbolicDim) and isinstance(shp[1], SymbolicDim) and shp[2] == 4
    with pytest.raises((TypeError, ValueError)):
        shape_tuple([True])

    # Nested sequence containing arrays (both concrete and traced ProxyTensor)
    stacked = array([[array(1.0), array(2.0)], [array(3.0), array(4.0)]])
    assert stacked.shape == (2, 2) and stacked.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    with pytest.raises(ValueError, match="non-uniform length"):
        _ = array([array([1.0, 2.0]), array([3.0])])

    # Backend buffer (ShapeProtocol) coercion with dtype conversion
    raw_f64 = sops.array([1.0, 2.0], dtype=CDType.Float64).data
    assert isinstance(raw_f64, ShapeProtocol)
    coerced = array(raw_f64, dtype=mx.int32)
    assert coerced.dtype == mx.int32 and coerced.tolist() == [1, 2]

    # Symbolic reshape variants inside TracerSession
    with ConfigContext(eager_mode=False), TracerSession("sym_reshape") as sess:
        p1 = array(
            Tensor(
                ProxyTensor("x1", ("B", 4, 2), "float32"), TensorConfig(("B", 4, 2), CDType.Float32)
            ),
            dtype=mx.float32,
        )
        sess.graph.nodes["x1"] = LogicalNode(
            id="x1", op_type="Input", inputs=[], shape_metadata=("B", 4, 2)
        )
        r1 = p1.reshape(p1.shape[0], -1)
        assert isinstance(r1.shape[0], SymbolicDim) and r1.shape[1] == 8
        r2 = r1.reshape(-1, 2, 4)
        assert isinstance(r2.shape[0], SymbolicDim) and r2.shape[1:] == (2, 4)
        sq = p1.reshape(p1.shape[0], 1, 8).squeeze()
        assert isinstance(sq.shape[0], SymbolicDim) and sq.shape[1] == 8

    # Complex / stepped ND `.at` scatter paths (multiply, divide, power, maximum, minimum, subtract, set)
    grid = mx.arange(6, dtype=mx.float32).reshape((2, 3)) + 1.0
    assert grid.at[:, ::2].set(9.0).tolist() == [[9.0, 2.0, 9.0], [9.0, 5.0, 9.0]]
    assert grid.at[:, ::2].subtract(1.0).tolist() == [[0.0, 2.0, 2.0], [3.0, 5.0, 5.0]]
    assert grid.at[:, ::2].multiply(2.0).tolist() == [[2.0, 2.0, 6.0], [8.0, 5.0, 12.0]]
    assert grid.at[:, ::2].divide(2.0).tolist() == [[0.5, 2.0, 1.5], [2.0, 5.0, 3.0]]
    assert grid.at[:, ::2].power(2.0).tolist() == [[1.0, 2.0, 9.0], [16.0, 5.0, 36.0]]
    assert grid.at[:, ::2].maximum(5.0).tolist() == [[5.0, 2.0, 5.0], [5.0, 5.0, 6.0]]
    assert grid.at[:, ::2].minimum(2.0).tolist() == [[1.0, 2.0, 2.0], [2.0, 5.0, 2.0]]
    assert grid.at[1:1].set(9.0).tolist() == grid.tolist()
    with pytest.raises(IndexError):
        _ = grid.at[0, 0, 0].set(1.0)


def test_autodiff_rules_symbolic_branches_and_edge_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover remaining VJP/JVP rules, symbolic indexing/reshape/ops branches, traced 1D/2D/3D convs, and error guards.

    Args:
        monkeypatch: Pytest environment monkeypatch fixture.

    """

    class _ArrayLikeNoShape:
        """Minimal `ArrayProtocol` test stub without `.shape`."""

        dtype: str = "float32"

        def tolist(self) -> Scalar | list[Scalar | NestedSequence]:
            """Return 1-D list representation.

            Returns:
                List of floats.

            """
            return [1.0, 2.0]

    stub = _ArrayLikeNoShape()
    assert isinstance(narrow_compiler_tensor(stub), Ok)
    assert array([stub]).shape == (1, 2)
    assert array_from_pytree_leaf([]).size == 0
    assert isinstance(narrow_static_dim(SymVar("N")), Err)
    with pytest.raises(TypeError, match="value_and_grad"):
        _ = mx_new_ops._narrow_vng_pair(0)
    with pytest.raises(ValueError, match="Cannot convert string"):
        _ = array(["invalid_str"])
    with pytest.raises(ValueError, match="Cannot unwrap"):
        _ = _unwrap_nested_arrays("invalid_str")
    assert mx.pad(array([1.0, 2.0]), 1, constant_values=array(9.0)).tolist() == [
        9.0,
        1.0,
        2.0,
        9.0,
    ]
    assert nn.RoPE(4)(mx.ones((2, 3, 4)), offset=mx.ones((2, 1), dtype=mx.int32)).shape == (
        2,
        3,
        4,
    )

    raw_f32 = sops.array([1.0, 2.0], dtype=CDType.Float32).data
    assert isinstance(raw_f32, ShapeProtocol)
    assert array(raw_f32, dtype=mx.float32).tolist() == [1.0, 2.0]

    m2 = mx.zeros((2, 2))
    m2[0, 1] = 5.0
    m2[array(1), 0] = 3.0
    assert m2.tolist() == [[0.0, 5.0], [3.0, 0.0]]

    # Symbolic indexing, reshape, squeeze, astype, ops, and random_state branches
    with ConfigContext(eager_mode=False), TracerSession("sym_edges") as sess:
        p1 = array(
            Tensor(
                ProxyTensor("sx", ("B", 4, 2), "float32"), TensorConfig(("B", 4, 2), CDType.Float32)
            ),
            dtype=mx.float32,
        )
        assert array(p1).shape[0] == p1.shape[0]
        assert p1.astype(mx.float16).shape[0] == p1.shape[0]
        _ = p1[[0]]
        _ = p1[:, [0]]
        assert p1[..., None].shape[-1] == 1
        assert p1[0].shape == (4, 2)
        detached_t = Tensor(
            ProxyTensor("not_in_graph", (2, 1, 8), "float32"),
            TensorConfig((2, 1, 8), CDType.Float32),
        )
        _ = _restore_getitem_symbolic_dims(p1.shape, slice(None), detached_t)
        assert p1.reshape(SymbolicDim("K", 4), -1).shape[1] == 4
        assert p1.reshape(p1.shape[0], SymbolicDim("T", 2), 4).shape[2] == 4
        _ = p1.at[0].set(1.0)
        _ = mx.mean(array(5.0))
        _ = mx.mean(mx.ones((2, 3)), axis=0)
        _ = mx.mean(p1, axis=0)
        _ = mx.var(p1, axis=0, ddof=0)
        _ = mx.var(p1, axis=0, ddof=1)
        assert isinstance(mx.expand_dims(p1, axis=1).shape[0], SymbolicDim)
        assert isinstance(mx.transpose(p1, axes=(0, 2, 1)).shape[0], SymbolicDim)
        assert isinstance(mx.zeros_like(p1).shape[0], SymbolicDim)
        assert isinstance(
            mx.put_along_axis(
                p1, mx.zeros((2, 1, 2), dtype=mx.int32), mx.ones((2, 1, 2)), axis=1
            ).shape[0],
            SymbolicDim,
        )
        _ = mx.random.uniform(shape=(2,))
        _ = sess

    # Detached ProxyTensor reshape/squeeze outside active_graph
    p_det = array(
        Tensor(
            ProxyTensor("det", ("B", 1, 4), "float32"), TensorConfig(("B", 1, 4), CDType.Float32)
        ),
        dtype=mx.float32,
    )
    with monkeypatch.context() as mp:
        mp.setenv("SWITCHEROO_EAGER_MODE", "0")
        with ConfigContext(eager_mode=False):
            assert p_det.reshape(p_det.shape[0], 4).shape[1] == 4
            assert p_det.squeeze(axis=1).shape[1] == 4

    # Reduction axis canonicalization (axis=None and tuple axis) in ZERO_MLX_DIALECT_CONTRACT
    class _MaxAxesMod(nn.Module):
        """Module exercising full and multi-axis `mx.max` canonicalization."""

        def __call__(self, x: array) -> array:
            """Reduce `x` with `axis=None` and `axis=(0, 1)`.

            Args:
                x: Input 2-D `array`.

            Returns:
                Scalar sum of reductions.

            """
            return mx.max(x) + mx.sum(mx.max(x, axis=(0, 1), keepdims=True))

    assert isinstance(
        trace_functionalized_module_to_proven_graph(
            ZERO_MLX_DIALECT_CONTRACT,
            _MaxAxesMod(),
            [TensorSpec(dtype=IrDType.float32, shape=TensorShape((2, 3)))],
            name="MaxAxesMod",
        ),
        Ok,
    )

    # Eager ops edge branches (`full` 0-D array, `slice`/`slice_update` 0-D & rank-padded, `fast.rope` 1-D, `RoPE` 4-D 1-D offset)
    assert mx.full((2,), array(3.0)).tolist() == [3.0, 3.0]
    assert mx.full((2,), array(1.0 + 2.0j)).shape == (2,)
    assert mx.slice(array(3.0), [0], [], []).item() == 3.0
    assert mx.slice_update(array(3.0), array(4.0), [0], []).item() == 4.0
    assert mx.slice_update(mx.zeros((2, 2)), array([7.0]), [0, 0], [0, 1]).shape == (2, 2)
    assert mx_fast.rope(array([1.0, 2.0]), dims=2).tolist() == [1.0, 2.0]
    assert nn.RoPE(4)(mx.ones((2, 2, 3, 4)), offset=array([1, 2])).shape == (2, 2, 3, 4)

    # Traced conv1d, grouped conv2d, and conv3d (batched and unbatched)
    c1_w = mx.ones((2, 2, 2))
    c2_wg = mx.ones((4, 2, 2, 2))
    c3_w = mx.ones((2, 2, 2, 2, 1))
    conv_compiled = mx.compile(
        lambda *a, **kw: (
            mx.conv1d(a[0], c1_w),
            mx.conv1d(a[0][0], c1_w),
            mx.conv2d(a[1], c2_wg, groups=2),
            mx.conv2d(a[1][0], c2_wg, groups=2),
            mx.conv3d(a[2], c3_w),
            mx.conv3d(a[2][0], c3_w),
        )
    )
    c_outs = conv_compiled(mx.ones((1, 4, 2)), mx.ones((1, 3, 3, 4)), mx.ones((1, 3, 3, 3, 1)))
    assert isinstance(c_outs, tuple) and len(c_outs) == 6

    # Vector matmul VJPs (1D@1D, 1D@2D, 2D@1D), size-1 broadcast VJP, rsqrt/stack/max/take_along_axis VJPs
    v1 = array([2.0, 3.0])
    m23 = mx.ones((2, 3))
    assert isinstance(mx.grad(lambda *a, **kw: a[0] @ a[1])(v1, v1), array)
    assert isinstance(mx.grad(lambda *a, **kw: mx.sum(a[0] @ a[1]), argnums=(0, 1))(v1, m23), tuple)
    assert isinstance(
        mx.grad(lambda *a, **kw: mx.sum(a[0] @ a[1]), argnums=(0, 1))(m23.T, v1), tuple
    )
    assert isinstance(
        mx.grad(lambda *a, **kw: mx.sum(a[0] + a[1]), argnums=1)(mx.ones((2, 3)), mx.ones((1, 3))),
        array,
    )
    assert isinstance(mx.grad(lambda *a, **kw: mx.sum(mx.rsqrt(a[0])))(array([1.0, 4.0])), array)
    assert isinstance(
        mx.grad(lambda *a, **kw: mx.sum(mx.stack([a[0], a[0] * 2.0])))(array([1.0, 2.0])), array
    )
    assert isinstance(
        mx.grad(lambda *a, **kw: mx.max(a[0]))(array([[1.0, 4.0], [2.0, 3.0]])), array
    )
    assert isinstance(
        mx.grad(lambda *a, **kw: mx.sum(mx.max(a[0], axis=(0, 1))))(mx.ones((2, 2, 2))), array
    )
    assert isinstance(
        mx.grad(lambda *a, **kw: mx.sum(mx.min(a[0], axis=0)))(mx.ones((2, 2))), array
    )
    assert isinstance(
        mx.grad(
            lambda *a, **kw: mx.sum(
                mx.take_along_axis(a[0], array([[0], [1]], dtype=mx.int32), axis=1)
            )
        )(array([[1.0, 2.0], [3.0, 4.0]])),
        array,
    )

    # Traced forward-mode JVP rules (Permute, Cast, Concatenate) & multi-output VJP/JVP in eager and compile
    def _jvp_multi(*p: array) -> list[array]:
        """Two-output function exercising `Permute`, `Cast`, and `Concatenate` JVP rules.

        Args:
            *p: Single 2-D `(2, 2)` primal `array`.

        Returns:
            List of two output `array`s.

        """
        t_cast = p[0].transpose((1, 0)).astype(mx.float16).astype(mx.float32)
        cat = mx.concatenate([t_cast, p[0]], axis=0)
        return [cat, p[0] * 2.0]

    x22 = array([[1.0, 2.0], [3.0, 4.0]])
    e_vo, e_vg = mx.vjp(lambda *p: p[0] * 2.0, [x22], [mx.ones_like(x22)])
    assert len(e_vo) == 1 and len(e_vg) == 1
    e_jo, e_jt = mx.jvp(_jvp_multi, [x22], [mx.ones_like(x22)])
    assert len(e_jo) == 2 and len(e_jt) == 2

    traced_multi_ad = mx.compile(
        lambda *a, **kw: (
            mx.vjp(_jvp_multi, [a[0]], [mx.ones((4, 2)), mx.ones((2, 2))])[1][0]
            + mx.jvp(_jvp_multi, [a[0]], [mx.ones_like(a[0])])[1][1]
        )
    )
    assert isinstance(traced_multi_ad(x22), array)

    # vmap edge cases (in_axes=None, out_axes=None, mismatched sizes), compile flags, checkpoint PyTree, CustomFunction error
    assert mx.vmap(lambda *a, **kw: a[0] * 2.0, in_axes=None)(array([1.0, 2.0])).tolist() == [
        2.0,
        4.0,
    ]
    assert mx.vmap(lambda *a, **kw: a[0] * 2.0, out_axes=None)(mx.ones((3, 2))).shape == (2,)
    with pytest.raises(ValueError, match="mismatched"):
        mx.vmap(lambda *a, **kw: a[0] + a[1])(mx.ones((2, 2)), mx.ones((3, 2)))

    mx.disable_compile()
    try:
        out_disabled = mx.compile(lambda *a, **kw: a[0] + 1.0)(array([1.0]))
        assert isinstance(out_disabled, array) and out_disabled.tolist() == [2.0]
    finally:
        mx.enable_compile()
    assert mx.compile(lambda *a, **kw: "str_const")(array([1.0])) == 0
    with pytest.raises(ValueError, match="scalar-valued"):
        mx.compile(lambda *a, **kw: mx.grad(lambda *x, **k: x[0])(a[0]))(array([1.0, 2.0]))

    ckpt_dict = mx.checkpoint(lambda *a, **kw: {"out": a[0]})
    assert isinstance(ckpt_dict(array([3.0])), dict)

    cf = mx.custom_function(lambda *a, **kw: a[0])
    cf.vjp(lambda *a, **kw: a[0])
    with pytest.raises(ValueError, match="scalar-valued"):
        mx.grad(cf)(array([1.0, 2.0]))

    # Low-level helper edge branches in new_ops & export
    active_be = get_active_backend()
    raw_base = sops.zeros((2, 2), dtype=CDType.Float32).data
    raw_idx = sops.array([[0], [1]], dtype=CDType.Int32).data
    raw_upd = sops.array([[5.0], [6.0]], dtype=CDType.Float32).data
    _ = active_be.execute_op(
        "ScatterElements", raw_base, raw_idx, raw_upd, axis=1, reduction="none"
    )
    _ = active_be.execute_op(
        "ScatterElements",
        raw_base,
        sops.array([1], dtype=CDType.Int32).data,
        sops.array([[9.0, 8.0]], dtype=CDType.Float32).data,
        axis=0,
        reduction="none",
    )
    _ = active_be.execute_op("Squeeze", sops.zeros((1, 2), dtype=CDType.Float32).data, axis=None)

    assert mx_new_ops._primal_leaf_to_array(2.5, mx.float32, "sc").item() == 2.5
    with pytest.raises(TypeError):
        mx_new_ops._primal_leaf_to_array("bad", mx.float32, "sc")
    assert mx_new_ops._align_tangent_to_template(mx.ones((2, 3)), mx.ones((1, 3))).shape == (1, 3)
    assert mx_new_ops._align_tangent_to_template(mx.ones((2, 3)), mx.ones((3,))).shape == (3,)
    assert mx_new_ops._align_tangent_to_template(mx.ones((2, 3, 2)), mx.ones((3, 1))).shape == (
        3,
        1,
    )
    assert mx_new_ops._align_tangent_to_template(mx.ones((2, 3)), mx.ones((3, 2))).shape == (3, 2)
    assert mx_new_ops._align_tangent_to_template(mx.ones((3,)), mx.ones((1, 3))).shape == (1, 3)

    g_aux = LogicalGraph(name="aux")
    assert mx_new_ops._extract_int_dims_from_meta(g_aux, "missing") == ()
    g_aux.nodes["sym_n"] = LogicalNode(id="sym_n", op_type="Input", shape_metadata=("B", 2))
    assert mx_new_ops._extract_int_dims_from_meta(g_aux, "sym_n") == ()
    s_node = LogicalNode(id="sn", op_type="Sum", inputs=["sym_n"], attributes={"axis": "bad"})
    assert mx_new_ops._sum_vjp_rule(g_aux, s_node, "sym_n") == ("sym_n",)
    g_aux.nodes["c_n"] = LogicalNode(id="c_n", op_type="Input", shape_metadata=(2, 2))
    s_node2 = LogicalNode(id="sn2", op_type="Sum", inputs=["c_n"], attributes={"axis": "bad"})
    assert len(mx_new_ops._sum_vjp_rule(g_aux, s_node2, "c_n")) == 1
    s_node3 = LogicalNode(
        id="sn3", op_type="Sum", inputs=["c_n"], attributes={"axis": [0, 1], "keepdims": True}
    )
    assert len(mx_new_ops._sum_vjp_rule(g_aux, s_node3, "c_n")) == 1
    s_node4 = LogicalNode(id="sn4", op_type="Sum", inputs=["c_n"], attributes={"axis": 0})
    assert len(mx_new_ops._sum_vjp_rule(g_aux, s_node4, "c_n")) == 1
    m_node = LogicalNode(id="mn", op_type="ReduceMax", inputs=["c_n"], attributes={"axis": "bad"})
    assert len(mx_new_ops._reduce_extrema_vjp_rule(g_aux, m_node, "c_n")) == 1
    m_node_i = LogicalNode(id="mn_i", op_type="ReduceMax", inputs=["c_n"], attributes={"axis": 0})
    assert len(mx_new_ops._reduce_extrema_vjp_rule(g_aux, m_node_i, "c_n")) == 1
    m_node2 = LogicalNode(
        id="mn2", op_type="ReduceMin", inputs=["c_n"], attributes={"axis": [0], "keepdims": True}
    )
    assert len(mx_new_ops._reduce_extrema_vjp_rule(g_aux, m_node2, "c_n")) == 1
    m_node3 = LogicalNode(id="mn3", op_type="ReduceMax", inputs=["c_n"], attributes={})
    assert len(mx_new_ops._reduce_extrema_vjp_rule(g_aux, m_node3, "c_n")) == 1
    d_node = LogicalNode(id="dn", op_type="BitwiseAnd", inputs=["c_n", "c_n"])
    assert mx_new_ops._discrete_zero_vjp_rule(g_aux, d_node, "c_n") == (
        UnconnectedGradients.ZERO,
        UnconnectedGradients.ZERO,
    )
    _ = mx_new_ops._ensure_outer_node_id(array([1.0]), g_aux, "eag")

    with pytest.raises(ValueError, match="ad_err"):
        mx_new_ops._unwrap_proven_ad(
            Err(AutodiffFault(mode="vjp", op_type=None, node_id=None, reason="ad_err"))
        )

    cyc = LogicalGraph(
        name="cyc",
        nodes={
            "a": LogicalNode(id="a", op_type="Neg", inputs=["b"]),
            "b": LogicalNode(id="b", op_type="Neg", inputs=["a"]),
        },
        edges=[LogicalEdge(source="a", target="b"), LogicalEdge(source="b", target="a")],
        outputs=["b"],
    )
    with pytest.raises(RuntimeError):
        mx_new_ops._prove_dag_or_raise(cyc, "mx.compile")
    bad_rec = TracedFunctionRecord(
        input_shapes=(),
        kwarg_shapes={},
        graph=cyc,
        out_specs=(TracedNodeOutputSpec(node_id="b", dtype=mx.float32),),
        eager_outputs=(),
    )
    with pytest.raises(RuntimeError):
        _evaluate_trace_record(bad_rec, (), {})


def test_vjp_registry_import_hygiene_binary_max_min_and_matmul_1d() -> None:
    """Verify import-time `_VJP_REGISTRY` hygiene, binary ONNX `Max`/`Min`, `_mlx_autodiff_scope`, and 1-D `@`."""
    sub_code = (
        "import importlib.util\n"
        "import ml_switcheroo_compiler.transforms.autodiff_rules\n"
        "from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import _VJP_REGISTRY\n"
        "from ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry import _JVP_REGISTRY\n"
        "from ml_switcheroo_compiler.transforms.autodiff import grad_proven\n"
        "from ml_switcheroo_compiler.backends.registry import get_active_backend\n"
        "import ml_switcheroo_compiler.ops as sops\n"
        "from ml_switcheroo_compiler.core.dtype import DType as CDType\n"
        "from ml_switcheroo_ir import LogicalEdge, LogicalGraph, LogicalNode, Ok\n"
        "before_vjp = dict(_VJP_REGISTRY)\n"
        "before_jvp = dict(_JVP_REGISTRY)\n"
        "if importlib.util.find_spec('zero_flax') is not None:\n"
        "    import zero_flax\n"
        "import zero_mlx as zmx\n"
        "if importlib.util.find_spec('zero_flax') is not None:\n"
        "    import importlib\n"
        "    importlib.reload(zero_flax)\n"
        "assert dict(_VJP_REGISTRY) == before_vjp\n"
        "assert dict(_JVP_REGISTRY) == before_jvp\n"
        "assert 'ReduceMax' not in _VJP_REGISTRY and 'Sum' not in _VJP_REGISTRY\n"
        "be = get_active_backend()\n"
        "a = sops.array([1.0, 5.0, 2.0], dtype=CDType.Float32).data\n"
        "b = sops.array([3.0, 2.0, 4.0], dtype=CDType.Float32).data\n"
        "c = sops.array([0.0, 6.0, 1.0], dtype=CDType.Float32).data\n"
        "assert list(be.execute_op('Max', a, b)) == [3.0, 5.0, 4.0]\n"
        "assert list(be.execute_op('Max', a, b, c)) == [3.0, 6.0, 4.0]\n"
        "assert list(be.execute_op('Min', a, b)) == [1.0, 2.0, 2.0]\n"
        "assert list(be.execute_op('Min', a, b, c)) == [0.0, 2.0, 1.0]\n"
        "g = LogicalGraph(\n"
        "    name='bin_max',\n"
        "    inputs=['x', 'y'],\n"
        "    nodes={\n"
        "        'x': LogicalNode(id='x', op_type='Input', shape_metadata=(2,)),\n"
        "        'y': LogicalNode(id='y', op_type='Input', shape_metadata=(2,)),\n"
        "        'm': LogicalNode(id='m', op_type='Max', inputs=['x', 'y'], shape_metadata=(2,)),\n"
        "        'l': LogicalNode(id='l', op_type='ReduceSum', inputs=['m'], shape_metadata=()),\n"
        "    },\n"
        "    edges=[\n"
        "        LogicalEdge(source='x', target='m', target_idx=0),\n"
        "        LogicalEdge(source='y', target='m', target_idx=1),\n"
        "        LogicalEdge(source='m', target='l', target_idx=0),\n"
        "    ],\n"
        "    outputs=['l'],\n"
        ")\n"
        "assert isinstance(grad_proven(g, ['x', 'y'], 'l'), Ok)\n"
        "gx = zmx.grad(lambda *p: zmx.max(p[0]))(zmx.array([1.0, 4.0, 2.0]))\n"
        "assert isinstance(gx, zmx.array) and gx.tolist() == [0.0, 1.0, 0.0]\n"
        "assert set(zmx.new_ops._MLX_CUSTOM_VJPS).isdisjoint(_VJP_REGISTRY)\n"
    )
    env = dict(os.environ)
    src_path = str(pathlib.Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = (
        f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if "PYTHONPATH" in env else src_path
    )
    proc = subprocess.run(
        [sys.executable, "-c", sub_code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess VJP hygiene failed:\n{proc.stderr}"

    # Verify _mlx_autodiff_scope restores pre-existing custom rule and witness entries
    def _dummy_vjp(
        graph: LogicalGraph,
        node: LogicalNode,
        cot: str,
        /,
    ) -> tuple[str | UnconnectedGradients, ...]:
        """Return upstream cotangent unchanged for scope restoration test.

        Args:
            graph: Reverse-mode `LogicalGraph`.
            node: Target `LogicalNode`.
            cot: Upstream cotangent node ID.

        Returns:
            1-tuple `(cot,)`.

        """
        _ = (graph, node)
        return (cot,)

    def _dummy_jvp(
        graph: LogicalGraph,
        node: LogicalNode,
        tangents: Sequence[str] | str,
        /,
    ) -> str:
        """Return first tangent ID unchanged for JVP scope restoration test.

        Args:
            graph: Forward-mode `LogicalGraph`.
            node: Target `LogicalNode`.
            tangents: Incoming tangent ID(s).

        Returns:
            First tangent ID string.

        """
        _ = (graph, node)
        return tangents if isinstance(tangents, str) else str(tangents[0])

    dummy_witness = DifferentiableOpDictionary(
        op_name="Sum",
        primal_fn=lambda xs: (xs[0],),
        jvp_fn=lambda xs, ts: (ts[0],),
        vjp_fn=lambda xs, cs: (cs[0],),
        jvp_rule=None,
        vjp_rule=_dummy_vjp,
    )
    _VJP_REGISTRY["Sum"] = _dummy_vjp
    _JVP_REGISTRY["Cast"] = _dummy_jvp
    _DIFFERENTIABLE_OP_WITNESSES["Sum"] = dummy_witness
    try:
        with mx_new_ops._mlx_autodiff_scope():
            assert _VJP_REGISTRY["Sum"] is mx_new_ops._sum_vjp_rule
            assert _JVP_REGISTRY["Cast"] is mx_new_ops._linear_unary_jvp_rule
        assert _VJP_REGISTRY["Sum"] is _dummy_vjp
        assert _JVP_REGISTRY["Cast"] is _dummy_jvp
        assert _DIFFERENTIABLE_OP_WITNESSES["Sum"] is dummy_witness
    finally:
        _VJP_REGISTRY.pop("Sum", None)
        _JVP_REGISTRY.pop("Cast", None)
        _DIFFERENTIABLE_OP_WITNESSES.pop("Sum", None)
    assert isinstance(
        mx_new_ops._linear_unary_jvp_rule(
            LogicalGraph(name="j1"), LogicalNode(id="c1", op_type="Cast", inputs=["x"]), "tx"
        ),
        str,
    )
    assert isinstance(
        mx_new_ops._concat_jvp_rule(
            LogicalGraph(name="j2"), LogicalNode(id="cat1", op_type="Concat", inputs=["x"]), "tx"
        ),
        str,
    )

    assert mx_new_ops._is_eager_reduce_axis_arg(0) is True
    assert mx_new_ops._is_eager_reduce_axis_arg(True) is False
    assert mx_new_ops._is_eager_reduce_axis_arg((0, 1)) is True
    assert mx_new_ops._is_eager_reduce_axis_arg((0, True)) is False
    assert mx_new_ops._is_eager_reduce_axis_arg("axis") is False

    active_be = get_active_backend()
    v1 = sops.array([[1.0, 4.0], [3.0, 2.0]], dtype=CDType.Float32).data
    rmax_all = active_be.execute_op("ReduceMax", v1)
    rmin_all = active_be.execute_op("ReduceMin", v1)
    rmax_ax0 = active_be.execute_op("ReduceMax", v1, 0)
    rmin_ax1 = active_be.execute_op("ReduceMin", v1, 1)
    assert isinstance(rmax_all, ShapeProtocol) and array(rmax_all).item() == 4.0
    assert isinstance(rmin_all, ShapeProtocol) and array(rmin_all).item() == 1.0
    assert isinstance(rmax_ax0, ShapeProtocol) and array(rmax_ax0).tolist() == [3.0, 4.0]
    assert isinstance(rmin_ax1, ShapeProtocol) and array(rmin_ax1).tolist() == [1.0, 2.0]
    assert active_be.execute_op("Max", 2.0, 5.0) == 5.0
    assert active_be.execute_op("Max", 2.0, 5.0, 7.0) == 7.0
    assert active_be.execute_op("Min", 2.0, 5.0) == 2.0
    assert active_be.execute_op("Min", 2.0, 5.0, 1.0) == 1.0

    # 1-D @ 1-D, 1-D @ 2-D, 2-D @ 1-D matmul and reverse-mode autodiff
    vec_a = array([1.0, 2.0, 3.0])
    vec_b = array([4.0, 5.0, 6.0])
    mat_m = array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    assert float((vec_a @ vec_b).item().real) == 32.0
    assert (vec_a @ mat_m).tolist() == [22.0, 28.0]
    assert (mat_m.T @ vec_a).tolist() == [22.0, 28.0]
    g_dot = mx.grad(lambda *p, **kw: p[0] @ vec_b)(vec_a)
    g_vm = mx.grad(lambda *p, **kw: mx.sum(p[0] @ mat_m))(vec_a)
    g_mv = mx.grad(lambda *p, **kw: mx.sum(mat_m.T @ p[0]))(vec_a)
    assert isinstance(g_dot, array) and g_dot.tolist() == [4.0, 5.0, 6.0]
    assert isinstance(g_vm, array) and g_vm.tolist() == [3.0, 7.0, 11.0]
    assert isinstance(g_mv, array) and g_mv.tolist() == [3.0, 7.0, 11.0]

    # Exercise traced last-axis tree reduction helper branches (scalar, non-last axis, odd width=7, width=1, >256, symbolic)
    import zero_mlx.ops as mx_ops

    assert mx_ops._resolve_traced_last_axis_width(array(1.0), -1) is None
    assert mx_ops._resolve_traced_last_axis_width(mx.ones((2, 3)), 0) is None
    assert mx_ops._resolve_traced_last_axis_width(mx.ones((2, 3)), (0,)) is None
    assert mx_ops._resolve_traced_last_axis_width(mx.ones((2, 3)), None) is None
    assert mx_ops._resolve_traced_last_axis_width(mx.ones((2, 300)), -1) is None
    sym_tail = array(
        Tensor(ProxyTensor("st", (2, "D"), "float32"), TensorConfig((2, "D"), CDType.Float32)),
        dtype=mx.float32,
    )
    assert mx_ops._resolve_traced_last_axis_width(sym_tail, -1) is None
    assert mx_ops._traced_last_axis_tree_reduce(array([[5.0]]), 1, use_max=True).tolist() == [[5.0]]
    odd7 = array([[1.0, 7.0, 2.0, 6.0, 3.0, 5.0, 4.0]])
    assert mx_ops._traced_last_axis_tree_reduce(odd7, 7, use_max=True).tolist() == [[7.0]]
    assert mx_ops._traced_last_axis_tree_reduce(odd7, 7, use_max=False).tolist() == [[28.0]]
    comp_sm_ax0 = mx.compile(lambda *a, **kw: mx.softmax(a[0], axis=0))(
        array([[1.0, 2.0], [1.0, 2.0]])
    )
    assert isinstance(comp_sm_ax0, array) and bool(
        mx.allclose(comp_sm_ax0, array([[0.5, 0.5], [0.5, 0.5]])).item()
    )
    comp_mean_nk = mx.compile(lambda *a, **kw: mx.mean(a[0], axis=-1, keepdims=False))(
        array([[2.0, 4.0]])
    )
    assert isinstance(comp_mean_nk, array) and comp_mean_nk.tolist() == [3.0]
    # Single-batch 3-D @ 3-D traced matmul (batch_count == 1) and large batch (> 32) fallback
    comp_mm1 = mx.compile(lambda *a, **kw: a[0] @ a[1])(mx.ones((1, 2, 3)), mx.ones((1, 3, 2)))
    assert isinstance(comp_mm1, array) and comp_mm1.shape == (1, 2, 2)
    comp_mm33 = mx.compile(lambda *a, **kw: a[0] @ a[1])(mx.ones((33, 1, 1)), mx.ones((33, 1, 1)))
    assert isinstance(comp_mm33, array) and comp_mm33.shape == (33, 1, 1)


def test_eval_batchnorm_zero_centered_rmsnorm_buffer_rope_mha_and_gqa() -> None:
    """Test eval-mode `BatchNorm`, `RMSNorm(zero_centered=True)`, buffer-backed `RoPE`, `MultiHeadAttention`, and `GroupedQueryAttention`."""
    bn = nn.BatchNorm(4)
    _ = bn(mx.ones((2, 4)))
    bn.eval()
    bn_traced = trace_functionalized_module_to_proven_graph(
        ZERO_MLX_DIALECT_CONTRACT,
        bn,
        (TensorSpec(shape=(2, 4), dtype=IrDType.float32),),
    )
    assert isinstance(bn_traced, Ok)
    bn_ops = {n.op_type for n in bn_traced.value.ordered_nodes}
    assert bn_ops.isdisjoint({"ReduceSum", "ReduceMean", "Sum", "Mean"})

    bn_notrack = nn.BatchNorm(4, track_running_stats=False)
    bn_notrack.eval()
    assert bn_notrack(array([[1.0, 2.0, 3.0, 4.0], [3.0, 4.0, 5.0, 6.0]])).shape == (2, 4)

    rms_zc = nn.RMSNorm(4, eps=1e-6, zero_centered=True)
    assert rms_zc.weight.tolist() == [0.0, 0.0, 0.0, 0.0]
    assert rms_zc(array([1.0, 1.0, 1.0, 1.0])).shape == (4,)
    assert bool(mx.allclose(rms_zc(mx.ones((1, 2, 4))), mx.ones((1, 2, 4)), atol=1e-4).item())

    # RoPE buffer precomputation, zero list Constant nodes, and fallback branches
    rope = nn.RoPE(4, traditional=True, base=10000.0, max_seq_len=8)
    rope_traced = trace_functionalized_module_to_proven_graph(
        ZERO_MLX_DIALECT_CONTRACT,
        rope,
        (TensorSpec(shape=(1, 2, 3, 4), dtype=IrDType.float32),),
    )
    assert isinstance(rope_traced, Ok)
    list_consts = [
        n
        for n in rope_traced.value.ordered_nodes
        if n.op_type == "Constant" and isinstance(n.attributes.get("value"), (list, tuple))
    ]
    assert list_consts == []
    assert rope(mx.ones((1, 2, 3, 4)), offset=10).shape == (1, 2, 3, 4)
    rope_no_cache = nn.RoPE(4, max_seq_len=0)
    assert rope_no_cache(mx.ones((1, 3, 4))).shape == (1, 3, 4)
    rope_freqs = nn.RoPE(4, freqs=array([1.0, 2.0]), max_seq_len=4)
    assert rope_freqs(mx.ones((1, 2, 4))).shape == (1, 2, 4)
    assert rope_freqs(mx.ones((1, 2, 4)), offset=5).shape == (1, 2, 4)

    # MultiHeadAttention strict Linear typing, validation errors, and GQA/QK-norm/RoPE/is_causal options
    with pytest.raises(ValueError, match="num_heads"):
        nn.MultiHeadAttention(dims=8, num_heads=0)
    with pytest.raises(ValueError, match="divisible by num_heads"):
        nn.MultiHeadAttention(dims=10, num_heads=4)
    with pytest.raises(ValueError, match="value_dims"):
        nn.MultiHeadAttention(dims=8, num_heads=4, num_kv_heads=2, value_dims=3)

    mha = nn.MultiHeadAttention(
        dims=8,
        num_heads=4,
        value_dims=4,
        num_kv_heads=2,
        head_dim=2,
        use_qk_norm=True,
        rope_theta=10000.0,
        max_seq_len=4,
        is_causal=True,
    )
    assert isinstance(mha.query_proj, nn.Linear)
    assert isinstance(mha.key_proj, nn.Linear)
    assert isinstance(mha.value_proj, nn.Linear)
    assert isinstance(mha.out_proj, nn.Linear)
    x_mha = mx.ones((1, 3, 8))
    assert mha(x_mha, x_mha, x_mha).shape == (1, 3, 8)
    assert mha(x_mha, x_mha, x_mha, mask=mx.zeros((1, 1, 3, 3))).shape == (1, 3, 8)
    assert mha(mx.ones((1, 5, 8)), mx.ones((1, 5, 8)), mx.ones((1, 5, 8))).shape == (1, 5, 8)
    mha_nocache = nn.MultiHeadAttention(dims=4, num_heads=2, max_seq_len=0, is_causal=True)
    assert mha_nocache(mx.ones((1, 2, 4)), mx.ones((1, 2, 4)), mx.ones((1, 2, 4))).shape == (
        1,
        2,
        4,
    )

    # GroupedQueryAttention validation, property aliases, masks, and cross-attention
    with pytest.raises(ValueError, match="num_heads"):
        nn.GroupedQueryAttention(dims=8, num_heads=4, num_kv_heads=3)
    with pytest.raises(ValueError, match="divisible by num_heads"):
        nn.GroupedQueryAttention(dims=10, num_heads=4)

    gqa_plain = nn.GroupedQueryAttention(
        dims=8,
        num_heads=2,
        bias=True,
        use_qk_norm=False,
        rope_theta=None,
        max_seq_len=0,
        is_causal=False,
    )
    gqa_plain.q_proj = gqa_plain.q_proj
    gqa_plain.k_proj = gqa_plain.k_proj
    gqa_plain.v_proj = gqa_plain.v_proj
    gqa_plain.o_proj = gqa_plain.o_proj
    assert gqa_plain(
        mx.ones((1, 3, 8)), keys=mx.ones((1, 3, 8)), values=mx.ones((1, 3, 8))
    ).shape == (
        1,
        3,
        8,
    )
    gqa_causal = nn.GroupedQueryAttention(
        dims=8,
        num_heads=4,
        num_kv_heads=2,
        head_dim=2,
        use_qk_norm=True,
        rope_theta=10000.0,
        max_seq_len=4,
        is_causal=True,
    )
    assert gqa_causal(mx.ones((1, 3, 8)), mask=mx.zeros((1, 1, 3, 3))).shape == (1, 3, 8)
    assert gqa_causal(mx.ones((1, 3, 8)), offset=3).shape == (1, 3, 8)


def test_hydrate_mlx_module_from_archive_and_canonicalize_graph_branches() -> None:
    """Verify `hydrate_mlx_module_from_archive` (`Ok` + all `Err` branches) and `_canonicalize_traced_graph_nodes`."""

    class HydrateTarget(nn.Module):
        """Composite module exercising linear, conv, batchnorm buffers, GQA aliases, and list/tuple/dict leaves."""

        def __init__(self) -> None:
            """Initialize `HydrateTarget`."""
            super().__init__()
            self.conv = nn.Conv2d(2, 3, kernel_size=2, bias=True)
            self.bn = nn.BatchNorm(3)
            self.fc = nn.Linear(3, 2, bias=True)
            self.attn = nn.GroupedQueryAttention(dims=4, num_heads=2, max_seq_len=2, is_causal=True)
            self.seq_list = [array([0.0, 0.0])]
            self.seq_tuple = (array([0.0, 0.0]),)
            self.map_leaf = {" nested ": {"v": array([0.0, 0.0])}}

    mod = HydrateTarget()
    archive = FrozenTensorArchive.from_dict(
        {
            "conv_w_hwio": tuple(float(i) for i in range(2 * 2 * 2 * 3)),
            "conv_b": (0.1, 0.2, 0.3),
            "bn_rm": (1.0, 2.0, 3.0),
            "fc_w_in_out": (1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
            "attn_qw": tuple(0.25 for _ in range(16)),
            "vec2": (7.0, 8.0),
        }
    )
    ok_res = hydrate_mlx_module_from_archive(
        mod,
        archive,
        {
            "conv.weight": "conv_w_hwio",
            "conv_b": "conv.bias",
            "bn.running_mean": "bn_rm",
            "fc.weight": "fc_w_in_out",
            "attn.q_proj.weight": "attn_qw",
            "seq_list.0": "vec2",
            "seq_tuple.0": "vec2",
            "map_leaf. nested .v": "vec2",
        },
        transpose_linear=("fc.weight",),
        permute_conv_hwio_to_ohwi=("conv.weight",),
    )
    assert isinstance(ok_res, Ok)
    assert mod.fc.weight.tolist() == [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
    assert mod.bn.running_mean is not None and mod.bn.running_mean.tolist() == [1.0, 2.0, 3.0]
    assert mod.seq_list[0].tolist() == [7.0, 8.0]
    assert mod.seq_tuple[0].tolist() == [7.0, 8.0]
    leaf_res = _assign_container_path_leaf(array([1.0]), ("ignored",), array([9.0]))
    assert isinstance(leaf_res, array) and leaf_res.tolist() == [9.0]

    assert isinstance(
        hydrate_mlx_module_from_archive(mod, archive, {"nonexistent.path": "vec2"}),
        Err,
    )
    assert isinstance(
        hydrate_mlx_module_from_archive(mod, archive, {"fc.bias": "missing_key"}),
        Err,
    )
    assert isinstance(
        hydrate_mlx_module_from_archive(mod, archive, {"fc.weight": "vec2"}),
        Err,
    )
    assert isinstance(
        hydrate_mlx_module_from_archive(
            mod, archive, {"fc.bias": "vec2"}, transpose_linear=("fc.bias",)
        ),
        Err,
    )
    assert isinstance(
        hydrate_mlx_module_from_archive(
            mod, archive, {"fc.bias": "vec2"}, permute_conv_hwio_to_ohwi=("fc.bias",)
        ),
        Err,
    )

    # Exercise _resolve_node_alias, _infer_constant_onnx_dtype_code, and _canonicalize_traced_graph_nodes branches
    assert _resolve_node_alias("a:0", {"a": "b", "b": "c:1"}) == "c:1"
    assert _infer_constant_onnx_dtype_code([]) is None
    assert _infer_constant_onnx_dtype_code([True]) == 9
    assert _infer_constant_onnx_dtype_code([[3]]) == 6
    assert _infer_constant_onnx_dtype_code("txt") is None

    from zero_mlx._contracts import (
        _extract_container_registered_buffers,
        _extract_registered_buffers,
    )
    import zero_mlx.ops as mx_ops

    class NestedBufContainers(nn.Module):
        """Module holding nested list and dict containers of buffer-bearing `RoPE` submodules."""

        def __init__(self) -> None:
            """Initialize `NestedBufContainers`."""
            super().__init__()
            self.seq_nested = [[nn.RoPE(4, max_seq_len=2)]]
            self.map_nested = {
                "direct": nn.RoPE(4, max_seq_len=2),
                "inner": {"deep": nn.RoPE(4, max_seq_len=2)},
                "empty": nn.RoPE(4, max_seq_len=0),
            }

    nbc = NestedBufContainers()
    reg_bufs = _extract_registered_buffers(nbc)
    assert "seq_nested" in reg_bufs and "map_nested" in reg_bufs
    assert _extract_container_registered_buffers(array([1.0])) == {}
    det_pt = Tensor(ProxyTensor("untracked", (2,), "float32"), TensorConfig((2,), CDType.Float32))
    with TracerSession("extrema_det"):
        assert mx_ops._canonicalize_traced_extrema_reduce(
            mx.ones((2, 2)), det_pt, "ReduceMax", axis=0, keepdims=False
        ).shape == (2,)

    cg = LogicalGraph(
        name="canon_test",
        inputs=["x", "m", "s_unk"],
        input_specs={
            "x": TensorSpec(shape=(2, 3), dtype=IrDType.float32),
            "m": TensorSpec(shape=(2, 3), dtype=IrDType.bool),
            "s_unk": TensorSpec(shape=(2, 3), dtype=IrDType.string),
        },
        nodes={
            "x": LogicalNode(
                id="x", op_type="Input", attributes={"dtype": "float32"}, shape_metadata=(2, 3)
            ),
            "m": LogicalNode(
                id="m", op_type="Input", attributes={"dtype": "bool"}, shape_metadata=(2, 3)
            ),
            "s_unk": LogicalNode(
                id="s_unk", op_type="Input", attributes={"dtype": "string"}, shape_metadata=(2, 3)
            ),
            "in_nodt": LogicalNode(
                id="in_nodt", op_type="Input", attributes={}, shape_metadata=None
            ),
            "k_empty": LogicalNode(
                id="k_empty", op_type="Constant", inputs=[], attributes={"value": []}
            ),
            "rnd_no_in": LogicalNode(id="rnd_no_in", op_type="RandomUniform", inputs=[]),
            "c_unk": LogicalNode(
                id="c_unk",
                op_type="Cast",
                inputs=["in_nodt"],
                attributes={"to": "custom_unknown"},
            ),
            "wh_unk": LogicalNode(
                id="wh_unk",
                op_type="Where",
                inputs=["m", "in_nodt", "in_nodt"],
            ),
            "neg_unk": LogicalNode(id="neg_unk", op_type="Neg", inputs=["in_nodt"]),
            "c_noop": LogicalNode(
                id="c_noop",
                op_type="Cast",
                inputs=["x"],
                attributes={"dtype": "float32"},
                shape_metadata=(2, 3),
            ),
            "c_i32": LogicalNode(
                id="c_i32",
                op_type="Cast",
                inputs=["c_noop"],
                attributes={"to": "int32"},
                shape_metadata=(2, 3),
            ),
            "c_f32": LogicalNode(
                id="c_f32",
                op_type="Cast",
                inputs=["c_i32"],
                attributes={"dtype": CDType.Float32},
                shape_metadata=(2, 3),
            ),
            "sq": LogicalNode(id="sq", op_type="Square", inputs=["c_f32"], shape_metadata=(2, 3)),
            "perm_empty": LogicalNode(
                id="perm_empty",
                op_type="Permute",
                inputs=["sq"],
                attributes={},
                shape_metadata=(3, 2),
            ),
            "perm_back": LogicalNode(
                id="perm_back",
                op_type="Permute",
                inputs=["perm_empty"],
                attributes={"dims": [1, 0]},
                shape_metadata=(2, 3),
            ),
            "k1": LogicalNode(
                id="k1",
                op_type="Constant",
                inputs=[],
                attributes={"value": 1.0, "dtype": "float32"},
                shape_metadata=(),
            ),
            "mul1": LogicalNode(
                id="mul1", op_type="Multiply", inputs=["perm_back", "k1"], shape_metadata=(2, 3)
            ),
            "sub1": LogicalNode(
                id="sub1", op_type="Subtract", inputs=["mul1", "k1"], shape_metadata=(2, 3)
            ),
            "eq1": LogicalNode(
                id="eq1", op_type="Equal", inputs=["sub1", "mul1"], shape_metadata=(2, 3)
            ),
            "wh1": LogicalNode(
                id="wh1", op_type="Where", inputs=["eq1", "sub1", "mul1"], shape_metadata=(2, 3)
            ),
            "am1": LogicalNode(id="am1", op_type="ArgMax", inputs=["wh1"], shape_metadata=(2,)),
            "sum_int": LogicalNode(
                id="sum_int",
                op_type="Sum",
                inputs=["wh1"],
                attributes={"axis": 1, "keepdims": True},
                shape_metadata=(2, 1),
            ),
            "sum_tup": LogicalNode(
                id="sum_tup",
                op_type="Sum",
                inputs=["wh1"],
                attributes={"axis": [1], "keepdims": True},
                shape_metadata=(2, 1),
            ),
            "rsum": LogicalNode(
                id="rsum", op_type="ReduceSum", inputs=["sum_tup"], shape_metadata=(2, 1)
            ),
            "rshp": LogicalNode(
                id="rshp",
                op_type="Reshape",
                inputs=["wh1"],
                attributes={"newshape": [6]},
                shape_metadata=(6,),
            ),
            "rshp_ready": LogicalNode(
                id="rshp_ready",
                op_type="Reshape",
                inputs=["rshp"],
                attributes={"shape": [6]},
                shape_metadata=(6,),
            ),
            "usq": LogicalNode(
                id="usq",
                op_type="Unsqueeze",
                inputs=["rshp_ready"],
                attributes={"axis": 0},
                shape_metadata=(1, 6),
            ),
            "sl_neg": LogicalNode(
                id="sl_neg",
                op_type="Slice",
                inputs=["wh1"],
                attributes={"starts": [-2], "ends": [-1], "axes": [-1]},
                shape_metadata=(2, 1),
            ),
            "sl_over": LogicalNode(
                id="sl_over",
                op_type="Slice",
                inputs=["wh1"],
                attributes={"starts": [0], "ends": [99], "axes": [-1]},
                shape_metadata=(2, 3),
            ),
        },
        outputs=["c_noop", "wh1", "am1", "rsum", "usq", "sl_neg", "sl_over", "sum_int"],
    )
    _canonicalize_traced_graph_nodes(cg)
    assert "c_noop" not in cg.nodes
    assert cg.outputs[0] == "x"
    assert cg.nodes["sq"].op_type == "Mul" and len(cg.nodes["sq"].inputs) == 2
    assert cg.nodes["perm_empty"].op_type == "Transpose" and cg.nodes["perm_empty"].attributes == {}
    assert cg.nodes["perm_back"].op_type == "Transpose" and cg.nodes["perm_back"].attributes == {
        "perm": [1, 0]
    }
    assert cg.nodes["mul1"].op_type == "Mul" and cg.nodes["sub1"].op_type == "Sub"
    assert cg.nodes["sum_int"].op_type == "ReduceSum"
    assert cg.nodes["sum_tup"].op_type == "ReduceSum"
    assert cg.nodes["rshp"].attributes == {"shape": [6]}
    assert cg.nodes["usq"].attributes == {"axes": [0]}
    assert cg.nodes["sl_neg"].attributes == {
        "starts": [0, 1],
        "ends": [2, 2],
        "axes": [0, 1],
        "steps": [1, 1],
    }
    assert cg.nodes["sl_over"].attributes["ends"] == [2, 3]


def test_gqa_rmsnorm_rope_lowers_across_all_23_backends() -> None:
    """Verify traced `RMSNorm + RoPE + GroupedQueryAttention` lowers cleanly across all 23 `BackendRegistry` targets."""
    all_23_backends: tuple[str, ...] = (
        "pure_python",
        "numpy",
        "jax",
        "pytorch",
        "tensorflow",
        "keras",
        "mlx",
        "dask",
        "numba",
        "cupy",
        "sparse",
        "awkward",
        "dpnp",
        "pyarrow_compute",
        "llvm_cpp",
        "cuda",
        "rocm",
        "metal",
        "webgpu",
        "edge_wasm_simd",
        "edge_webgl",
        "edge_onnx",
        "edge_stablehlo",
    )
    assert len(all_23_backends) == 23

    class GqaRmsRopeBlock(nn.Module):
        """Transformer block combining zero-centered `RMSNorm`, buffer-backed `RoPE`, and causal `GroupedQueryAttention`."""

        def __init__(self) -> None:
            """Initialize `GqaRmsRopeBlock`."""
            super().__init__()
            self.norm = nn.RMSNorm(8, eps=1e-6, zero_centered=True)
            self.rope = nn.RoPE(8, traditional=False, base=10000.0, max_seq_len=16)
            self.attn = nn.GroupedQueryAttention(
                dims=8,
                num_heads=4,
                num_kv_heads=2,
                head_dim=2,
                bias=False,
                use_qk_norm=True,
                qk_norm_eps=1e-6,
                qk_zero_centered_rmsnorm=True,
                rope_theta=10000.0,
                max_seq_len=16,
                is_causal=True,
            )

        def __call__(self, x: array) -> array:
            """Run forward pass through `RMSNorm -> RoPE -> Residual GroupedQueryAttention`.

            Args:
                x: Input activation `array` of shape `(1, 4, 8)`.

            Returns:
                Output activation `array` of shape `(1, 4, 8)`.

            """
            h = self.rope(self.norm(x))
            return x + self.attn(h)

    mx.random.seed(11)
    blk = GqaRmsRopeBlock()
    blk.eval()
    x_in = mx.random.normal((1, 4, 8))
    bundle_res = trace_and_verify_module(ZERO_MLX_DIALECT_CONTRACT, blk, (x_in._tensor,))
    assert isinstance(bundle_res, Ok)
    bundle = bundle_res.value
    hist = bundle.canonical_op_histogram
    grounding = audit_graph_grounding(bundle.proven_graph.thaw())
    assert hist.get("Permute", 0) == 0
    assert hist.get("Square", 0) == 0
    assert grounding.hallucination_score == 0.0

    for backend_name in all_23_backends:
        avail = BackendRegistry.detect_runtime_availability(backend_name)
        assert avail.registered is True
        assert avail.codegen_available is True
        rep_res = lower_and_verify_backend(bundle, backend_name)
        assert isinstance(rep_res, Ok), f"Backend {backend_name!r} failed: {rep_res}"
        assert rep_res.value.artifact_byte_length > 0
