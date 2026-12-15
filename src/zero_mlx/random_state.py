"""Global PRNG state wrapper (`mlx.core.random.state`) for zero_mlx."""

from __future__ import annotations

from ml_switcheroo_compiler.core.config import config as _compiler_config
import ml_switcheroo_compiler.ops as sops
from ml_switcheroo_compiler.ops.random_stateless import stateless_split
from ml_switcheroo_compiler.tracing import ProxyTensor

from zero_mlx._narrow import require_tensor
from zero_mlx.array import array
from zero_mlx.dtypes import to_switcheroo_dtype, uint32

_GLOBAL_STATE: array | None = None


def _ensure_global_state() -> array:
    """Return the active global PRNG key `array`, initializing it lazily if needed.

    Returns:
        Global PRNG key `array` of shape `(2,)` and dtype `uint32`.

    """
    global _GLOBAL_STATE
    if _GLOBAL_STATE is None:
        _GLOBAL_STATE = array([0, 0], dtype=uint32)
    return _GLOBAL_STATE


def set_global_seed(seed_val: int) -> None:
    """Update the global PRNG seed value.

    Args:
        seed_val: New integer seed value.

    """
    global _GLOBAL_STATE
    hi = (seed_val >> 32) & 0xFFFFFFFF
    lo = seed_val & 0xFFFFFFFF
    _GLOBAL_STATE = array([hi, lo], dtype=uint32)


def state(new_state: array | None = None) -> array:
    """Get or set the global pseudo-random number generator key state.

    Args:
        new_state: Optional new PRNG key `array` to set as the global state.

    Returns:
        Current PRNG key `array` of shape `(2,)` and dtype `uint32`.

    """
    global _GLOBAL_STATE
    if new_state is not None:
        _GLOBAL_STATE = new_state.astype(uint32).reshape((2,))
    return _ensure_global_state().copy()


def next_global_key() -> array:
    """Return the current global PRNG key and advance the global state deterministically.

    Returns:
        PRNG key `array` of shape `(2,)` and dtype `uint32`.

    """
    global _GLOBAL_STATE
    cur_key = _ensure_global_state()
    split_raw = require_tensor(stateless_split(cur_key._tensor, num=2), op_name="stateless_split")
    split_u32 = array(sops.cast(split_raw, dtype=to_switcheroo_dtype(uint32)), dtype=uint32)
    next_key = split_u32[1]
    if _compiler_config.eager_mode and not isinstance(next_key._tensor.data, ProxyTensor):
        _GLOBAL_STATE = next_key
    return cur_key
