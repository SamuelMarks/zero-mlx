"""Data types and type-checking helpers for zero_mlx, backed by Tier-0 `ml_switcheroo_types`."""

from __future__ import annotations

from enum import Enum
from typing import Union

from ml_switcheroo_compiler.core.dtype import DType as SwitcherooDType
from ml_switcheroo_types import (
    DTYPE_COMPLEX_FLOATING,
    DTYPE_EQ,
    DTYPE_FLOATING,
    DTYPE_HASH,
    DTYPE_INTEGER,
    DTYPE_ORD,
    DTYPE_PRETTY,
    DTYPE_PYTHON_EMIT,
    DTYPE_SIGNED_INTEGER,
    DTYPE_STR_CODEC,
    DTYPE_UNSIGNED_INTEGER,
    Codec,
    CodecError,
    DType as Tier0DType,
    Eq,
    Err,
    HashableWitness,
    Ok,
    Ord,
    Pretty,
    Result,
    contramap_eq,
    contramap_hash,
    contramap_ord,
    parse_dtype_result,
)

from zero_mlx._errors import DTypeResolutionFault, ZeroMlxDomainError, raise_mlx_boundary


class DType(Enum):
    """Enumeration of MLX numeric and boolean data types backed by Tier-0 `ml_switcheroo_types.DType`."""

    float32 = Tier0DType.float32.value
    float16 = Tier0DType.float16.value
    bfloat16 = Tier0DType.bfloat16.value
    float64 = Tier0DType.float64.value
    complex64 = Tier0DType.complex64.value
    complex128 = Tier0DType.complex128.value
    int64 = Tier0DType.int64.value
    int32 = Tier0DType.int32.value
    int16 = Tier0DType.int16.value
    int8 = Tier0DType.int8.value
    uint64 = Tier0DType.uint64.value
    uint32 = Tier0DType.uint32.value
    uint16 = Tier0DType.uint16.value
    uint8 = Tier0DType.uint8.value
    bool_ = Tier0DType.bool.value

    def to_tier0(self) -> Tier0DType:
        """Project this MLX `DType` onto its canonical Tier-0 `ml_switcheroo_types.DType`.

        Returns:
            Corresponding Tier-0 `DType` enum member.

        """
        return Tier0DType(self.value)

    @classmethod
    def from_tier0(cls, tier0_dt: Tier0DType) -> Result[DTypeResolutionFault, DType]:
        """Project a Tier-0 `ml_switcheroo_types.DType` totally into an MLX `DType`.

        Args:
            tier0_dt: Canonical Tier-0 `DType` member.

        Returns:
            `Ok(DType)` for the 15 MLX data types, else `Err(DTypeResolutionFault)`.

        """
        mapped = _TIER0_TO_MLX_DTYPE.get(tier0_dt)
        if mapped is not None:
            return Ok(mapped)
        return Err(
            DTypeResolutionFault(
                raw_input=tier0_dt.value,
                reason=f"Tier-0 DType {tier0_dt.value!r} is not supported by MLX",
            )
        )

    @property
    def size(self) -> int:
        """Return the size of the data type in bytes via Tier-0 `itemsize`.

        Returns:
            Number of bytes per element for this data type.

        """
        return int(self.to_tier0().itemsize)

    def __repr__(self) -> str:
        """Return the official string representation of the MLX data type.

        Returns:
            String formatted as `mlx.core.<dtype>`.

        """
        return DTYPE_PYTHON_EMIT.emit_python(self.to_tier0(), "mlx.core")

    def __str__(self) -> str:
        """Return the human-readable string representation of the MLX data type.

        Returns:
            String formatted as `mlx.core.<dtype>`.

        """
        return DTYPE_PYTHON_EMIT.emit_python(self.to_tier0(), "mlx.core")


_TIER0_TO_MLX_DTYPE: dict[Tier0DType, DType] = {dt.to_tier0(): dt for dt in DType}


class DtypeCategory(Enum):
    """Enumeration of MLX data type hierarchy categories."""

    complexfloating = "complexfloating"
    floating = "floating"
    inexact = "inexact"
    signedinteger = "signedinteger"
    unsignedinteger = "unsignedinteger"
    integer = "integer"
    number = "number"
    generic = "generic"


Dtype = DType

bool_: DType = DType.bool_
uint8: DType = DType.uint8
uint16: DType = DType.uint16
uint32: DType = DType.uint32
uint64: DType = DType.uint64
int8: DType = DType.int8
int16: DType = DType.int16
int32: DType = DType.int32
int64: DType = DType.int64
float16: DType = DType.float16
bfloat16: DType = DType.bfloat16
float32: DType = DType.float32
float64: DType = DType.float64
complex64: DType = DType.complex64
complex128: DType = DType.complex128

complexfloating: DtypeCategory = DtypeCategory.complexfloating
floating: DtypeCategory = DtypeCategory.floating
inexact: DtypeCategory = DtypeCategory.inexact
signedinteger: DtypeCategory = DtypeCategory.signedinteger
unsignedinteger: DtypeCategory = DtypeCategory.unsignedinteger
integer: DtypeCategory = DtypeCategory.integer
number: DtypeCategory = DtypeCategory.number
generic: DtypeCategory = DtypeCategory.generic

DTypeInput = Union[
    DType,
    DtypeCategory,
    SwitcherooDType,
    str,
    type[bool],
    type[int],
    type[float],
    type[complex],
    None,
]
DTypeLike = DTypeInput

_FLOATING_DTYPES: frozenset[DType] = frozenset(
    _TIER0_TO_MLX_DTYPE[dt] for dt in DTYPE_FLOATING if dt in _TIER0_TO_MLX_DTYPE
)
_COMPLEX_DTYPES: frozenset[DType] = frozenset(
    _TIER0_TO_MLX_DTYPE[dt] for dt in DTYPE_COMPLEX_FLOATING if dt in _TIER0_TO_MLX_DTYPE
)
_SIGNED_INT_DTYPES: frozenset[DType] = frozenset(
    _TIER0_TO_MLX_DTYPE[dt] for dt in DTYPE_SIGNED_INTEGER if dt in _TIER0_TO_MLX_DTYPE
)
_UNSIGNED_INT_DTYPES: frozenset[DType] = frozenset(
    _TIER0_TO_MLX_DTYPE[dt] for dt in DTYPE_UNSIGNED_INTEGER if dt in _TIER0_TO_MLX_DTYPE
)
_INTEGER_DTYPES: frozenset[DType] = frozenset(
    _TIER0_TO_MLX_DTYPE[dt] for dt in DTYPE_INTEGER if dt in _TIER0_TO_MLX_DTYPE
)
_INEXACT_DTYPES: frozenset[DType] = _FLOATING_DTYPES | _COMPLEX_DTYPES
_NUMBER_DTYPES: frozenset[DType] = _INTEGER_DTYPES | _INEXACT_DTYPES
_ALL_DTYPES: frozenset[DType] = _NUMBER_DTYPES | frozenset({DType.bool_})

_CATEGORY_MAP: dict[str, frozenset[DType]] = {
    "bool": frozenset({DType.bool_}),
    "bool_": frozenset({DType.bool_}),
    "signedinteger": _SIGNED_INT_DTYPES,
    "signed integer": _SIGNED_INT_DTYPES,
    "unsignedinteger": _UNSIGNED_INT_DTYPES,
    "unsigned integer": _UNSIGNED_INT_DTYPES,
    "integer": _INTEGER_DTYPES,
    "integral": _INTEGER_DTYPES,
    "floating": _FLOATING_DTYPES,
    "real floating": _FLOATING_DTYPES,
    "complexfloating": _COMPLEX_DTYPES,
    "complex floating": _COMPLEX_DTYPES,
    "inexact": _INEXACT_DTYPES,
    "number": _NUMBER_DTYPES,
    "numeric": _NUMBER_DTYPES,
    "generic": _ALL_DTYPES,
}


def resolve_dtype_result(
    dtype: DTypeInput,
    default: DType = DType.float32,
) -> Result[ZeroMlxDomainError, DType]:
    """Resolve a dtype-like input value totally into `Result[ZeroMlxDomainError, DType]`.

    Args:
        dtype: Input dtype specification (DType, Tier0DType, str, Python type, or None).
        default: Default `DType` to return when `dtype` is None.

    Returns:
        `Ok(DType)` on valid resolution, or `Err(DTypeResolutionFault)` on unknown/unsupported dtypes.

    """
    if dtype is None:
        return Ok(default)
    if isinstance(dtype, DType):
        return Ok(dtype)
    if isinstance(dtype, Tier0DType):
        return DType.from_tier0(dtype)
    if dtype is bool:
        return Ok(DType.bool_)
    if dtype is int:
        return Ok(DType.int32)
    if dtype is float:
        return Ok(DType.float32)
    if dtype is complex:
        return Ok(DType.complex64)
    if isinstance(dtype, DtypeCategory):
        cat_defaults: dict[DtypeCategory, DType] = {
            DtypeCategory.floating: DType.float32,
            DtypeCategory.inexact: DType.float32,
            DtypeCategory.complexfloating: DType.complex64,
            DtypeCategory.unsignedinteger: DType.uint32,
        }
        return Ok(cat_defaults.get(dtype, DType.int32))

    raw_str: str = str(dtype)
    parsed = parse_dtype_result(raw_str)
    if isinstance(parsed, Err):
        return Err(DTypeResolutionFault(raw_input=raw_str, reason=parsed.error.reason))
    return DType.from_tier0(parsed.value)


def resolve_dtype(dtype: DTypeInput, default: DType = DType.float32) -> DType:
    """Resolve a dtype-like input value into a concrete `DType` enum member.

    Args:
        dtype: Input dtype specification (DType, Tier0DType, str, Python type, or None).
        default: Default `DType` to return when `dtype` is None.

    Returns:
        Resolved `DType` enum member.

    Raises:
        ValueError: If the input string or category cannot be resolved to a concrete `DType`.

    """
    return raise_mlx_boundary(resolve_dtype_result(dtype, default=default))


def to_switcheroo_dtype(dtype: DTypeInput) -> SwitcherooDType:
    """Convert an MLX `DType` or dtype-like object to Tier-0 / compiler `DType`.

    Args:
        dtype: The MLX data type to convert.

    Returns:
        The corresponding `SwitcherooDType` (`Tier0DType`) enum member.

    """
    if isinstance(dtype, SwitcherooDType):
        return dtype
    return resolve_dtype(dtype).to_tier0()


def to_mlx_dtype(dtype: SwitcherooDType | DType | str) -> DType:
    """Convert a Tier-0 / compiler `DType` or string to an MLX `DType`.

    Args:
        dtype: The compiler `SwitcherooDType`, `DType`, or string name.

    Returns:
        The corresponding MLX `DType` enum member.

    Raises:
        ValueError: If `dtype` is not supported by MLX.

    """
    if isinstance(dtype, DType):
        return dtype
    return raise_mlx_boundary(resolve_dtype_result(dtype))


def _category_dtypes(
    cat: DTypeInput,
) -> frozenset[DType]:
    """Return the set of concrete `DType` members belonging to a dtype or category.

    Args:
        cat: A concrete `DType`, `DtypeCategory`, Python type, or category name.

    Returns:
        Frozenset of matching `DType` members.

    """
    if isinstance(cat, DType):
        return frozenset({cat})
    if isinstance(cat, DtypeCategory):
        return _CATEGORY_MAP.get(cat.value, frozenset())
    if cat is bool:
        return frozenset({DType.bool_})
    if cat is int:
        return _INTEGER_DTYPES
    if cat is float:
        return _FLOATING_DTYPES
    if cat is complex:
        return _COMPLEX_DTYPES
    if isinstance(cat, SwitcherooDType):
        resolved_sw = DType.from_tier0(cat)
        return frozenset({resolved_sw.value}) if isinstance(resolved_sw, Ok) else frozenset()
    if isinstance(cat, str):
        clean: str = cat[len("mlx.core.") :] if cat.startswith("mlx.core.") else cat
        if clean in _CATEGORY_MAP:
            return _CATEGORY_MAP[clean]
        resolved_str = resolve_dtype_result(clean)
        return frozenset({resolved_str.value}) if isinstance(resolved_str, Ok) else frozenset()
    return frozenset()


def issubdtype(arg1: DTypeInput, arg2: DTypeInput) -> bool:
    """Return True if the first dtype argument is a subdtype of the second dtype or category.

    Args:
        arg1: First dtype or category to test.
        arg2: Target dtype or category to test against.

    Returns:
        True if `arg1` is a subdtype of `arg2`, False otherwise.

    """
    set1: frozenset[DType] = _category_dtypes(arg1)
    set2: frozenset[DType] = _category_dtypes(arg2)
    if not set1 or not set2:
        return False
    return set1.issubset(set2)


def isdtype(
    dtype: DTypeInput,
    kind: DTypeInput | tuple[DTypeInput, ...],
) -> bool:
    """Determine whether a given `dtype` belongs to the specified `kind` or tuple of kinds.

    Args:
        dtype: Data type to inspect.
        kind: Single dtype/category name or tuple of dtypes/category names.

    Returns:
        True if `dtype` matches `kind`, False otherwise.

    """
    resolved: DType = resolve_dtype(dtype)
    kinds: tuple[DTypeInput, ...] = kind if isinstance(kind, tuple) else (kind,)
    return any(resolved in _category_dtypes(k) for k in kinds)


_PROMOTION_ORDER: tuple[DType, ...] = (
    DType.bool_,
    DType.uint8,
    DType.int8,
    DType.uint16,
    DType.int16,
    DType.uint32,
    DType.int32,
    DType.uint64,
    DType.int64,
    DType.float16,
    DType.bfloat16,
    DType.float32,
    DType.float64,
    DType.complex64,
    DType.complex128,
)


def promote_dtypes(dt1: DType, dt2: DType) -> DType:
    """Compute the promoted MLX `DType` for two input data types.

    Args:
        dt1: First `DType`.
        dt2: Second `DType`.

    Returns:
        The promoted `DType` following MLX type promotion rules.

    """
    if dt1 == dt2:
        return dt1
    if {dt1, dt2} == {DType.float16, DType.bfloat16}:
        return DType.float32
    if dt1 in _SIGNED_INT_DTYPES and dt2 in _UNSIGNED_INT_DTYPES:
        if dt2 == DType.uint8 and dt1 in (DType.int16, DType.int32, DType.int64):
            return dt1
        if dt2 == DType.uint16 and dt1 in (DType.int32, DType.int64):
            return dt1
        if dt2 == DType.uint32 and dt1 == DType.int64:
            return DType.int64
        return (
            DType.float32
            if dt2 == DType.uint64
            else _PROMOTION_ORDER[max(_PROMOTION_ORDER.index(dt1), _PROMOTION_ORDER.index(dt2))]
        )
    if dt2 in _SIGNED_INT_DTYPES and dt1 in _UNSIGNED_INT_DTYPES:
        return promote_dtypes(dt2, dt1)
    idx1: int = _PROMOTION_ORDER.index(dt1)
    idx2: int = _PROMOTION_ORDER.index(dt2)
    return _PROMOTION_ORDER[max(idx1, idx2)]


def _encode_mlx_dtype_str(dt: DType) -> str:
    """Encode an MLX `DType` into its canonical wire string via Tier-0 `DTYPE_STR_CODEC`.

    Args:
        dt: MLX `DType` member.

    Returns:
        Canonical lowercase wire string.

    """
    return DTYPE_STR_CODEC.encode(dt.to_tier0())


def _decode_mlx_dtype_str(wire: str) -> Result[CodecError, DType]:
    """Decode a wire string into an MLX `DType` via Tier-0 `DTYPE_STR_CODEC`.

    Args:
        wire: Wire data type string.

    Returns:
        `Ok(DType)` on valid MLX data type string, else `Err(CodecError)`.

    """
    decoded = DTYPE_STR_CODEC.decode(wire)
    if isinstance(decoded, Err):
        return decoded
    projected = DType.from_tier0(decoded.value)
    if isinstance(projected, Ok):
        return Ok(projected.value)
    return Err(
        CodecError(
            path=("dtype",),
            expected="MLX numeric or boolean DType",
            actual_description=wire,
            message=projected.error.reason,
        )
    )


MLX_TIER0_DTYPE_EQ: Eq[DType] = contramap_eq(DTYPE_EQ, DType.to_tier0)
MLX_TIER0_DTYPE_ORD: Ord[DType] = contramap_ord(DTYPE_ORD, DType.to_tier0)
MLX_TIER0_DTYPE_HASH: HashableWitness[DType] = contramap_hash(DTYPE_HASH, DType.to_tier0)
MLX_TIER0_DTYPE_PRETTY: Pretty[DType] = Pretty(render=lambda dt: DTYPE_PRETTY.render(dt.to_tier0()))
MLX_TIER0_DTYPE_STR_CODEC: Codec[str, DType] = Codec(
    encode=_encode_mlx_dtype_str,
    decode=_decode_mlx_dtype_str,
)

__all__ = [
    "DTYPE_COMPLEX_FLOATING",
    "DTYPE_EQ",
    "DTYPE_FLOATING",
    "DTYPE_HASH",
    "DTYPE_INTEGER",
    "DTYPE_ORD",
    "DTYPE_PRETTY",
    "DTYPE_PYTHON_EMIT",
    "DTYPE_SIGNED_INTEGER",
    "DTYPE_STR_CODEC",
    "DTYPE_UNSIGNED_INTEGER",
    "DType",
    "DTypeInput",
    "DTypeLike",
    "Dtype",
    "DtypeCategory",
    "MLX_TIER0_DTYPE_EQ",
    "MLX_TIER0_DTYPE_HASH",
    "MLX_TIER0_DTYPE_ORD",
    "MLX_TIER0_DTYPE_PRETTY",
    "MLX_TIER0_DTYPE_STR_CODEC",
    "SwitcherooDType",
    "Tier0DType",
    "bfloat16",
    "bool_",
    "complex128",
    "complex64",
    "complexfloating",
    "float16",
    "float32",
    "float64",
    "floating",
    "generic",
    "inexact",
    "int16",
    "int32",
    "int64",
    "int8",
    "integer",
    "isdtype",
    "issubdtype",
    "number",
    "parse_dtype_result",
    "promote_dtypes",
    "resolve_dtype",
    "resolve_dtype_result",
    "signedinteger",
    "to_mlx_dtype",
    "to_switcheroo_dtype",
    "uint16",
    "uint32",
    "uint64",
    "uint8",
    "unsignedinteger",
]
