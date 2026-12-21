"""Linear algebra operations (`mlx.core.linalg`) for zero_mlx."""

from __future__ import annotations

from typing import Literal, Sequence

import ml_switcheroo_compiler.ops as sops
import ml_switcheroo_compiler.ops.linalg.decompositions as dec
import ml_switcheroo_compiler.ops.shape.indexing as ix
import ml_switcheroo_compiler.ops.shape.pad_and_tile as pt

from zero_mlx._narrow import (
    array_from_op_value,
    require_tensor,
    require_tensor_pair,
    require_tensor_triple,
)
from zero_mlx._types import ArrayInput, AxesLike, DTypeLike, StreamOrDevice
from zero_mlx.array import array
from zero_mlx.dtypes import DType, float32, int32


def _as_array(x: ArrayInput) -> array:
    """Ensure `x` is a `zero_mlx.array`.

    Args:
        x: Input array or convertible object.

    Returns:
        `zero_mlx.array` instance.

    """
    return x if isinstance(x, array) else array(x)


def norm(
    a: ArrayInput,
    ord: int | float | str | None = None,
    axis: AxesLike = None,
    keepdims: bool = False,
    *,
    stream: StreamOrDevice = None,
) -> array:
    """Compute the matrix or vector norm of `a`.

    Args:
        a: Input array.
        ord: Order of the norm (`None`, `'fro'`, `'nuc'`, `inf`, `-inf`, `0`, `1`, `-1`, `2`, `-2`, or float).
        axis: Axis or 2-tuple of axes along which to compute the norm.
        keepdims: If True, the normed axes are left in the result as dimensions with size one.
        stream: Optional execution stream or device.

    Returns:
        Norm of the array(s).

    """
    _ = stream
    arr = _as_array(a)
    ord_arg: int | str | None = (
        ("inf" if ord > 0 else "-inf")
        if isinstance(ord, float) and abs(ord) == float("inf")
        else (int(ord) if isinstance(ord, float) else ord)
    )
    axis_arg: int | tuple[int, ...] | None = (
        None if axis is None else (axis if isinstance(axis, int) else tuple(int(i) for i in axis))
    )
    res = dec.norm(arr._tensor, ord=ord_arg, axis=axis_arg, keepdims=keepdims)
    return array_from_op_value(res, op_name="linalg.norm")


def matrix_norm(
    x: ArrayInput = 0.0,
    ord: int | float | str | None = "fro",
    axis: tuple[int, int] = (-2, -1),
    keepdims: bool = False,
    *,
    a: ArrayInput | None = None,
    stream: StreamOrDevice = None,
) -> array:
    """Compute the matrix norm of a 2D (or batched 2D) array.

    Args:
        x: Input array with at least 2 dimensions.
        ord: Order of the matrix norm (`'fro'`, `'nuc'`, `1`, `-1`, `2`, `-2`, `inf`, `-inf`).
        axis: 2-tuple of axes specifying the 2D matrices.
        keepdims: Whether to retain reduced dimensions of size 1.
        a: Optional alias for `x` matching `mlx.core.matrix_norm`.
        stream: Optional execution stream or device.

    Returns:
        Matrix norm `array`.

    Raises:
        ValueError: If the input array has fewer than 2 dimensions or `ord` is invalid.

    """
    arr = _as_array(a if a is not None else x)
    if arr.ndim < 2 or len(axis) != 2:
        raise ValueError("matrix_norm requires at least a 2D array and a 2-tuple axis")
    import zero_mlx.ops as _ops

    if ord is None or ord == "fro":
        return _ops.sqrt(
            _ops.sum(_ops.square(_ops.abs(arr)), axis=axis, keepdims=keepdims, stream=stream)
        )
    ax0 = axis[0] % arr.ndim
    ax1 = axis[1] % arr.ndim
    if ord == 1:
        col_sum = _ops.sum(_ops.abs(arr), axis=ax0, keepdims=True, stream=stream)
        res = _ops.max(col_sum, axis=ax1, keepdims=True, stream=stream)
        return res if keepdims else _ops.squeeze(res, axis=(ax0, ax1), stream=stream)
    if ord == -1:
        col_sum = _ops.sum(_ops.abs(arr), axis=ax0, keepdims=True, stream=stream)
        res = _ops.min(col_sum, axis=ax1, keepdims=True, stream=stream)
        return res if keepdims else _ops.squeeze(res, axis=(ax0, ax1), stream=stream)
    if ord == float("inf"):
        row_sum = _ops.sum(_ops.abs(arr), axis=ax1, keepdims=True, stream=stream)
        res = _ops.max(row_sum, axis=ax0, keepdims=True, stream=stream)
        return res if keepdims else _ops.squeeze(res, axis=(ax0, ax1), stream=stream)
    if ord == float("-inf"):
        row_sum = _ops.sum(_ops.abs(arr), axis=ax1, keepdims=True, stream=stream)
        res = _ops.min(row_sum, axis=ax0, keepdims=True, stream=stream)
        return res if keepdims else _ops.squeeze(res, axis=(ax0, ax1), stream=stream)
    if ord in ("nuc", 2, -2):
        other_axes = [i for i in range(arr.ndim) if i not in (ax0, ax1)]
        perm = (*other_axes, ax0, ax1)
        moved = _ops.transpose(arr, axes=perm, stream=stream)
        s_vals = svd(moved, compute_uv=False, stream=stream)
        s_arr = s_vals if isinstance(s_vals, array) else s_vals[1]
        if ord == "nuc":
            reduced = _ops.sum(s_arr, axis=-1, keepdims=False, stream=stream)
        elif ord == 2:
            reduced = _ops.max(s_arr, axis=-1, keepdims=False, stream=stream)
        else:
            reduced = _ops.min(s_arr, axis=-1, keepdims=False, stream=stream)
        if not keepdims:
            return reduced
        out_shape = [1 if i in (ax0, ax1) else arr.shape[i] for i in range(arr.ndim)]
        return reduced.reshape(tuple(out_shape))
    raise ValueError(f"Invalid norm order '{ord}' for matrix_norm")


def qr(a: ArrayInput, *, stream: StreamOrDevice = None) -> tuple[array, array]:
    """Compute the QR factorization of a matrix `a = Q @ R`.

    Args:
        a: Input matrix of shape `(..., M, N)` with floating-point dtype.
        stream: Optional execution stream or device.

    Returns:
        Tuple `(Q, R)` of orthogonal/unitary `Q` and upper-triangular `R`.

    Raises:
        ValueError: If `a` is not at least 2D or has an integer dtype.

    """
    _ = stream
    arr = _as_array(a)
    if arr.ndim < 2:
        raise ValueError("QR requires at least 2D array")
    if (
        arr.dtype.value.startswith("int")
        or arr.dtype.value.startswith("uint")
        or arr.dtype == DType.bool_
    ):
        raise ValueError("QR requires float types")
    q_t, r_t = require_tensor_pair(dec.qr(arr._tensor), op_name="linalg.qr")
    return (array(q_t), array(r_t))


def svd(
    a: ArrayInput,
    compute_uv: bool = True,
    *,
    stream: StreamOrDevice = None,
) -> array | tuple[array, array, array]:
    """Compute the Singular Value Decomposition (SVD) of `a`.

    Args:
        a: Input array of shape `(..., M, N)`.
        compute_uv: Whether to compute `U` and `Vt` in addition to `S`.
        stream: Optional execution stream or device.

    Returns:
        Tuple `(U, S, Vt)` if `compute_uv` is True, otherwise singular values `S`.

    """
    _ = stream
    arr = _as_array(a)
    u_t, s_t, vt_t = require_tensor_triple(dec.svd(arr._tensor), op_name="linalg.svd")
    u_arr = array(u_t)
    s_arr = array(s_t).real
    vt_arr = array(vt_t)
    if not compute_uv:
        return s_arr
    return (u_arr, s_arr, vt_arr)


def inv(a: ArrayInput, *, stream: StreamOrDevice = None) -> array:
    """Compute the multiplicative inverse of a square matrix `a`.

    Args:
        a: Square matrix or batch of square matrices.
        stream: Optional execution stream or device.

    Returns:
        Matrix inverse `array`.

    """
    _ = stream
    arr = _as_array(a)
    return array_from_op_value(dec.inv(arr._tensor), op_name="linalg.inv")


def tri_inv(
    a: ArrayInput,
    upper: bool = False,
    *,
    stream: StreamOrDevice = None,
) -> array:
    """Compute the inverse of a triangular square matrix `a`.

    Args:
        a: Lower or upper triangular matrix.
        upper: True if `a` is upper triangular, False if lower triangular.
        stream: Optional execution stream or device.

    Returns:
        Triangular inverse `array`.

    """
    _ = stream
    arr = _as_array(a)
    res_t = require_tensor(dec.tri_inv(arr._tensor, lower=not upper), op_name="linalg.tri_inv")
    res_tri = pt.triu(res_t) if upper else pt.tril(res_t)
    return array_from_op_value(res_tri, op_name="linalg.tri_inv")


def cholesky(
    a: ArrayInput,
    upper: bool = False,
    *,
    stream: StreamOrDevice = None,
) -> array:
    """Compute the Cholesky decomposition of a symmetric positive-definite matrix `a`.

    Args:
        a: Symmetric positive-definite matrix.
        upper: If True, return upper-triangular factor `U`; otherwise lower-triangular `L`.
        stream: Optional execution stream or device.

    Returns:
        Cholesky factor `array`.

    """
    _ = stream
    arr = _as_array(a)
    res = array_from_op_value(dec.cholesky(arr._tensor), op_name="linalg.cholesky")
    return res.T if upper else res


def cholesky_inv(
    L: ArrayInput = 0.0,
    upper: bool = False,
    *,
    a: ArrayInput | None = None,
    stream: StreamOrDevice = None,
) -> array:
    """Compute the inverse of a symmetric positive-definite matrix from its Cholesky factor `L`.

    Args:
        L: Cholesky factor (`L` or `U`).
        upper: True if `L` is upper triangular, False if lower triangular.
        a: Optional alias for `L`.
        stream: Optional execution stream or device.

    Returns:
        Inverse of the original positive-definite matrix.

    """
    target_l = a if a is not None else L
    t_inv = tri_inv(target_l, upper=upper, stream=stream)
    return (t_inv @ t_inv.T) if upper else (t_inv.T @ t_inv)


def pinv(a: ArrayInput, *, stream: StreamOrDevice = None) -> array:
    """Compute the Moore-Penrose pseudoinverse of a matrix `a`.

    Args:
        a: Input matrix.
        stream: Optional execution stream or device.

    Returns:
        Pseudoinverse `array`.

    """
    _ = stream
    arr = _as_array(a)
    return array_from_op_value(dec.pinv(arr._tensor), op_name="linalg.pinv")


def cross(
    a: ArrayInput,
    b: ArrayInput,
    axis: int = -1,
    *,
    stream: StreamOrDevice = None,
) -> array:
    """Compute the cross product of two 3-element vectors along `axis`.

    Args:
        a: First vector array.
        b: Second vector array.
        axis: Axis defining the 3-element vectors.
        stream: Optional execution stream or device.

    Returns:
        Cross product `array`.

    """
    _ = stream
    arr_a = _as_array(a)
    arr_b = _as_array(b)
    if axis not in (-1, arr_a.ndim - 1):
        arr_a = arr_a.moveaxis(axis, -1)
        arr_b = arr_b.moveaxis(axis, -1)
        res = array_from_op_value(
            sops.linalg.cross(arr_a._tensor, arr_b._tensor),
            op_name="linalg.cross",
        )
        return res.moveaxis(-1, axis)
    return array_from_op_value(
        sops.linalg.cross(arr_a._tensor, arr_b._tensor),
        op_name="linalg.cross",
    )


def eig(a: ArrayInput, *, stream: StreamOrDevice = None) -> tuple[array, array]:
    """Compute the eigenvalues and right eigenvectors of a square matrix `a`.

    Args:
        a: Square matrix.
        stream: Optional execution stream or device.

    Returns:
        Tuple `(eigenvalues, eigenvectors)`.

    """
    _ = stream
    arr = _as_array(a)
    w_t, v_t = require_tensor_pair(dec.eig(arr._tensor), op_name="linalg.eig")
    return (array(w_t), array(v_t))


def eigvals(a: ArrayInput, *, stream: StreamOrDevice = None) -> array:
    """Compute the eigenvalues of a general square matrix `a`.

    Args:
        a: Square matrix.
        stream: Optional execution stream or device.

    Returns:
        Eigenvalues `array`.

    """
    _ = stream
    arr = _as_array(a)
    return array_from_op_value(dec.eigvals(arr._tensor), op_name="linalg.eigvals")


def eigh(
    a: ArrayInput,
    UPLO: Literal["L", "U"] = "L",
    *,
    stream: StreamOrDevice = None,
) -> tuple[array, array]:
    """Compute the eigenvalues and eigenvectors of a complex Hermitian or real symmetric matrix.

    Args:
        a: Hermitian or symmetric matrix.
        UPLO: `'L'` to use the lower triangle or `'U'` to use the upper triangle.
        stream: Optional execution stream or device.

    Returns:
        Tuple `(eigenvalues, eigenvectors)`.

    """
    _ = stream
    arr = _as_array(a)
    w_t, v_t = require_tensor_pair(dec.eigh(arr._tensor, UPLO=UPLO), op_name="linalg.eigh")
    return (array(w_t), array(v_t))


def eigvalsh(
    a: ArrayInput,
    UPLO: Literal["L", "U"] = "L",
    *,
    stream: StreamOrDevice = None,
) -> array:
    """Compute the eigenvalues of a complex Hermitian or real symmetric matrix.

    Args:
        a: Hermitian or symmetric matrix.
        UPLO: `'L'` to use the lower triangle or `'U'` to use the upper triangle.
        stream: Optional execution stream or device.

    Returns:
        Real eigenvalues `array`.

    """
    _ = stream
    arr = _as_array(a)
    return array_from_op_value(dec.eigvalsh(arr._tensor, UPLO=UPLO), op_name="linalg.eigvalsh")


def lu(a: ArrayInput, *, stream: StreamOrDevice = None) -> tuple[array, array, array]:
    """Compute the PLU decomposition of a matrix `a`.

    Args:
        a: Input matrix of shape `(..., M, N)` with floating-point dtype.
        stream: Optional execution stream or device.

    Returns:
        Tuple `(P, L, U)` where `P` contains pivot indices, `L` is lower triangular, and `U` is upper triangular.

    Raises:
        ValueError: If `a` is fewer than 2D or has an integer dtype.

    """
    arr = _as_array(a)
    if arr.ndim < 2:
        raise ValueError("LU requires at least 2D array")
    if (
        arr.dtype.value.startswith("int")
        or arr.dtype.value.startswith("uint")
        or arr.dtype == DType.bool_
    ):
        raise ValueError("LU requires float types")
    lu_packed, pivots = lu_factor(arr, stream=stream)
    m, n = arr.shape[-2], arr.shape[-1]
    k = min(m, n)
    eye_k = [[1.0 if r == c else 0.0 for c in range(k)] for r in range(m)]
    l_strict = array_from_op_value(
        pt.tril(lu_packed[..., :m, :k]._tensor, diagonal=-1),
        dtype=arr.dtype,
        op_name="linalg.lu",
    )
    l_mat = l_strict + array(eye_k, dtype=arr.dtype)
    u_mat = array_from_op_value(
        pt.triu(lu_packed[..., :k, :n]._tensor, diagonal=0),
        dtype=arr.dtype,
        op_name="linalg.lu",
    )
    return (pivots, l_mat, u_mat)


def lu_factor(a: ArrayInput, *, stream: StreamOrDevice = None) -> tuple[array, array]:
    """Compute a compact LU factorization `(LU, pivots)` of a matrix `a`.

    Args:
        a: Input matrix of shape `(..., M, N)`.
        stream: Optional execution stream or device.

    Returns:
        Tuple `(LU, pivots)` containing the packed LU matrix and pivot indices.

    """
    _ = stream
    arr = _as_array(a)
    m, n = arr.shape[-2], arr.shape[-1]
    k = min(m, n)
    work = arr.copy()
    row_idx = array_from_op_value(sops.arange(0, m), dtype=int32, op_name="linalg.lu_factor")
    col_idx = array_from_op_value(sops.arange(0, n), dtype=int32, op_name="linalg.lu_factor")
    for step in range(k):
        pivot_val = work[..., step : step + 1, step : step + 1]
        col_ratio = work[..., :, step : step + 1] / pivot_val
        active_rows = (row_idx > step).reshape((1,) * (arr.ndim - 2) + (m, 1))
        multipliers = require_tensor(
            ix.where(active_rows._tensor, col_ratio._tensor, array(0.0, dtype=arr.dtype)._tensor),
            op_name="linalg.lu_factor",
        )
        row_step = work[..., step : step + 1, :]
        active_cols = (col_idx >= step).reshape((1,) * (arr.ndim - 2) + (1, n))
        elim_update = require_tensor(
            ix.where(
                active_cols._tensor,
                (array(multipliers, dtype=arr.dtype) * row_step)._tensor,
                array(0.0, dtype=arr.dtype)._tensor,
            ),
            op_name="linalg.lu_factor",
        )
        u_updated = work - array(elim_update, dtype=arr.dtype)
        is_pivot_col = (col_idx == step).reshape((1,) * (arr.ndim - 2) + (1, n))
        l_col_mask = require_tensor(
            sops.logical_and(active_rows._tensor, is_pivot_col._tensor),
            op_name="linalg.lu_factor",
        )
        work = array_from_op_value(
            ix.where(l_col_mask, multipliers, u_updated._tensor),
            dtype=arr.dtype,
            op_name="linalg.lu_factor",
        )
    piv_ones = array_from_op_value(
        sops.ones(arr.shape[:-2] + (1,)),
        dtype=int32,
        op_name="linalg.lu_factor",
    )
    piv_base = array_from_op_value(
        sops.arange(0, k),
        dtype=int32,
        op_name="linalg.lu_factor",
    ).reshape((1,) * (arr.ndim - 2) + (k,))
    pivots = (piv_ones * piv_base).astype(int32)
    return (work, pivots)


def lu_solve(
    lu_and_piv: ArrayInput | tuple[ArrayInput, ArrayInput],
    b: ArrayInput,
    *,
    stream: StreamOrDevice = None,
) -> array:
    """Solve a linear system given an LU factorization and right-hand side `b`.

    Args:
        lu_and_piv: Factored LU matrix or `(lu, pivots)` tuple.
        b: Right-hand side tensor.
        stream: Optional execution stream or device.

    Returns:
        Solution `array`.

    Raises:
        ValueError: If `lu` has fewer than 2 dimensions or is not square.

    """
    arr_b = _as_array(b)
    if isinstance(lu_and_piv, tuple) and len(lu_and_piv) == 2:
        arr_lu = _as_array(lu_and_piv[0])
        _ = _as_array(lu_and_piv[1])
    else:
        arr_lu = _as_array(lu_and_piv)
    if arr_lu.ndim < 2 or arr_lu.shape[-1] != arr_lu.shape[-2]:
        raise ValueError("lu_solve requires a square LU matrix of at least 2 dimensions")
    n = arr_lu.shape[-1]
    eye_n = array(
        [[1.0 if r == c else 0.0 for c in range(n)] for r in range(n)], dtype=arr_lu.dtype
    )
    l_mat = (
        array_from_op_value(
            pt.tril(arr_lu._tensor, diagonal=-1),
            dtype=arr_lu.dtype,
            op_name="linalg.lu_solve",
        )
        + eye_n
    )
    u_mat = array_from_op_value(
        pt.triu(arr_lu._tensor, diagonal=0),
        dtype=arr_lu.dtype,
        op_name="linalg.lu_solve",
    )
    y = solve_triangular(l_mat, arr_b, upper=False, stream=stream)
    return solve_triangular(u_mat, y, upper=True, stream=stream)


def solve(
    a: ArrayInput,
    b: ArrayInput,
    *,
    stream: StreamOrDevice = None,
) -> array:
    """Solve a linear system of equations `a @ x = b` for `x`.

    Args:
        a: Coefficient square matrix `a`.
        b: Ordinate / right-hand side `b`.
        stream: Optional execution stream or device.

    Returns:
        Solution `array` `x`.

    """
    _ = stream
    arr_a = _as_array(a)
    arr_b = _as_array(b)
    return array_from_op_value(dec.solve(arr_a._tensor, arr_b._tensor), op_name="linalg.solve")


def solve_triangular(
    a: ArrayInput,
    b: ArrayInput,
    *,
    upper: bool = False,
    stream: StreamOrDevice = None,
) -> array:
    """Solve the triangular linear system `a @ x = b` for `x`.

    Args:
        a: Triangular coefficient matrix.
        b: Right-hand side array.
        upper: True if `a` is upper-triangular, False if lower-triangular.
        stream: Optional execution stream or device.

    Returns:
        Solution `array` `x`.

    """
    _ = stream
    arr_a = _as_array(a)
    arr_b = _as_array(b)
    return array_from_op_value(
        dec.solve_triangular(arr_a._tensor, arr_b._tensor, lower=not upper),
        op_name="linalg.solve_triangular",
    )


def det(a: ArrayInput, *, stream: StreamOrDevice = None) -> array:
    """Compute the determinant of a square matrix `a`.

    Args:
        a: Square matrix of shape `(..., M, M)`.
        stream: Optional execution stream or device.

    Returns:
        Determinant `array`.

    Raises:
        ValueError: If `a` is not at least 2D, not square, or has complex dtype.

    """
    _ = stream
    arr = _as_array(a)
    if arr.ndim < 2:
        raise ValueError("det/slogdet requires at least 2D array")
    if arr.shape[-1] != arr.shape[-2]:
        raise ValueError("det/slogdet requires square matrices")
    if "complex" in arr.dtype.value:
        raise ValueError("complex not supported")
    out_dt = arr.dtype if "float" in arr.dtype.value else float32
    return array_from_op_value(dec.det(arr._tensor), dtype=out_dt, op_name="linalg.det")


def slogdet(a: ArrayInput, *, stream: StreamOrDevice = None) -> tuple[array, array]:
    """Compute the sign and natural logarithm of the absolute determinant of `a`.

    Args:
        a: Square matrix of shape `(..., M, M)`.
        stream: Optional execution stream or device.

    Returns:
        Tuple `(sign, logabsdet)`.

    Raises:
        ValueError: If `a` is not at least 2D, not square, or has complex dtype.

    """
    _ = stream
    arr = _as_array(a)
    if arr.ndim < 2:
        raise ValueError("det/slogdet requires at least 2D array")
    if arr.shape[-1] != arr.shape[-2]:
        raise ValueError("det/slogdet requires square matrices")
    if "complex" in arr.dtype.value:
        raise ValueError("complex not supported")
    out_dt = arr.dtype if "float" in arr.dtype.value else float32
    sign_t, logdet_t = require_tensor_pair(dec.slogdet(arr._tensor), op_name="linalg.slogdet")
    return (array(sign_t, dtype=out_dt), array(logdet_t, dtype=out_dt))


def vector_norm(
    x: ArrayInput,
    *,
    axis: AxesLike = None,
    keepdims: bool = False,
    ord: int | float = 2,
    stream: StreamOrDevice = None,
) -> array:
    """Compute the vector norm of an array along `axis`.

    Args:
        x: Input array.
        axis: Axis or sequence of axes along which to compute vector norms (`None` reduces all elements).
        keepdims: If True, retain reduced axes with size one.
        ord: Order of the vector norm (`2`, `1`, `0`, `inf`, `-inf`, or real float).
        stream: Optional execution stream or device.

    Returns:
        Vector norm `array`.

    """
    import zero_mlx.ops as _ops

    arr = _as_array(x)
    axis_arg: int | tuple[int, ...] | None = (
        None if axis is None else (axis if isinstance(axis, int) else tuple(int(i) for i in axis))
    )
    mag = _ops.abs(arr, stream=stream).astype(
        arr.dtype
        if arr.dtype in (DType.float16, DType.bfloat16, DType.float32, DType.float64)
        else float32
    )
    if ord == 2:
        return _ops.sqrt(
            _ops.sum(
                _ops.square(mag, stream=stream), axis=axis_arg, keepdims=keepdims, stream=stream
            ),
            stream=stream,
        )
    if ord == 1:
        return _ops.sum(mag, axis=axis_arg, keepdims=keepdims, stream=stream)
    if ord == 0:
        nz = _ops.not_equal(mag, 0.0, stream=stream).astype(mag.dtype)
        return _ops.sum(nz, axis=axis_arg, keepdims=keepdims, stream=stream)
    if ord == float("inf"):
        return _ops.max(mag, axis=axis_arg, keepdims=keepdims, stream=stream)
    if ord == float("-inf"):
        return _ops.min(mag, axis=axis_arg, keepdims=keepdims, stream=stream)
    ord_f = float(ord)
    powered = _ops.power(mag, ord_f, stream=stream)
    summed = _ops.sum(powered, axis=axis_arg, keepdims=keepdims, stream=stream)
    return _ops.power(summed, 1.0 / ord_f, stream=stream)


def diagonal(
    a: ArrayInput,
    *,
    offset: int = 0,
    stream: StreamOrDevice = None,
) -> array:
    """Extract the diagonal along the last two axes of `a`.

    Args:
        a: Input array with at least two dimensions.
        offset: Offset from the main diagonal.
        stream: Optional execution stream or device.

    Returns:
        Selected diagonals `array` along the last axis.

    Raises:
        ValueError: If `a` has fewer than 2 dimensions.

    """
    import zero_mlx.ops as _ops

    arr = _as_array(a)
    if arr.ndim < 2:
        raise ValueError("linalg.diagonal requires an array with at least 2 dimensions")
    return _ops.diagonal(arr, offset=offset, axis1=-2, axis2=-1, stream=stream)


def trace(
    a: ArrayInput,
    *,
    offset: int = 0,
    dtype: DTypeLike = None,
    stream: StreamOrDevice = None,
) -> array:
    """Sum the diagonal along the last two axes of `a`.

    Args:
        a: Input array with at least two dimensions.
        offset: Offset from the main diagonal.
        dtype: Optional data type of the returned sum.
        stream: Optional execution stream or device.

    Returns:
        Diagonal trace sum `array`.

    Raises:
        ValueError: If `a` has fewer than 2 dimensions.

    """
    import zero_mlx.ops as _ops

    arr = _as_array(a)
    if arr.ndim < 2:
        raise ValueError("linalg.trace requires an array with at least 2 dimensions")
    return _ops.trace(arr, offset=offset, axis1=-2, axis2=-1, dtype=dtype, stream=stream)


def matmul(a: ArrayInput, b: ArrayInput, *, stream: StreamOrDevice = None) -> array:
    """Perform matrix multiplication of `a` and `b` (`mlx.core.linalg.matmul` alias).

    Args:
        a: First input array.
        b: Second input array.
        stream: Optional execution stream or device.

    Returns:
        Matrix product `array`.

    """
    import zero_mlx.ops as _ops

    return _ops.matmul(a, b, stream=stream)


def matrix_transpose(a: ArrayInput, *, stream: StreamOrDevice = None) -> array:
    """Transpose the last two dimensions of `a` (`mlx.core.linalg.matrix_transpose` alias).

    Args:
        a: Input array with at least two dimensions.
        stream: Optional execution stream or device.

    Returns:
        Matrix-transposed `array`.

    """
    import zero_mlx.ops as _ops

    return _ops.matrix_transpose(a, stream=stream)


def outer(a: ArrayInput, b: ArrayInput, *, stream: StreamOrDevice = None) -> array:
    """Compute the outer product of two arrays (`mlx.core.linalg.outer` alias).

    Args:
        a: First input array.
        b: Second input array.
        stream: Optional execution stream or device.

    Returns:
        Outer product `array`.

    """
    import zero_mlx.ops as _ops

    return _ops.outer(a, b, stream=stream)


def tensordot(
    a: ArrayInput,
    b: ArrayInput,
    axes: int | Sequence[Sequence[int]] = 2,
    *,
    stream: StreamOrDevice = None,
) -> array:
    """Compute the tensor dot product along `axes` (`mlx.core.linalg.tensordot` alias).

    Args:
        a: First input array.
        b: Second input array.
        axes: Number of axes or pair of axis sequences to contract over.
        stream: Optional execution stream or device.

    Returns:
        Tensor dot product `array`.

    """
    import zero_mlx.ops as _ops

    return _ops.tensordot(a, b, axes=axes, stream=stream)


def vecdot(
    a: ArrayInput,
    b: ArrayInput,
    axis: int = -1,
    *,
    stream: StreamOrDevice = None,
) -> array:
    """Compute the vector dot product along `axis` (`mlx.core.linalg.vecdot` alias).

    Args:
        a: First input array.
        b: Second input array.
        axis: Axis over which to compute the dot product.
        stream: Optional execution stream or device.

    Returns:
        Vector dot product `array`.

    """
    import zero_mlx.ops as _ops

    return _ops.vecdot(a, b, axis=axis, stream=stream)


__all__ = [
    "cholesky",
    "cholesky_inv",
    "cross",
    "det",
    "diagonal",
    "eig",
    "eigh",
    "eigvals",
    "eigvalsh",
    "inv",
    "lu",
    "lu_factor",
    "lu_solve",
    "matmul",
    "matrix_norm",
    "matrix_transpose",
    "norm",
    "outer",
    "pinv",
    "qr",
    "slogdet",
    "solve",
    "solve_triangular",
    "svd",
    "tensordot",
    "trace",
    "tri_inv",
    "vecdot",
    "vector_norm",
]
