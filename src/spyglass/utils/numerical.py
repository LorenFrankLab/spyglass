"""Validators for numerical function arguments.

Each validator returns a checked int, float, or NumPy array, or raises a
``ValueError`` whose message starts with ``name``. Booleans never count as
numbers. No validator sorts, deduplicates, or repairs values, so a result
stays aligned with any array the caller pairs it with. The finite validators
convert to float64, which rounds an integer beyond ``2**53`` to the nearest
float64.

An array that already has the returned dtype is returned as is, without a
copy, so the result shares memory with the input.

An integer or float array is checked with array operations. An object array
or any other sequence is checked element by element in Python, which is slow
for a large input.
"""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike

_INT64 = np.iinfo(np.int64)
_BOOLS = (bool, np.bool_)


def integer_scalar(
    value: object, *, name: str, nonnegative: bool = False
) -> int:
    """Require a native integer representable by the storage int64 dtype.

    Parameters
    ----------
    value : object
        Python or NumPy integer. Floats are rejected, even integral ones
        such as ``1.0``.
    name : str
        Label for the value at the start of the error message.
    nonnegative : bool, optional
        If True, reject negative values. Default False.

    Returns
    -------
    int
        ``value`` as a Python int.
    """
    if not isinstance(value, Integral) or isinstance(value, _BOOLS):
        raise ValueError(f"{name} must be an integer; got {value!r}.")
    result = int(value)
    if result < _INT64.min or result > _INT64.max:
        raise ValueError(f"{name} must fit in int64; got {value!r}.")
    if nonnegative and result < 0:
        raise ValueError(f"{name} must be nonnegative; got {value!r}.")
    return result


def _array(values, *, name):
    """Return ``values`` as an array whose elements NumPy has not coerced.

    Only a NumPy array has a dtype of its own. For any other input NumPy
    infers one, turning a boolean beside a number into a number and an
    integer beside a float into a float, so that input comes back as an
    object array of the original elements.
    """
    try:
        array = np.asarray(values)  # also refuses ragged input
        if isinstance(values, np.ndarray):
            return array
        return np.asarray(values, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numerical array.") from exc


def integer_vector(
    values: ArrayLike, *, name: str, nonnegative: bool = False
) -> np.ndarray:
    """Return a 1D int64 vector without lossy conversion or reordering.

    An empty float64 array is valid, because that is the dtype of
    ``np.array([])``. An empty array of any other dtype follows the rule for
    ``values``.

    Parameters
    ----------
    values : array_like, shape (n_values,)
        Integers that fit in int64. A NumPy array needs an integer dtype.
        Each element of an object array or other sequence is checked with
        `integer_scalar`.
    name : str
        Label for the values at the start of the error message.
    nonnegative : bool, optional
        If True, reject negative values. Default False.

    Returns
    -------
    np.ndarray, shape (n_values,)
        int64 values in input order, duplicates kept. An int64 array is
        returned as is, not copied.
    """
    array = _array(values, name=name)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional integer array.")
    if array.dtype.kind == "O":  # NumPy object
        return np.asarray(
            [
                integer_scalar(value, name=name, nonnegative=nonnegative)
                for value in array.tolist()
            ],
            dtype=np.int64,
        )
    # ``np.array([])`` is float64, so an empty float64 array says nothing
    # about what its values would have been.
    if array.dtype == np.float64 and not array.size:
        return np.empty(0, dtype=np.int64)
    if array.dtype.kind not in "iu":  # not integer, signed or unsigned
        raise ValueError(
            f"{name} must contain integers, without booleans or rounding."
        )
    if array.dtype.kind == "u" and np.any(array > np.uint64(_INT64.max)):
        raise ValueError(f"{name} must fit in int64.")
    result = array.astype(np.int64, copy=False)
    if nonnegative and np.any(result < 0):
        raise ValueError(f"{name} must contain nonnegative integers.")
    return result


def _is_real_type(kind):
    """Whether ``kind`` is a real-number type other than a boolean."""
    return issubclass(kind, Real) and not issubclass(kind, _BOOLS)


def finite_scalar(
    value: object,
    *,
    name: str,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    """Require a finite real scalar, with optional sign constraints.

    Parameters
    ----------
    value : object
        Python or NumPy integer or float. Strings, complex numbers, and
        arrays are rejected.
    name : str
        Label for the value at the start of the error message.
    positive : bool, optional
        If True, reject values ``<= 0``. Default False.
    nonnegative : bool, optional
        If True, reject values ``< 0``. Default False.

    Returns
    -------
    float
        ``value`` as a Python float.
    """
    if not _is_real_type(type(value)):
        raise ValueError(f"{name} must be a finite real scalar.")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real scalar.") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    if positive and result <= 0:
        raise ValueError(f"{name} must be positive.")
    if nonnegative and result < 0:
        raise ValueError(f"{name} must be nonnegative.")
    return result


def _finite_array(array, *, name):
    """Convert the result of `_array` to finite float64."""
    not_real = f"{name} must contain finite real numbers."
    not_finite = f"{name} must contain only finite values."
    if array.dtype.kind == "O":  # NumPy object
        if not all(map(_is_real_type, set(map(type, array.ravel().tolist())))):
            raise ValueError(not_real)
        try:
            result = array.astype(np.float64)
        except OverflowError as exc:
            raise ValueError(not_finite) from exc
    elif array.dtype.kind in "iuf":  # integer or float
        with np.errstate(over="ignore", invalid="ignore"):
            result = array.astype(np.float64, copy=False)
    else:
        raise ValueError(not_real)
    if not np.all(np.isfinite(result)):
        raise ValueError(not_finite)
    return result


def finite_vector(values: ArrayLike, *, name: str) -> np.ndarray:
    """Return a finite float64 1D vector, preserving order and duplicates.

    Order and duplicates are kept because callers pair the result by
    position with another array, such as spike times with sample indices.

    Parameters
    ----------
    values : array_like, shape (n_values,)
        Real values. A NumPy array needs an integer, float, or object dtype.
    name : str
        Label for the values at the start of the error message.

    Returns
    -------
    np.ndarray, shape (n_values,)
        float64 values in input order. A float64 array is returned as is,
        not copied.
    """
    array = _array(values, name=name)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")
    return _finite_array(array, name=name)


def finite_intervals(values: ArrayLike, *, name: str) -> np.ndarray:
    """Return finite float64 ``(n, 2)`` intervals without sorting or merging.

    A zero-length interval is valid. An interval with ``stop < start`` is
    not. An empty 1D input such as ``[]`` comes back with shape ``(0, 2)``.

    Parameters
    ----------
    values : array_like, shape (n_intervals, 2)
        ``[start, stop]`` rows. A NumPy array needs an integer, float, or
        object dtype.
    name : str
        Label for the intervals at the start of the error message.

    Returns
    -------
    np.ndarray, shape (n_intervals, 2)
        float64 intervals in input order. A float64 array is returned as is,
        not copied.
    """
    array = _array(values, name=name)
    if array.ndim == 1 and not array.size:
        array = array.reshape(0, 2)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} must have shape (n, 2).")
    result = _finite_array(array, name=name)
    if np.any(result[:, 1] < result[:, 0]):
        raise ValueError(f"{name} stop must be greater than or equal to start.")
    return result
