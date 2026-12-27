"""Analytic signal, phase and power of band-filtered signals.

Each is wrong near the ends of a segment, even where the band itself is right.
Leave out the edge margin of the band filter there.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.signal import hilbert


def analytic_signal(data, segment_bounds: np.ndarray) -> np.ndarray:
    """Compute the analytic signal of each segment, one electrode at a time.

    Parameters
    ----------
    data : array-like, shape (n_time, n_electrodes)
        Band-filtered signal, with no NaN. May be an h5py dataset.
    segment_bounds : np.ndarray, shape (n_segments, 2)
        Bounds of the stored segments, which together cover every sample. Use
        whole segments, not the stretches between artifacts.

    Returns
    -------
    np.ndarray of complex, shape (n_time, n_electrodes)
    """
    return _transform(data, segment_bounds, np.asarray, np.complex128)


def signal_phase(data, segment_bounds: np.ndarray) -> np.ndarray:
    """Phase in radians from 0 to 2 pi, where 0 is the lowest point of the wave.

    Parameters
    ----------
    data, segment_bounds
        As for ``analytic_signal``.

    Returns
    -------
    np.ndarray, shape (n_time, n_electrodes)
    """
    return _transform(
        data, segment_bounds, lambda x: np.angle(x) + np.pi, np.float64
    )


def signal_power(data, segment_bounds: np.ndarray) -> np.ndarray:
    """Squared amplitude, in the squared units of the signal.

    Parameters
    ----------
    data, segment_bounds
        As for ``analytic_signal``.

    Returns
    -------
    np.ndarray, shape (n_time, n_electrodes)
    """
    return _transform(
        data, segment_bounds, lambda x: np.abs(x) ** 2, np.float64
    )


def _transform(
    data,
    segment_bounds: np.ndarray,
    convert: Callable[[np.ndarray], np.ndarray],
    dtype: type,
) -> np.ndarray:
    """Convert the analytic signal of one electrode and segment at a time.

    The complex values of all electrodes would need twice the memory of their
    phase, on top of it.
    """
    out = np.empty(data.shape, dtype=dtype)
    for column in range(data.shape[1]):
        signal = np.asarray(data[:, column], dtype=np.float64)
        for a, b in segment_bounds:
            out[a:b, column] = convert(hilbert(signal[a:b]))
    return out
