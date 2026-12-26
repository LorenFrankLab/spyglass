"""Phase and power of band-filtered signals."""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert


def analytic_signal(data, segment_bounds: np.ndarray) -> np.ndarray:
    """Compute the analytic signal of each segment, one electrode at a time.

    It is wrong near the ends of a segment, even where the signal itself is
    right. Leave out the edge margin of the band filter there.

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
    out = np.empty(data.shape, dtype=np.complex128)
    for column in range(data.shape[1]):
        signal = np.asarray(data[:, column], dtype=np.float64)
        for a, b in segment_bounds:
            out[a:b, column] = hilbert(signal[a:b])
    return out


def signal_phase(analytic: np.ndarray) -> np.ndarray:
    """Phase in radians from 0 to 2 pi, where 0 is the lowest point of the wave.

    Parameters
    ----------
    analytic : np.ndarray of complex, shape (n_time, n_electrodes)

    Returns
    -------
    np.ndarray, shape (n_time, n_electrodes)
    """
    return np.angle(analytic) + np.pi


def signal_power(analytic: np.ndarray) -> np.ndarray:
    """Squared amplitude, in the squared units of the signal.

    Parameters
    ----------
    analytic : np.ndarray of complex, shape (n_time, n_electrodes)

    Returns
    -------
    np.ndarray, shape (n_time, n_electrodes)
    """
    return np.abs(analytic) ** 2
