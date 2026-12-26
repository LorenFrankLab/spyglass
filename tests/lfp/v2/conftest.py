from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import oaconvolve

RAW_RATE = 30_000


@pytest.fixture(scope="session")
def v2(lfp):
    """Modules under test, imported once the test database is running."""
    from spyglass.lfp.v2 import (
        analytic,
        artifacts,
        filtering,
        sources,
        time_segments,
        valid_times,
    )

    return SimpleNamespace(
        analytic=analytic,
        artifacts=artifacts,
        filtering=filtering,
        sources=sources,
        segments=time_segments,
        valid=valid_times,
    )


@pytest.fixture(scope="session")
def design_reference():
    """Filter design written out from the vendored functions."""
    from spyglass.common import _fir_filter as fir

    def design(edges, rate):
        width = (edges[-1] - edges[-2] + edges[1] - edges[0]) / 2
        gains = {2: [1, 0], 4: [0, 1, 1, 0]}[len(edges)]
        return fir.firdesign(
            fir.estimate_taps(rate, width),
            edges,
            gains,
            sampling_freq=rate,
            spline_power=2,
        )

    return design


@pytest.fixture(scope="session")
def filter_with_padding():
    """Filter one segment on its own with its edge samples repeated."""

    def run(x, coefficients):
        half = len(coefficients) // 2
        padded = np.pad(x, ((half, half), (0, 0)), mode="edge")
        return oaconvolve(padded, coefficients[:, None], mode="valid", axes=0)

    return run


@pytest.fixture(scope="session")
def make_lfp_like():
    """Random signal with a 1/f spectrum and an offset, in microvolts."""

    def make(seed, n_time, n_electrodes, rate=RAW_RATE, std=150.0):
        rng = np.random.default_rng(seed)
        freq = np.fft.rfftfreq(n_time, 1 / rate)
        amplitude = np.where(freq > 0, 1 / np.maximum(freq, 0.5), 0)[:, None]
        shape = (len(freq), n_electrodes)
        spectrum = amplitude * (
            rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        )
        x = np.fft.irfft(spectrum, n_time, axis=0)
        return std * x / x.std(axis=0) + 300

    return make


@pytest.fixture(scope="session")
def as_source(v2):
    """Wrap an array that is already in microvolts."""

    def wrap(data, electrode_ids=None):
        n = data.shape[1]
        ids = np.arange(n) if electrode_ids is None else electrode_ids
        return v2.sources.MicrovoltSource(
            data=data,
            electrode_ids=np.asarray(ids),
            columns=np.arange(n),
            gain=np.ones(n),
            offset=0.0,
        )

    return wrap


@pytest.fixture(scope="session")
def make_segments(v2):
    """Segments and timestamps from segment lengths, one second apart."""

    def make(lengths, rate=1000.0):
        stops = np.cumsum(lengths)
        starts = stops - lengths
        times = np.concatenate(
            [
                i + np.arange(a, b) / rate
                for i, (a, b) in enumerate(zip(starts, stops))
            ]
        )
        bounds = np.column_stack([starts, stops])
        segments = v2.segments.TimeSegments(
            bounds=bounds,
            times=np.column_stack([times[starts], times[stops - 1]]),
            sampling_rate=rate,
        )
        return times, segments

    return make
