"""Design zero-phase FIR filters and apply them in bounded memory."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from spyglass.common import _fir_filter as fir
from spyglass.lfp.v2.time_segments import OutputGrid

# The edge margin ends where the remaining filter weights add up to less than
# this fraction of the total.
MARGIN_TAIL_FRACTION = 0.1

# Largest accepted difference between the true and requested output rates. Not
# measured: it only has to allow for recording rates that are not quite round.
MAX_RATE_ERROR = 0.05

_SPLINE_POWER = 2


@dataclass(frozen=True)
class FilterPlan:
    """A filter designed for some data, and how far to downsample its output.

    Make it with ``plan_filter``.

    Parameters
    ----------
    edges_hz : sequence of float
        Frequencies as in ``design_filter``.
    sampling_rate : float
        Rate of the data to be filtered, in Hz.
    coefficients : np.ndarray, shape (n_taps,)
        From ``design_filter``.
    margin_samples : int
        From ``edge_margin_samples``.
    decimation : int
        Number of input samples per kept sample.
    output_rate : float
        True output rate in Hz, not rounded.
    """

    edges_hz: Sequence[float]
    sampling_rate: float
    coefficients: np.ndarray
    margin_samples: int
    decimation: int
    output_rate: float

    @property
    def margin_s(self) -> float:
        """Edge margin in seconds."""
        return self.margin_samples / self.sampling_rate

    def describe(self) -> str:
        """Say in words how a series was filtered, to store with it."""
        edges_hz = self.edges_hz
        if len(edges_hz) == 2:
            kind = "lowpass"
            edges = f"pass {edges_hz[0]} Hz, stop {edges_hz[1]} Hz"
        else:
            kind = "bandpass"
            edges = (
                f"stop {edges_hz[0]} Hz, pass {edges_hz[1]} to {edges_hz[2]} "
                f"Hz, stop {edges_hz[3]} Hz"
            )
        return (
            f"Zero-phase linear-phase FIR {kind} filter: {edges}, "
            f"{len(self.coefficients)} taps, designed for "
            f"{self.sampling_rate} Hz. Applied to each stretch without time "
            "gaps on its own, with its first and last samples repeated beyond "
            f"its ends. Samples kept: 1 of every {self.decimation}."
        )


def plan_filter(
    edges_hz: Sequence[float], sampling_rate: float, target_rate: float | None
) -> FilterPlan:
    """Design a filter for the rate of the data and choose the output rate.

    Parameters
    ----------
    edges_hz : sequence of float
        Frequencies as in ``design_filter``.
    sampling_rate : float
        True rate of the data to be filtered, in Hz.
    target_rate : float or None
        Requested output rate in Hz. None keeps every sample.

    Returns
    -------
    FilterPlan

    Raises
    ------
    ValueError
        As ``plan_decimation`` and ``design_filter`` do.
    """
    decimation, output_rate = plan_decimation(
        sampling_rate, target_rate, edges_hz
    )
    coefficients = design_filter(edges_hz, sampling_rate)
    return FilterPlan(
        edges_hz=edges_hz,
        sampling_rate=sampling_rate,
        coefficients=coefficients,
        margin_samples=edge_margin_samples(coefficients),
        decimation=decimation,
        output_rate=output_rate,
    )


def filter_and_decimate(
    source,
    coefficients: np.ndarray,
    grid: OutputGrid,
    *,
    chunk_samples: int = 300_000,
    out=None,
):
    """Filter each piece of the output grid without shifting it in time.

    Inside a segment the filter sees the real neighbouring samples, also those
    outside the requested interval. Beyond the ends of a segment it sees the
    segment's first or last sample repeated.

    Parameters
    ----------
    source : MicrovoltSource or BandSource
        Signal of shape (n_time, n_electrodes), read in blocks as float64.
    coefficients : np.ndarray, shape (n_taps,)
        Symmetric filter coefficients.
    grid : OutputGrid
        Samples to keep.
    chunk_samples : int, optional
        Number of input samples filtered at once. This sets the peak memory and
        does not change the output.
    out : array-like, shape (grid.n_samples, n_electrodes), optional
        Array to fill, such as an h5py dataset. By default a new float32 array.

    Returns
    -------
    array-like, shape (grid.n_samples, n_electrodes)
        ``out``, in the units of ``source``.
    """
    if chunk_samples < 1:
        raise ValueError(f"chunk_samples must be positive, not {chunk_samples}")
    if out is None:
        out = np.empty((grid.n_samples, source.n_electrodes), dtype=np.float32)

    half = fir.group_delay(coefficients)
    step = grid.decimation
    n_kept = max(1, chunk_samples // step)
    for segment, (start, stop), (written, _) in zip(
        grid.segment_bounds, grid.sample_bounds, grid.output_bounds
    ):
        for first in range(start, stop, n_kept * step):
            n_out = min(n_kept, (stop - 1 - first) // step + 1)
            last = first + (n_out - 1) * step
            read_start = max(first - half, segment[0])
            read_stop = min(last + half + 1, segment[1])
            block = np.pad(
                source.read(read_start, read_stop),
                (
                    (read_start - (first - half), last + half + 1 - read_stop),
                    (0, 0),
                ),
                mode="edge",
            )
            out[written : written + n_out] = fir.filter_data_fir(
                block,
                coefficients,
                axis=0,
                output_index_bounds=[2 * half, 2 * half + last - first + 1],
                decimation_factor=step,
            )
            written += n_out
    return out


def design_filter(
    edges_hz: Sequence[float], sampling_rate: float
) -> np.ndarray:
    """Design a symmetric filter for the rate of the data.

    Parameters
    ----------
    edges_hz : sequence of float
        ``(pass, stop)`` for a lowpass filter, or
        ``(low_stop, low_pass, high_pass, high_stop)`` for a bandpass filter.
    sampling_rate : float
        True rate of the data to be filtered, in Hz.

    Returns
    -------
    np.ndarray, shape (n_taps,)
        Filter coefficients. The number of taps is odd.

    Raises
    ------
    ValueError
        If the edges are not valid, or not below half the sampling rate.
    """
    check_filter_edges(edges_hz)
    if edges_hz[-1] >= sampling_rate / 2:
        raise ValueError(
            f"The highest filter frequency ({edges_hz[-1]} Hz) must be below "
            f"half the sampling rate ({sampling_rate / 2} Hz). Choose "
            "parameters with lower frequencies"
        )
    # The wider one would leave the filter too weak on its narrow side.
    transition_width = np.min(np.diff(edges_hz)[::2])
    return fir.firdesign(
        fir.estimate_taps(sampling_rate, transition_width),
        edges_hz,
        [1, 0] if len(edges_hz) == 2 else [0, 1, 1, 0],
        sampling_freq=sampling_rate,
        spline_power=_SPLINE_POWER,
    )


def edge_margin_samples(coefficients: np.ndarray) -> int:
    """Return how far the end of the data disturbs the filter output.

    The disturbance fades out rather than stopping there. Samples just outside
    the margin can still be off by a few tenths of the band's standard
    deviation: at most 0.12 for ripple, 0.22 for theta and 0.46 for delta, over
    200 simulated cuts.

    Parameters
    ----------
    coefficients : np.ndarray, shape (n_taps,)
        Symmetric filter coefficients.

    Returns
    -------
    int
        Smallest distance, in samples of the filter's input, such that the
        absolute coefficients at that distance from the centre and beyond add
        up to less than 10% of the total.
    """
    weights = np.abs(coefficients)
    centre = fir.group_delay(coefficients)
    by_distance = weights[centre:] + weights[centre::-1]
    by_distance[0] = weights[centre]
    tail = np.cumsum(by_distance[::-1])[::-1]
    # The last entry stands for a distance past the end of the filter.
    is_small = np.r_[tail < MARGIN_TAIL_FRACTION * weights.sum(), True]
    return int(np.argmax(is_small))


def plan_decimation(
    sampling_rate: float,
    target_rate: float | None,
    edges_hz: Sequence[float],
) -> tuple[int, float]:
    """Choose the decimation factor and check that the filter allows it.

    Parameters
    ----------
    sampling_rate : float
        True rate of the data, in Hz.
    target_rate : float or None
        Requested output rate in Hz. None keeps every sample.
    edges_hz : sequence of float
        Frequencies of the filter; the last two are its upper pass and stop.

    Returns
    -------
    decimation : int
        Number of input samples per output sample.
    output_rate : float
        True output rate in Hz, not rounded.

    Raises
    ------
    ValueError
        If the output rate is more than 5% from the target, or if frequencies
        that the filter lets through would alias into its passband.
    """
    if target_rate is None:
        target_rate = sampling_rate
    decimation = max(1, round(sampling_rate / target_rate))
    output_rate = sampling_rate / decimation
    if abs(output_rate - target_rate) > MAX_RATE_ERROR * target_rate:
        raise ValueError(
            f"Cannot reach {target_rate} Hz from {sampling_rate} Hz by "
            f"whole-number downsampling. The nearest rate is {output_rate} Hz. "
            "Choose parameters with a target_sampling_rate near that"
        )
    pass_hz, stop_hz = edges_hz[-2:]
    if stop_hz > output_rate - pass_hz:
        raise ValueError(
            f"At {output_rate} Hz, frequencies up to {stop_hz} Hz would alias "
            f"into the passband (up to {pass_hz} Hz). Lower the upper stop "
            f"frequency to {output_rate - pass_hz} Hz, or raise the output rate"
        )
    return decimation, output_rate


def check_filter_edges(edges_hz: Sequence[float]) -> None:
    """Raise unless the edges describe a lowpass or a bandpass filter.

    Parameters
    ----------
    edges_hz : sequence of float
        ``(pass, stop)`` for a lowpass filter, or
        ``(low_stop, low_pass, high_pass, high_stop)`` for a bandpass filter.

    Raises
    ------
    ValueError
        If there are not 2 or 4 edges, or they are not positive, finite and
        strictly increasing.
    """
    edges = np.asarray(edges_hz, dtype=float)
    if edges.shape not in ((2,), (4,)):
        raise ValueError(
            "Give 2 frequencies for a lowpass filter (pass, stop) or 4 for a "
            f"bandpass filter (low stop, low pass, high pass, high stop), not "
            f"{edges_hz}"
        )
    if not (
        np.all(np.isfinite(edges))
        and edges[0] > 0
        and np.all(np.diff(edges) > 0)
    ):
        raise ValueError(
            f"Filter frequencies must be positive and increasing, not {edges_hz}"
        )
