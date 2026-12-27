"""Split a recording at time gaps and choose which samples to store.

Everything here works on sample indices as half-open ``[start, stop)`` bounds.
``Interval`` works on times and does not know about gaps. A gap of a few raw
samples does not show in 1 kHz timestamps, so windows and merged artifacts would
reach across it.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np

# A step between timestamps longer than this many samples is a gap. ``Raw``
# uses the same value for its valid times.
GAP_THRESHOLD_SAMPLES = 1.75

_N_RATE_ESTIMATE = 1_000_000
_TIME_CHUNK = 5_000_000

# Samples to follow a segment beyond shortened valid times. Longer than the edge
# margin of any filter with a transition of 0.2 Hz or more at 30 kHz.
_LOOK_AROUND = 100_000


@dataclass(frozen=True)
class RegularTimestamps:
    """Timestamps of a series that stores only a rate, computed when indexed.

    Parameters
    ----------
    n_samples : int
        Number of samples in the series.
    sampling_rate : float
        Samples per second.
    starting_time : float, optional
        Time of the first sample, in seconds.
    """

    n_samples: int
    sampling_rate: float
    starting_time: float = 0.0

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, item: int | slice) -> float | np.ndarray:
        if isinstance(item, slice):
            index = np.arange(*item.indices(self.n_samples))
        else:
            index = range(self.n_samples)[item]
        return self.starting_time + index / self.sampling_rate


@dataclass(frozen=True)
class TimeSegments:
    """Stretches of a recording without time gaps.

    Parameters
    ----------
    bounds : np.ndarray, shape (n_segments, 2)
        First sample of each segment and one past its last sample.
    times : np.ndarray, shape (n_segments, 2)
        Times of the first and last sample of each segment, in seconds.
    sampling_rate : float
        Mean rate within segments, in Hz, not rounded.
    """

    bounds: np.ndarray
    times: np.ndarray
    sampling_rate: float


@dataclass(frozen=True)
class OutputGrid:
    """Which input samples are kept after filtering.

    Each piece is a run of evenly spaced input samples from one segment. The
    spacing is counted from the first sample of the segment, so any two
    requests keep the same samples where they overlap.

    Parameters
    ----------
    segment_bounds : np.ndarray, shape (n_pieces, 2)
        Input bounds of the segment that each piece lies in.
    sample_bounds : np.ndarray, shape (n_pieces, 2)
        First kept input sample of each piece and one past the last kept one.
    decimation : int
        Number of input samples per kept sample.
    """

    segment_bounds: np.ndarray
    sample_bounds: np.ndarray
    decimation: int

    @property
    def output_bounds(self) -> np.ndarray:
        """Bounds of each piece in the stored output, shape (n_pieces, 2)."""
        start, stop = self.sample_bounds.T
        ends = np.cumsum((stop - 1 - start) // self.decimation + 1)
        return np.column_stack([np.r_[0, ends[:-1]], ends])

    @property
    def n_samples(self) -> int:
        """Number of kept samples."""
        return int(self.output_bounds[-1, 1])

    def input_indices(self) -> np.ndarray:
        """Input index of every kept sample, shape (n_samples,)."""
        return np.concatenate(
            [np.arange(a, b, self.decimation) for a, b in self.sample_bounds]
        )

    def read_timestamps(self, timestamps) -> np.ndarray:
        """Read the original timestamp of every kept sample.

        Parameters
        ----------
        timestamps : array-like, shape (n_input,)
            Timestamps of the input. May be on disk.

        Returns
        -------
        np.ndarray, shape (n_samples,)
        """
        # A stepped read of an h5py dataset is far slower than a plain one.
        step = _TIME_CHUNK - _TIME_CHUNK % self.decimation or self.decimation
        # Without a copy, each piece would keep all that was read in memory.
        return np.concatenate(
            [
                timestamps[start : min(start + step, b)][
                    :: self.decimation
                ].copy()
                for a, b in self.sample_bounds
                for start in range(a, b, step)
            ]
        )


def get_timestamps(series):
    """Return the timestamps of an NWB time series, whichever way it has them.

    Parameters
    ----------
    series : pynwb.TimeSeries
        Series with either ``timestamps`` or ``rate`` and ``starting_time``.

    Returns
    -------
    array-like, shape (n_time,)
        The stored timestamps, still on disk if the file is open, or a
        ``RegularTimestamps``.
    """
    if series.timestamps is not None:
        return series.timestamps
    return RegularTimestamps(
        n_samples=series.data.shape[0],
        sampling_rate=float(series.rate),
        starting_time=float(series.starting_time),
    )


def check_raw_valid_times(timestamps, raw_valid_times: np.ndarray) -> None:
    """Refuse raw valid times that ignore the ``starting_time`` of the file.

    ``Raw`` writes ``[[0, duration]]`` for a file that stores a rate, even when
    the recording starts at another time. Intervals chosen from those valid
    times would select the wrong samples. Valid times that were shortened
    afterwards are accepted if they lie inside the recording.

    Parameters
    ----------
    timestamps : array-like, shape (n_time,)
        Timestamps of the raw series, from ``get_timestamps``.
    raw_valid_times : np.ndarray, shape (n_intervals, 2)
        Valid times stored for the raw series, in seconds.

    Raises
    ------
    ValueError
        If the file stores a rate and the valid times fit a recording that
        starts at 0 s, but not this one.
    """
    if not isinstance(timestamps, RegularTimestamps):
        return
    start = timestamps.starting_time
    step = 1 / timestamps.sampling_rate
    duration = len(timestamps) * step
    first, last = np.min(raw_valid_times), np.max(raw_valid_times)

    def fits(recording_start: float) -> bool:
        return (
            first >= recording_start - step
            and last <= recording_start + duration + step
        )

    if fits(0) and not fits(start):
        stop = start + duration
        raise ValueError(
            f"The raw data run from {start} to {stop} s, but their valid times "
            f"({first} to {last} s) ignore the starting_time of the file. Set "
            "the valid_times of 'raw data valid times' in IntervalList to "
            f"[[{start}, {stop}]], and shift any interval made from it by "
            f"{start} s"
        )


def find_segments(
    timestamps, *, chunk_samples: int = _TIME_CHUNK
) -> TimeSegments:
    """Split a recording at time gaps and measure its true rate.

    Parameters
    ----------
    timestamps : array-like, shape (n_time,)
        Sample times in seconds. May be on disk, or a ``RegularTimestamps``.
    chunk_samples : int, optional
        Number of timestamps held in memory at once.

    Returns
    -------
    TimeSegments

    Raises
    ------
    ValueError
        If the timestamps do not strictly increase, or if no two of them are
        close enough to measure a rate.
    """
    n_time = len(timestamps)
    if isinstance(timestamps, RegularTimestamps):
        return TimeSegments(
            bounds=np.array([[0, n_time]]),
            times=np.array([[timestamps[0], timestamps[n_time - 1]]]),
            sampling_rate=timestamps.sampling_rate,
        )
    if n_time < 2:
        raise ValueError(
            f"Need at least 2 timestamps to find the rate, got {n_time}"
        )

    longest_step = GAP_THRESHOLD_SAMPLES * _nominal_step(timestamps)
    gap_starts = []
    for start in range(0, n_time - 1, chunk_samples):
        # One extra sample, so the step between two chunks is checked too.
        steps = np.diff(timestamps[start : start + chunk_samples + 1])
        not_increasing = np.flatnonzero(~(steps > 0))
        if len(not_increasing):
            raise ValueError(
                "Timestamps must increase, but they do not after sample "
                f"{start + not_increasing[0]}"
            )
        gap_starts.append(start + 1 + np.flatnonzero(steps > longest_step))

    edges = np.r_[0, np.concatenate(gap_starts), n_time]
    return _measure_segments(
        timestamps, np.column_stack([edges[:-1], edges[1:]])
    )


def segments_from_valid_times(
    timestamps, valid_times: np.ndarray
) -> TimeSegments:
    """Find segments from stored valid times, reading few timestamps.

    ``Raw`` splits its valid times at every gap, so the segments are looked up
    instead of searched for. Valid times that were shortened afterwards end
    inside a segment, which is then followed up to its gap, or as far as
    matters to a filter.

    Parameters
    ----------
    timestamps : array-like, shape (n_time,)
        Sample times in seconds. May be on disk, or a ``RegularTimestamps``.
    valid_times : np.ndarray, shape (n_intervals, 2)
        Valid times of the raw data, in seconds.

    Returns
    -------
    TimeSegments
        As from ``find_segments``, but without the parts of the recording that
        are far from any valid time.

    Raises
    ------
    ValueError
        If no sample is valid, or if no two of them are close enough to
        measure a rate.
    """
    if isinstance(timestamps, RegularTimestamps):
        return find_segments(timestamps)
    longest_step = GAP_THRESHOLD_SAMPLES * _nominal_step(timestamps)
    n_time = len(timestamps)

    bounds = []
    for t_start, t_stop in valid_times[np.argsort(valid_times[:, 0])]:
        start = bisect_left(timestamps, t_start)
        stop = bisect_right(timestamps, t_stop)
        if start == stop:
            continue
        # Usually the neighbouring sample is across a gap.
        if start and timestamps[start] - timestamps[start - 1] <= longest_step:
            first = max(start - _LOOK_AROUND, 0)
            steps = np.diff(timestamps[first : start + 1])
            gaps = np.flatnonzero(steps > longest_step)
            start = first + gaps[-1] + 1 if len(gaps) else first
        if (
            stop < n_time
            and timestamps[stop] - timestamps[stop - 1] <= longest_step
        ):
            last = min(stop + _LOOK_AROUND, n_time)
            steps = np.diff(timestamps[stop - 1 : last])
            gaps = np.flatnonzero(steps > longest_step)
            stop = stop + gaps[0] if len(gaps) else last
        if bounds and start < bounds[-1][1]:
            bounds[-1][1] = max(stop, bounds[-1][1])
        else:
            bounds.append([start, stop])
    if not bounds:
        raise ValueError("The raw data have no sample in their valid times")
    return _measure_segments(timestamps, np.array(bounds))


def _measure_segments(timestamps, bounds: np.ndarray) -> TimeSegments:
    """Look up the times of segments and their mean rate."""
    times = bounds_to_times(timestamps, bounds)
    n_steps = np.sum(bounds[:, 1] - bounds[:, 0] - 1)
    if n_steps == 0:
        raise ValueError("Every timestamp is next to a gap: cannot find a rate")
    return TimeSegments(
        bounds=bounds,
        times=times,
        sampling_rate=float(n_steps / np.sum(times[:, 1] - times[:, 0])),
    )


def _nominal_step(timestamps) -> float:
    """Typical time between neighbouring samples, from the first ones."""
    steps = np.diff(timestamps[:_N_RATE_ESTIMATE])
    typical = np.nanmedian(steps)
    # The median alone is off by a few tenths of a percent at 30 kHz for times
    # in seconds since 1970, which float64 resolves to 0.24 microseconds.
    return float(np.mean(steps[steps <= GAP_THRESHOLD_SAMPLES * typical]))


def segments_from_times(
    timestamps: np.ndarray, segment_times: np.ndarray, sampling_rate: float
) -> TimeSegments:
    """Rebuild segments that were stored as times.

    A gap of a few raw samples cannot be seen in downsampled timestamps, so the
    segments found in the raw data are stored and looked up again here.

    Parameters
    ----------
    timestamps : np.ndarray, shape (n_time,)
        Sample times in seconds.
    segment_times : np.ndarray, shape (n_segments, 2)
        Times of the first and last sample of each segment, in seconds.
    sampling_rate : float
        True rate of ``timestamps``, in Hz.

    Returns
    -------
    TimeSegments

    Raises
    ------
    ValueError
        If the segments do not cover every sample exactly once.
    """
    bounds = times_to_bounds(timestamps, segment_times)
    edges = np.r_[0, bounds[:, 1]]
    if not (
        np.array_equal(bounds[:, 0], edges[:-1])
        and edges[-1] == len(timestamps)
        and np.all(np.diff(edges) > 0)
    ):
        raise ValueError(
            "The segment times do not match the timestamps: together they "
            "must cover every sample once"
        )
    return TimeSegments(bounds, np.asarray(segment_times), sampling_rate)


def split_at_breaks(
    timestamps: np.ndarray, segments: TimeSegments, valid_times: np.ndarray
) -> TimeSegments:
    """Split segments between samples that valid times put in two intervals.

    A raw gap too short to be seen in downsampled timestamps still ends one
    valid interval and starts another. If samples lie between the two, they
    were left out for another reason, and the segment is not split.

    Parameters
    ----------
    timestamps : np.ndarray, shape (n_time,)
        Sample times in seconds.
    segments : TimeSegments
        Segments of ``timestamps``.
    valid_times : np.ndarray, shape (n_valid, 2)
        In seconds, in any order.

    Returns
    -------
    TimeSegments
        With the rate measured again, now without the steps across the breaks.
    """
    valid_times = valid_times[np.argsort(valid_times[:, 0])]
    # One interval can reach beyond the start or stop of the next.
    stops = np.maximum.accumulate(valid_times[:-1, 1])
    before = np.searchsorted(timestamps, stops, side="right")
    after = np.searchsorted(timestamps, valid_times[1:, 0], side="left")
    edges = np.unique(np.r_[segments.bounds.ravel(), after[before == after]])
    return _measure_segments(
        timestamps, np.column_stack([edges[:-1], edges[1:]])
    )


def evenly_spaced_segments(
    segment_times: np.ndarray, sampling_rate: float
) -> tuple[np.ndarray, TimeSegments]:
    """Approximate the timestamps of segments from their ends and rate.

    Parameters
    ----------
    segment_times : np.ndarray, shape (n_segments, 2)
        Times of the first and last sample of each segment, in seconds.
    sampling_rate : float
        In Hz.

    Returns
    -------
    timestamps : np.ndarray, shape (n_time,)
        Sample times in seconds.
    segments : TimeSegments
        Segments of ``timestamps``.
    """
    lengths = np.diff(segment_times, axis=1)[:, 0]
    n_samples = np.round(lengths * sampling_rate).astype(int) + 1
    stops = np.cumsum(n_samples)
    timestamps = np.concatenate(
        [np.linspace(*times, n) for times, n in zip(segment_times, n_samples)]
    )
    return timestamps, TimeSegments(
        np.column_stack([stops - n_samples, stops]),
        np.asarray(segment_times),
        sampling_rate,
    )


def times_to_bounds(timestamps: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Convert closed time intervals to sample bounds.

    Parameters
    ----------
    timestamps : np.ndarray, shape (n_time,)
        Sample times in seconds.
    times : np.ndarray, shape (n_intervals, 2)
        Start and stop times. Samples at either end are included.

    Returns
    -------
    np.ndarray, shape (n_intervals, 2)
        Bounds, with equal values for an interval that holds no sample.
    """
    times = np.asarray(times, dtype=float).reshape(-1, 2)
    return np.column_stack(
        [
            np.searchsorted(timestamps, times[:, 0], side="left"),
            np.searchsorted(timestamps, times[:, 1], side="right"),
        ]
    )


def bounds_to_times(timestamps, bounds: np.ndarray) -> np.ndarray:
    """Return the times of the first and last sample of each bound.

    Parameters
    ----------
    timestamps : array-like, shape (n_time,)
        Sample times in seconds. May be on disk, or a ``RegularTimestamps``.
    bounds : np.ndarray, shape (n_intervals, 2)
        Bounds that each hold at least one sample.

    Returns
    -------
    np.ndarray, shape (n_intervals, 2)
    """
    times = [[timestamps[a], timestamps[b - 1]] for a, b in bounds]
    return np.array(times, dtype=float).reshape(-1, 2)


def bounds_to_mask(bounds: np.ndarray, n_time: int) -> np.ndarray:
    """Mark the samples inside any of the bounds.

    Parameters
    ----------
    bounds : np.ndarray, shape (n_intervals, 2)
        Bounds, which may overlap.
    n_time : int
        Number of samples in the recording.

    Returns
    -------
    np.ndarray of bool, shape (n_time,)
    """
    change = np.zeros(n_time + 1, dtype=np.int32)
    np.add.at(change, bounds[:, 0], 1)
    np.add.at(change, bounds[:, 1], -1)
    return np.cumsum(change[:-1], dtype=np.int32) > 0


def mask_to_bounds(mask: np.ndarray, segment_bounds: np.ndarray) -> np.ndarray:
    """Find runs of marked samples, ending each run at a segment edge.

    Parameters
    ----------
    mask : np.ndarray of bool, shape (n_time,)
    segment_bounds : np.ndarray, shape (n_segments, 2)
        Bounds that together cover every sample.

    Returns
    -------
    np.ndarray, shape (n_runs, 2)
    """
    is_first = mask.copy()
    is_first[1:] &= ~mask[:-1]
    is_last = mask.copy()
    is_last[:-1] &= ~mask[1:]
    starts, stops = segment_bounds.T
    is_first[starts] = mask[starts]
    is_last[stops - 1] = mask[stops - 1]
    return np.column_stack(
        [np.flatnonzero(is_first), np.flatnonzero(is_last) + 1]
    )


def widen_bounds(
    bounds: np.ndarray, n_samples: int, segment_bounds: np.ndarray
) -> np.ndarray:
    """Extend bounds on both sides, stopping at the edges of their segment.

    Parameters
    ----------
    bounds : np.ndarray, shape (n_intervals, 2)
        Bounds that each lie in one segment.
    n_samples : int
        Number of samples to add on each side.
    segment_bounds : np.ndarray, shape (n_segments, 2)

    Returns
    -------
    np.ndarray, shape (n_intervals, 2)
        Widened bounds, which may overlap.
    """
    segment = (
        np.searchsorted(segment_bounds[:, 0], bounds[:, 0], side="right") - 1
    )
    return np.column_stack(
        [
            np.maximum(bounds[:, 0] - n_samples, segment_bounds[segment, 0]),
            np.minimum(bounds[:, 1] + n_samples, segment_bounds[segment, 1]),
        ]
    )


def plan_output(
    timestamps, segments: TimeSegments, intervals: np.ndarray, decimation: int
) -> OutputGrid:
    """Choose the samples to keep for the requested intervals.

    Parameters
    ----------
    timestamps : array-like, shape (n_time,)
        Sample times in seconds. May be on disk; only a few are read.
    segments : TimeSegments
        Segments of ``timestamps``.
    intervals : np.ndarray, shape (n_intervals, 2)
        Requested start and stop times in seconds. They may overlap.
    decimation : int
        Number of input samples per kept sample.

    Returns
    -------
    OutputGrid

    Raises
    ------
    ValueError
        If an interval is reversed, or if none of them holds a kept sample.
    """
    intervals = np.asarray(intervals, dtype=float).reshape(-1, 2)
    if np.any(~(intervals[:, 0] <= intervals[:, 1])):
        raise ValueError("Each interval must stop at or after its start")

    pieces = []  # (segment number, first kept step, one past the last)
    for t_start, t_stop in intervals:
        first = np.searchsorted(segments.times[:, 1], t_start, side="left")
        last = np.searchsorted(segments.times[:, 0], t_stop, side="right")
        for i in range(first, last):
            a, b = (int(x) for x in segments.bounds[i])
            start = bisect_left(timestamps, t_start, a, b) - a
            stop = bisect_right(timestamps, t_stop, a, b) - a
            steps = (-(-start // decimation), -(-stop // decimation))
            if steps[0] < steps[1]:
                pieces.append((i, *steps))
    if not pieces:
        raise ValueError(
            "No samples to filter: the requested intervals lie outside the "
            f"recording ({segments.times[0, 0]} to {segments.times[-1, 1]} s) "
            "or inside its gaps"
        )

    merged = []
    for i, start, stop in sorted(pieces):
        if merged and merged[-1][0] == i and start <= merged[-1][2]:
            merged[-1][2] = max(merged[-1][2], stop)
        else:
            merged.append([i, start, stop])
    segment, start, stop = np.array(merged).T
    bounds = segments.bounds[segment]
    return OutputGrid(
        segment_bounds=bounds,
        sample_bounds=np.column_stack(
            [
                bounds[:, 0] + start * decimation,
                bounds[:, 0] + (stop - 1) * decimation + 1,
            ]
        ),
        decimation=int(decimation),
    )
