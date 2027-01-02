"""Work out which stored samples can be trusted."""

from __future__ import annotations

import numpy as np

from spyglass.lfp.v2.time_segments import (
    OutputGrid,
    TimeSegments,
    bounds_to_mask,
    bounds_to_times,
    mask_to_bounds,
    times_to_bounds,
    widen_bounds,
)


def lfp_valid_times(
    grid: OutputGrid,
    timestamps,
    margin_samples: int,
    min_segment_s: float,
) -> np.ndarray:
    """Find the valid times of an LFP made from raw data.

    Samples near a time gap or an end of the recording are left out. The edge
    of a requested interval inside continuous data needs no margin, because the
    filter saw the real samples beyond it.

    Parameters
    ----------
    grid : OutputGrid
        Raw samples that were kept.
    timestamps : array-like, shape (n_raw,)
        Times of the raw samples in seconds. May be on disk; only a few are
        read.
    margin_samples : int
        Edge margin of the filter, in raw samples.
    min_segment_s : float
        Valid stretches shorter than this are dropped.

    Returns
    -------
    np.ndarray, shape (n_intervals, 2)
        Times of the first and last sample of each valid stretch, in seconds.

    Raises
    ------
    ValueError
        If nothing is valid. The message names the step that removed the rest.
    """
    # The first and last kept sample of each piece, moved inwards by whole
    # output samples until they are outside the margin.
    first, last = (grid.sample_bounds - [0, 1]).T
    start, stop = (
        grid.segment_bounds + [margin_samples, -1 - margin_samples]
    ).T
    step = grid.decimation
    first = first - np.minimum(first - start, 0) // step * step
    last = last + np.minimum(stop - last, 0) // step * step
    is_valid = first <= last
    _raise_if_none_left(is_valid, "the filter margin at gaps and ends")
    bounds = np.column_stack([first, last + 1])[is_valid]
    return _long_enough(bounds_to_times(timestamps, bounds), min_segment_s)


def artifact_free_times(
    timestamps: np.ndarray,
    segments: TimeSegments,
    source_valid_times: np.ndarray,
    artifact_times: np.ndarray,
) -> np.ndarray:
    """Remove artifacts from the valid times of an LFP.

    Parameters
    ----------
    timestamps : np.ndarray, shape (n_time,)
        Sample times of the LFP in seconds.
    segments : TimeSegments
        Segments of the LFP.
    source_valid_times : np.ndarray, shape (n_valid, 2)
        Valid times of the LFP in seconds.
    artifact_times : np.ndarray, shape (n_artifacts, 2)
        Times of the first and last sample of each artifact, in seconds.

    Returns
    -------
    np.ndarray, shape (n_intervals, 2)
        Times of the first and last sample of each stretch that is left, in
        seconds.

    Raises
    ------
    ValueError
        If nothing is left.
    """
    is_valid = samples_in_intervals(timestamps, source_valid_times)
    is_valid &= ~samples_in_intervals(timestamps, artifact_times)
    _raise_if_none_left(is_valid, "removing the artifacts")
    return bounds_to_times(
        timestamps, mask_to_bounds(is_valid, segments.bounds)
    )


def band_valid_times(
    timestamps: np.ndarray,
    segments: TimeSegments,
    target_intervals: np.ndarray,
    source_valid_times: np.ndarray,
    artifact_bounds: np.ndarray,
    margin_samples: int,
    min_segment_s: float,
) -> np.ndarray:
    """Find the valid times of a band filtered from an LFP.

    Parameters
    ----------
    timestamps : np.ndarray, shape (n_time,)
        Sample times of the LFP in seconds.
    segments : TimeSegments
        Segments of the LFP. Both ends of each one get the margin.
    target_intervals : np.ndarray, shape (n_targets, 2)
        Requested times in seconds.
    source_valid_times : np.ndarray, shape (n_valid, 2)
        Valid times of the LFP in seconds.
    artifact_bounds : np.ndarray, shape (n_artifacts, 2)
        Sample bounds of the artifacts that were bridged. Each also gets the
        margin on both sides, within its own segment.
    margin_samples : int
        Edge margin of the band filter, in LFP samples.
    min_segment_s : float
        Valid stretches shorter than this are dropped.

    Returns
    -------
    np.ndarray, shape (n_intervals, 2)
        Times of the first and last LFP sample of each valid stretch, in
        seconds.

    Raises
    ------
    ValueError
        If nothing is valid. The message names the step that removed the rest.
    """
    n_time = len(timestamps)
    inner = segments.bounds + [margin_samples, -margin_samples]
    inner = inner[inner[:, 0] < inner[:, 1]]
    near_artifact = widen_bounds(
        artifact_bounds, margin_samples, segments.bounds
    )

    is_valid = np.ones(n_time, dtype=bool)
    for step, keep in (
        (
            "limiting it to the target interval",
            samples_in_intervals(timestamps, target_intervals),
        ),
        (
            "limiting it to the valid times of the LFP",
            samples_in_intervals(timestamps, source_valid_times),
        ),
        (
            "the artifacts and the filter margin around them",
            ~bounds_to_mask(near_artifact, n_time),
        ),
        (
            "the filter margin at gaps and ends",
            bounds_to_mask(inner, n_time),
        ),
    ):
        is_valid &= keep
        _raise_if_none_left(is_valid, step)
    times = bounds_to_times(
        timestamps, mask_to_bounds(is_valid, segments.bounds)
    )
    return _long_enough(times, min_segment_s)


def samples_in_intervals(
    timestamps: np.ndarray, intervals: np.ndarray
) -> np.ndarray:
    """Mark the samples inside any interval, both ends included.

    Parameters
    ----------
    timestamps : np.ndarray, shape (n_time,)
        Sample times in seconds.
    intervals : np.ndarray, shape (n_intervals, 2)
        Start and stop times in seconds.

    Returns
    -------
    np.ndarray of bool, shape (n_time,)
    """
    return bounds_to_mask(
        times_to_bounds(timestamps, intervals), len(timestamps)
    )


def overlap_any(times: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Mark the intervals that share a time with any others.

    Parameters
    ----------
    times : np.ndarray, shape (n_intervals, 2)
        Start and stop times in seconds.
    others : np.ndarray, shape (n_others, 2)
        In seconds, separate and in order.

    Returns
    -------
    np.ndarray of bool, shape (n_intervals,)
    """
    following = np.searchsorted(others[:, 1], times[:, 0])
    starts = np.r_[others[:, 0], np.inf]
    return starts[following] <= times[:, 1]


def intervals_to_bounds(
    timestamps: np.ndarray, intervals: np.ndarray, segments: TimeSegments
) -> np.ndarray:
    """Find the stretches of samples inside any interval, both ends included.

    Parameters
    ----------
    timestamps : np.ndarray, shape (n_time,)
        Sample times in seconds.
    intervals : np.ndarray, shape (n_intervals, 2)
        Start and stop times in seconds, in any order.
    segments : TimeSegments
        Segments of ``timestamps``.

    Returns
    -------
    np.ndarray of int, shape (n_stretches, 2)
        Sample bounds in order. Intervals that overlap or touch are merged,
        except across a segment edge.
    """
    return mask_to_bounds(
        samples_in_intervals(timestamps, intervals), segments.bounds
    )


def _long_enough(times: np.ndarray, min_segment_s: float) -> np.ndarray:
    """Keep the stretches, shape (n, 2), of at least ``min_segment_s``."""
    is_long = times[:, 1] - times[:, 0] >= min_segment_s
    _raise_if_none_left(
        is_long, f"dropping stretches shorter than {min_segment_s} s"
    )
    return times[is_long]


def _raise_if_none_left(is_left: np.ndarray, step: str) -> None:
    if not np.any(is_left):
        raise ValueError(
            f"No valid times are left after {step}. Choose a longer target "
            "interval, or other parameters"
        )
