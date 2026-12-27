"""Find large transients in the LFP, within one time segment at a time."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, fields
from numbers import Real

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.stats import norm

from spyglass.lfp.v2.sources import MicrovoltSource
from spyglass.lfp.v2.time_segments import (
    TimeSegments,
    bounds_to_mask,
    bounds_to_times,
    mask_to_bounds,
    times_to_bounds,
    widen_bounds,
)

# Time over which the difference detector measures a fast change, as in v1,
# which uses 15 samples at 1 kHz.
_FAST_CHANGE_MS = 15.0

# Electrodes held in memory at once. Reading any number of them takes a pass
# over the whole file.
_N_READ = 4


@dataclass(frozen=True)
class NoArtifactParams:
    """Parameters of the ``none`` algorithm, which finds no artifacts."""


@dataclass(frozen=True)
class MadParams:
    """Parameters of the ``mad`` algorithm.

    A sample is an artifact when its distance from the electrode's median, in
    units of the normal-scaled median absolute deviation (MAD), exceeds
    ``mad_thresh`` on more than a given proportion of the electrodes.

    Parameters
    ----------
    mad_thresh : float
        Threshold in scaled MADs, similar to standard deviations.
    proportion_above_thresh : float
        Proportion of electrodes that must be exceeded, from 0 (any one
        electrode is enough) to just under 1 (all electrodes).
    removal_window_ms : float
        Half of this is added to each side of an artifact.
    """

    mad_thresh: float
    proportion_above_thresh: float
    removal_window_ms: float

    def __post_init__(self) -> None:
        _check(self, "mad_thresh", "above 0", lambda x: x > 0)
        _check(self, "removal_window_ms", "0 or more", lambda x: x >= 0)
        # The count must be above the proportion, which is impossible at 1.
        _check(
            self,
            "proportion_above_thresh",
            "at least 0 and below 1",
            lambda x: 0 <= x < 1,
        )

    def find_exceeding(
        self, signal: np.ndarray, segments: TimeSegments
    ) -> np.ndarray:
        """Mark the samples far from the median, shape (1, n_time)."""
        distance = np.abs(signal - np.median(signal))
        mad = np.median(distance) / norm.ppf(0.75)
        # A constant electrode has no spread to compare with.
        if np.isclose(mad, 0.0):
            mad = 1.0
        return (distance / mad > self.mad_thresh)[None]

    def is_on_enough(self, counts: np.ndarray, n_electrodes: int) -> np.ndarray:
        """Apply the proportion rule to ``counts``, shape (1, n_time)."""
        return counts[0] > self.proportion_above_thresh * n_electrodes


@dataclass(frozen=True)
class DifferenceParams:
    """Parameters of the ``difference`` algorithm.

    A sample is an artifact when the signal changes by more than
    ``amplitude_thresh_1st_uv`` over the 15 ms around it, and its range within
    the local window exceeds ``amplitude_thresh_2nd_uv``. Each condition must
    hold on at least its own proportion of the electrodes.

    Parameters
    ----------
    amplitude_thresh_1st_uv, amplitude_thresh_2nd_uv : float
        Thresholds in microvolts.
    proportion_above_thresh_1st, proportion_above_thresh_2nd : float
        Proportion of electrodes, above 0 and up to 1.
    removal_window_ms : float
        Half of this is added to each side of an artifact.
    local_window_ms : float
        Full width of the window for the second threshold.
    """

    amplitude_thresh_1st_uv: float
    proportion_above_thresh_1st: float
    amplitude_thresh_2nd_uv: float
    proportion_above_thresh_2nd: float
    removal_window_ms: float
    local_window_ms: float

    def __post_init__(self) -> None:
        for name in (
            "amplitude_thresh_1st_uv",
            "amplitude_thresh_2nd_uv",
            "local_window_ms",
        ):
            _check(self, name, "above 0", lambda x: x > 0)
        for name in (
            "proportion_above_thresh_1st",
            "proportion_above_thresh_2nd",
        ):
            _check(self, name, "above 0 and at most 1", lambda x: 0 < x <= 1)
        _check(self, "removal_window_ms", "0 or more", lambda x: x >= 0)

    def find_exceeding(
        self, signal: np.ndarray, segments: TimeSegments
    ) -> np.ndarray:
        """Mark the samples above each threshold, shape (2, n_time)."""
        n_steps = _to_samples(_FAST_CHANGE_MS, segments)
        n_before = (n_steps - 1) // 2
        n_after = n_steps - n_before
        half_local = max(1, _to_samples(self.local_window_ms / 2, segments))

        exceeds = np.empty((2, len(signal)), dtype=bool)
        for a, b in segments.bounds:
            x = signal[a:b]
            index = np.arange(len(x))
            change = (
                x[np.minimum(index + n_after, len(x) - 1)]
                - x[np.maximum(index - n_before, 0)]
            )
            # Repeating the edge sample adds nothing to a minimum or maximum.
            window = dict(size=2 * half_local, mode="nearest")
            local_range = maximum_filter1d(x, **window) - minimum_filter1d(
                x, **window
            )
            exceeds[0, a:b] = np.abs(change) > self.amplitude_thresh_1st_uv
            exceeds[1, a:b] = local_range > self.amplitude_thresh_2nd_uv
        return exceeds

    def is_on_enough(self, counts: np.ndarray, n_electrodes: int) -> np.ndarray:
        """Apply both proportion rules to ``counts``, shape (2, n_time)."""
        proportions = np.array(
            [self.proportion_above_thresh_1st, self.proportion_above_thresh_2nd]
        )
        needed = np.ceil(n_electrodes * proportions)
        return np.all(counts >= needed[:, None], axis=0)


ArtifactParams = NoArtifactParams | MadParams | DifferenceParams

ARTIFACT_ALGORITHMS = {
    "none": NoArtifactParams,
    "mad": MadParams,
    "difference": DifferenceParams,
}


@dataclass(frozen=True)
class ArtifactTimes:
    """Detected artifacts, as times of their first and last samples.

    Parameters
    ----------
    group : np.ndarray, shape (n_artifacts, 2)
        Artifacts that meet the proportion rule, in seconds.
    by_electrode : dict of int to np.ndarray, shape (n_artifacts, 2)
        For each electrode, the times when it is above its threshold, whether
        or not others are.

    Both include the removal window on each side.
    """

    group: np.ndarray
    by_electrode: dict[int, np.ndarray]

    def removed_with(self, reference_ids: Iterable[int | None]) -> np.ndarray:
        """Collect the artifacts to remove from a band with these references.

        Referencing copies an artifact on the reference to every channel, so
        those count even when too few electrodes had them to be a group
        artifact.

        Parameters
        ----------
        reference_ids : iterable of int or None
            References of the band. None, and electrodes that were not
            searched, are ignored.

        Returns
        -------
        np.ndarray, shape (n_artifacts, 2)
            In seconds. They may overlap, and are not in order.
        """
        used = set(reference_ids)
        on_references = [
            times
            for electrode, times in self.by_electrode.items()
            if electrode in used
        ]
        return np.vstack([self.group, *on_references])


def parse_artifact_params(
    algorithm: str, params: Mapping[str, float]
) -> ArtifactParams:
    """Check artifact parameters and give them their type.

    Parameters
    ----------
    algorithm : str
        One of ``ARTIFACT_ALGORITHMS``.
    params : mapping of str to float
        Every parameter of that algorithm and nothing else.

    Returns
    -------
    NoArtifactParams, MadParams or DifferenceParams

    Raises
    ------
    ValueError
        If the algorithm is unknown, a parameter is missing or unknown, or a
        value is out of range.
    """
    if algorithm not in ARTIFACT_ALGORITHMS:
        raise ValueError(
            f"Unknown artifact algorithm '{algorithm}'. Choose from "
            f"{list(ARTIFACT_ALGORITHMS)}"
        )
    params_class = ARTIFACT_ALGORITHMS[algorithm]
    expected = {field.name for field in fields(params_class)}
    if set(params) != expected:
        raise ValueError(
            f"Wrong parameters for artifact algorithm '{algorithm}': missing "
            f"{sorted(expected - set(params))}, unknown "
            f"{sorted(set(params) - expected)}"
        )
    return params_class(**params)


def detect_artifacts(
    source: MicrovoltSource,
    timestamps: np.ndarray,
    segments: TimeSegments,
    params: ArtifactParams,
) -> ArtifactTimes:
    """Find artifacts in the LFP, holding a few electrodes in memory at a time.

    Medians and MADs are taken over all segments together. Every window stops
    at the edges of its segment.

    Parameters
    ----------
    source : MicrovoltSource
        LFP of shape (n_time, n_electrodes), unreferenced.
    timestamps : np.ndarray, shape (n_time,)
        Sample times in seconds.
    segments : TimeSegments
        Segments of ``timestamps``. Window lengths use its sampling rate.
    params : NoArtifactParams, MadParams or DifferenceParams

    Returns
    -------
    ArtifactTimes
    """
    if isinstance(params, NoArtifactParams):
        none = np.empty((0, 2))
        return ArtifactTimes(none, {int(e): none for e in source.electrode_ids})

    half_window = _to_samples(params.removal_window_ms / 2, segments)

    def to_times(is_artifact: np.ndarray) -> np.ndarray:
        found = mask_to_bounds(is_artifact, segments.bounds)
        widened = widen_bounds(found, half_window, segments.bounds)
        return bounds_to_times(
            timestamps, _merge_bounds(widened, segments.bounds)
        )

    by_electrode = {}
    counts = 0  # one row per condition: electrodes that meet it at each sample
    for first in range(0, source.n_electrodes, _N_READ):
        electrodes = source.electrode_ids[first : first + _N_READ]
        signals = source.select(electrodes).read(0, source.n_time)
        for electrode, signal in zip(electrodes, signals.T):
            conditions = params.find_exceeding(signal, segments)
            counts = counts + conditions.astype(np.int32)
            by_electrode[int(electrode)] = to_times(np.all(conditions, axis=0))
        # Or they stay in memory while the next ones are read.
        del signals, signal

    is_artifact = params.is_on_enough(counts, source.n_electrodes)
    return ArtifactTimes(to_times(is_artifact), by_electrode)


def band_artifact_bounds(
    removed_times: np.ndarray, timestamps: np.ndarray, segments: TimeSegments
) -> np.ndarray:
    """Find the samples of the artifacts to remove from a band.

    Parameters
    ----------
    removed_times : np.ndarray, shape (n_times, 2)
        From ``ArtifactTimes.removed_with``, in seconds.
    timestamps : np.ndarray, shape (n_time,)
        Sample times of the LFP in seconds.
    segments : TimeSegments
        Segments of ``timestamps``.

    Returns
    -------
    np.ndarray of int, shape (n_artifacts, 2)
        Sample bounds in order. Artifacts that overlap or touch are merged,
        except across a segment edge.
    """
    return _merge_bounds(
        times_to_bounds(timestamps, removed_times), segments.bounds
    )


def _merge_bounds(bounds: np.ndarray, segment_bounds: np.ndarray) -> np.ndarray:
    """Merge bounds that overlap or touch inside a segment."""
    mask = bounds_to_mask(bounds, segment_bounds[-1, 1])
    return mask_to_bounds(mask, segment_bounds)


def _to_samples(duration_ms: float, segments: TimeSegments) -> int:
    """Nearest number of samples in a duration."""
    return round(duration_ms / 1000 * segments.sampling_rate)


def _check(
    params: ArtifactParams, name: str, rule: str, is_ok: Callable[[float], bool]
) -> None:
    """Raise unless a parameter is a finite number that passes a test."""
    value = getattr(params, name)
    is_number = isinstance(value, Real) and not isinstance(value, bool)
    if not (is_number and np.isfinite(value) and is_ok(value)):
        raise ValueError(f"{name} must be {rule}, not {value!r}")
