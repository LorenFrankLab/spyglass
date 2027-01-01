"""Find large transients in the LFP."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, fields
from numbers import Real

import numpy as np
from scipy.stats import norm

from spyglass.lfp.v2.sources import MicrovoltSource
from spyglass.lfp.v2.time_segments import (
    TimeSegments,
    bounds_to_mask,
    bounds_to_times,
    mask_to_bounds,
    widen_bounds,
)
from spyglass.lfp.v2.valid_times import overlap_any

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

    def find_exceeding(self, signal: np.ndarray) -> np.ndarray:
        """Mark the samples far from the median, shape (n_time,)."""
        distance = np.abs(signal - np.median(signal))
        mad = np.median(distance) / norm.ppf(0.75)
        # A constant electrode has no spread to compare with.
        if np.isclose(mad, 0.0):
            mad = 1.0
        return distance / mad > self.mad_thresh

    def is_on_enough(self, counts: np.ndarray, n_electrodes: int) -> np.ndarray:
        """Apply the proportion rule to ``counts``, shape (n_time,)."""
        return counts > self.proportion_above_thresh * n_electrodes


ArtifactParams = NoArtifactParams | MadParams

ARTIFACT_ALGORITHMS = {
    "none": NoArtifactParams,
    "mad": MadParams,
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

    def left_in(self, electrode: int, *valid_times: np.ndarray) -> np.ndarray:
        """Collect the artifacts of an electrode that reach valid times.

        Too few electrodes had them, so they were not removed.

        Parameters
        ----------
        electrode : int
        *valid_times : np.ndarray, shape (n_valid, 2)
            Valid times of one or more bands, in seconds.

        Returns
        -------
        np.ndarray, shape (n_artifacts, 2)
            In seconds.
        """
        times = self.by_electrode[electrode]
        reached = [overlap_any(times, valid) for valid in valid_times]
        return times[np.any(reached, axis=0)]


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
    NoArtifactParams or MadParams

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

    Medians and MADs are taken over all segments together. The removal window
    stops at the edges of a segment.

    Parameters
    ----------
    source : MicrovoltSource
        LFP of shape (n_time, n_electrodes), unreferenced.
    timestamps : np.ndarray, shape (n_time,)
        Sample times in seconds.
    segments : TimeSegments
        Segments of ``timestamps``. The removal window uses its sampling rate.
    params : NoArtifactParams or MadParams

    Returns
    -------
    ArtifactTimes
    """
    if isinstance(params, NoArtifactParams):
        none = np.empty((0, 2))
        return ArtifactTimes(none, {int(e): none for e in source.electrode_ids})

    half_window = round(
        params.removal_window_ms / 2 / 1000 * segments.sampling_rate
    )

    def to_times(is_artifact: np.ndarray) -> np.ndarray:
        found = mask_to_bounds(is_artifact, segments.bounds)
        widened = widen_bounds(found, half_window, segments.bounds)
        return bounds_to_times(
            timestamps, _merge_bounds(widened, segments.bounds)
        )

    by_electrode = {}
    counts = np.zeros(source.n_time, dtype=np.int32)
    for first in range(0, source.n_electrodes, _N_READ):
        electrodes = source.electrode_ids[first : first + _N_READ]
        signals = source.select(electrodes).read(0, source.n_time)
        for electrode, signal in zip(electrodes, signals.T):
            exceeds = params.find_exceeding(signal)
            counts += exceeds
            by_electrode[int(electrode)] = to_times(exceeds)
        # Or they stay in memory while the next ones are read.
        del signals, signal

    is_artifact = params.is_on_enough(counts, source.n_electrodes)
    return ArtifactTimes(to_times(is_artifact), by_electrode)


def _merge_bounds(bounds: np.ndarray, segment_bounds: np.ndarray) -> np.ndarray:
    """Merge bounds that overlap or touch inside a segment."""
    mask = bounds_to_mask(bounds, segment_bounds[-1, 1])
    return mask_to_bounds(mask, segment_bounds)


def _check(
    params: ArtifactParams, name: str, rule: str, is_ok: Callable[[float], bool]
) -> None:
    """Raise unless a parameter is a finite number that passes a test."""
    value = getattr(params, name)
    is_number = isinstance(value, Real) and not isinstance(value, bool)
    if not (is_number and np.isfinite(value) and is_ok(value)):
        raise ValueError(f"{name} must be {rule}, not {value!r}")
