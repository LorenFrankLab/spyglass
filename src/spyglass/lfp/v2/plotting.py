"""Figures of a filter and of a band beside the LFP it was made from."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.signal import freqz

from spyglass.lfp.v2.filtering import design_filter, edge_margin_samples
from spyglass.lfp.v2.time_segments import (
    GAP_THRESHOLD_SAMPLES,
    mask_to_bounds,
)
from spyglass.lfp.v2.valid_times import samples_in_intervals

_INK = "#333333"
_LINE = "#2a78d6"
_NOT_VALID_LINE = "#a6a6a6"
_MARGIN = "#d9d9d9"
_ARTIFACT = "#f5b895"
_ARTIFACT_LEFT = "#cdb8ec"


def plot_filter_response(
    edges_hz: Sequence[float], sampling_rate: float, name: str
):
    """Draw what a filter keeps, and how far it reaches in time.

    Parameters
    ----------
    edges_hz : sequence of float
        Frequencies as in ``design_filter``.
    sampling_rate : float
        Rate of the data to be filtered, in Hz.
    name : str
        Name of the filter, for the title.

    Returns
    -------
    matplotlib.figure.Figure
        Gain in dB by frequency on the left, with the frequencies that are kept
        shaded, and the coefficients by time on the right, with the edge margin
        shaded.
    """
    import matplotlib.pyplot as plt

    coefficients = design_filter(edges_hz, sampling_rate)
    half = len(coefficients) // 2
    margin_ms = 1000 * edge_margin_samples(coefficients) / sampling_rate
    highest = min(2 * edges_hz[-1], sampling_rate / 2)
    frequencies = np.linspace(0, highest, 2000)
    _, response = freqz(coefficients, worN=frequencies, fs=sampling_rate)
    gain_db = 20 * np.log10(np.maximum(np.abs(response), 1e-6))

    fig, (by_frequency, by_time) = plt.subplots(
        1, 2, figsize=(10, 3.5), layout="constrained"
    )
    fig.suptitle(f"{name}, designed for {sampling_rate:g} Hz")

    pass_low = 0 if len(edges_hz) == 2 else edges_hz[1]
    by_frequency.set_title(
        f"Kept (shaded): {pass_low:g} to {edges_hz[-2]:g} Hz", loc="left"
    )
    by_frequency.axvspan(pass_low, edges_hz[-2], color=_MARGIN, lw=0)
    by_frequency.plot(frequencies, gain_db, color=_LINE)
    by_frequency.set(
        xlabel="Frequency (Hz)",
        ylabel="Gain (dB)",
        xlim=(0, highest),
        ylim=(-100, 5),
    )

    lag_ms = 1000 * np.arange(-half, half + 1) / sampling_rate
    by_time.set_title(
        f"Edge margin (shaded): {margin_ms:.3g} ms on each side", loc="left"
    )
    by_time.axvspan(-margin_ms, margin_ms, color=_MARGIN, lw=0)
    by_time.plot(lag_ms, coefficients, color=_LINE)
    by_time.set(
        xlabel="Time from the filtered sample (ms)",
        ylabel="Filter coefficient",
        xlim=(lag_ms[0], lag_ms[-1]),
    )
    for ax in (by_frequency, by_time):
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_band_window(
    lfp_times: np.ndarray,
    lfp: np.ndarray,
    band_times: np.ndarray,
    band: np.ndarray,
    artifact_times: np.ndarray,
    own_artifact_times: np.ndarray,
    valid_times: np.ndarray,
    lfp_label: str,
    band_label: str,
    lfp_alone: np.ndarray | None = None,
):
    """Draw a stretch of a band under the LFP it was made from.

    Parameters
    ----------
    lfp_times : np.ndarray, shape (n_lfp,)
        Sample times of the LFP in seconds.
    lfp : np.ndarray, shape (n_lfp,)
        LFP of one electrode in microvolts, minus its reference.
    band_times : np.ndarray, shape (n_band,)
        Sample times of the band in seconds.
    band : np.ndarray, shape (n_band,)
        Band of that electrode in microvolts.
    artifact_times : np.ndarray, shape (n_artifacts, 2)
        Artifacts that were removed, in seconds.
    own_artifact_times : np.ndarray, shape (n_own_artifacts, 2)
        Artifacts of that electrode, in seconds. Any part of them in the valid
        times was left in.
    valid_times : np.ndarray, shape (n_valid, 2)
        Valid times of the band in seconds.
    lfp_label, band_label : str
        Titles of the two panels.
    lfp_alone : np.ndarray, shape (n_lfp,), optional
        LFP before its reference was subtracted. An artifact on both can only
        be seen here.

    Returns
    -------
    matplotlib.figure.Figure
        Time is counted from the first sample of the band, which the axis
        label gives.
    """
    import matplotlib.pyplot as plt

    is_artifact = samples_in_intervals(lfp_times, artifact_times)
    is_kept = samples_in_intervals(lfp_times, valid_times)
    is_left = is_kept & samples_in_intervals(lfp_times, own_artifact_times)
    is_valid = samples_in_intervals(band_times, valid_times)
    # Seconds since 1970 have too many digits to read on an axis.
    first = band_times[0]
    lfp_times, band_times = lfp_times - first, band_times - first

    fig, axes = plt.subplots(
        2, 1, figsize=(10, 5), sharex=True, layout="constrained"
    )
    for ax, title in zip(axes, (lfp_label, band_label)):
        ax.set_title(title, loc="left", fontsize="medium")
        ax.set_ylabel("uV")
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlabel(f"Time after {first:.3f} s (s)")

    axes[0].plot(*_break_at_gaps(lfp_times, lfp), color=_INK, lw=1)
    if lfp_alone is not None:
        axes[0].plot(
            *_break_at_gaps(lfp_times, lfp_alone),
            color=_NOT_VALID_LINE,
            lw=1,
            zorder=1.5,
            label="before subtracting the reference",
        )
    axes[1].plot(*_break_at_gaps(band_times, band), color=_NOT_VALID_LINE, lw=1)
    valid_band = np.where(is_valid, band, np.nan)
    axes[1].plot(*_break_at_gaps(band_times, valid_band), color=_LINE, lw=1.5)

    whole = np.array([[0, len(lfp_times)]])
    for mask, color, label in (
        (is_artifact, _ARTIFACT, "artifact"),
        (is_left, _ARTIFACT_LEFT, "artifact left in"),
        (~is_artifact & ~is_kept, _MARGIN, "not valid"),
    ):
        bounds = mask_to_bounds(mask, whole)
        # Up to the next sample, so that neighbours touch.
        last = np.minimum(bounds[:, 1], len(lfp_times) - 1)
        starts, stops = lfp_times[bounds[:, 0]], lfp_times[last]
        for ax in axes:
            ax.broken_barh(
                list(zip(starts, stops - starts)),
                (0, 1),
                transform=ax.get_xaxis_transform(),
                color=color,
                lw=0,
                zorder=0,
                label=label if len(starts) else None,
            )
    handles, labels = axes[0].get_legend_handles_labels()
    if labels:
        fig.legend(handles, labels, loc="outside upper right", ncols=4)
    return fig


def _break_at_gaps(
    times: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Insert NaN at time gaps, so that no line is drawn across them."""
    steps = np.diff(times)
    if not len(steps):
        return times, values
    is_gap = steps > GAP_THRESHOLD_SAMPLES * np.median(steps)
    after = np.flatnonzero(is_gap) + 1
    return np.insert(times, after, np.nan), np.insert(values, after, np.nan)
