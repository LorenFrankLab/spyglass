"""Samples marked valid must match the result from an undamaged recording.

Each test damages a copy of a long clean recording, runs every step on it as
the tables do, and compares with the clean recording filtered by SciPy without
any padding, bridging or chunks. Errors are in standard deviations (SD) of the
clean band. Phase is compared where the clean amplitude is at least 1 SD, since
it has no meaning where the amplitude vanishes.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import hilbert, oaconvolve

RATE = 30_000
FACTOR = 30
N_TIME = 40 * RATE
MIDDLE = N_TIME // 2
UV_PER_COUNT = 0.195
LOWPASS = (400, 500)
BANDS = {"theta": (4, 5, 11, 12), "ripple": (140, 150, 250, 260)}
MAD = dict(mad_thresh=6.0, proportion_above_thresh=0.1, removal_window_ms=50.0)
DIFFERENCE = dict(
    amplitude_thresh_1st_uv=500.0,
    proportion_above_thresh_1st=0.1,
    amplitude_thresh_2nd_uv=1000.0,
    proportion_above_thresh_2nd=0.05,
    removal_window_ms=10.0,
    local_window_ms=40.0,
)
# Largest error of any valid sample: amplitude in SD, and phase in degrees.
TOLERANCE = {"theta": (0.35, 15), "ripple": (0.20, 10)}


@pytest.fixture(scope="module")
def run_all_steps(v2, make_segments):
    """Go from raw counts to valid times and phase, as the tables will."""

    def run(
        counts, times, edges, algorithm, params, references, target, requests
    ):
        # LFP
        source = v2.sources.MicrovoltSource(
            counts,
            np.arange(counts.shape[1]),
            np.arange(counts.shape[1]),
            np.full(counts.shape[1], UV_PER_COUNT),
            0.0,
        )
        raw_segments = v2.segments.find_segments(times)
        raw_rate = raw_segments.sampling_rate
        factor, rate = v2.filtering.plan_decimation(raw_rate, 1000, LOWPASS)
        assert factor == FACTOR
        lowpass = v2.filtering.design_filter(LOWPASS, raw_rate)
        raw_grid = v2.segments.plan_output(
            times, raw_segments, requests, factor
        )
        lfp = v2.filtering.filter_and_decimate(source, lowpass, raw_grid)
        lfp_times = raw_grid.read_timestamps(times)
        lfp_valid = v2.valid.lfp_valid_times(
            raw_grid, times, v2.filtering.edge_margin_samples(lowpass), 1.0
        )
        segments = v2.segments.segments_from_times(
            lfp_times,
            v2.segments.bounds_to_times(lfp_times, raw_grid.output_bounds),
            rate,
        )

        # Artifacts
        n = counts.shape[1]
        lfp_source = v2.sources.MicrovoltSource(
            lfp, np.arange(n), np.arange(n), np.ones(n), 0.0
        )
        artifacts = v2.artifacts.detect_artifacts(
            lfp_source,
            lfp_times,
            segments,
            v2.artifacts.parse_artifact_params(algorithm, params),
        )
        used = [r for r in references.values() if r is not None]
        artifact_bounds = v2.artifacts.band_artifact_bounds(
            artifacts, used, lfp_times, segments
        )

        # Band
        coefficients = v2.filtering.design_filter(edges, rate)
        margin = v2.filtering.edge_margin_samples(coefficients)
        # Stored with a margin on each side of the target, for its phase.
        stored = v2.segments.widen_bounds(
            v2.segments.mask_to_bounds(
                v2.valid.samples_in_intervals(lfp_times, target),
                segments.bounds,
            ),
            margin,
            segments.bounds,
        )
        grid = v2.segments.plan_output(
            lfp_times,
            segments,
            v2.segments.bounds_to_times(lfp_times, stored),
            1,
        )
        band = v2.filtering.filter_and_decimate(
            v2.sources.make_band_source(
                lfp_source, references, artifact_bounds, segments
            ),
            coefficients,
            grid,
        )
        valid_times = v2.valid.band_valid_times(
            lfp_times,
            segments,
            target,
            lfp_valid,
            artifact_bounds,
            margin,
            0.1,
        )
        band_times = grid.read_timestamps(lfp_times)
        return SimpleNamespace(
            band=band,
            analytic=v2.analytic.analytic_signal(band, grid.output_bounds),
            is_valid=v2.valid.samples_in_intervals(band_times, valid_times),
            raw_index=raw_grid.input_indices()[grid.input_indices()],
            bounds=grid.output_bounds,
            n_artifacts=len(artifact_bounds),
        )

    return run


@pytest.fixture(scope="module")
def clean_result(design_reference):
    """Filter the undamaged recording with SciPy at the given raw samples."""

    def run(x, edges, references, raw_index, bounds):
        low = oaconvolve(
            x, design_reference(LOWPASS, RATE)[:, None], mode="same", axes=0
        )
        referenced = np.stack(
            [
                low[:, e] - (0 if r is None else low[:, r])
                for e, r in references.items()
            ],
            axis=1,
        )
        taps = design_reference(edges, RATE / FACTOR)[:, None]
        analytic = []
        for a, b in bounds:
            # After a gap the kept samples may fall between the earlier ones.
            shift = raw_index[a] % FACTOR
            band = oaconvolve(
                referenced[shift::FACTOR], taps, mode="same", axes=0
            )
            std = band[3000:-3000].std(axis=0)
            analytic.append(
                hilbert(band / std, axis=0)[(raw_index[a:b] - shift) // FACTOR]
            )
        return np.concatenate(analytic), std

    return run


def _pulse(start, height, decay_ms):
    """A 12 ms pulse followed by an exponential decay, in microvolts."""
    ms = (np.arange(N_TIME) - start) * 1000 / RATE
    after = height * np.exp(-np.clip(ms - 12, 0, None) / decay_ms)
    return np.where(ms < 0, 0, after)[:, None]


def _errors(
    run_all_steps,
    clean_result,
    clean,
    edges,
    added=0.0,
    keep=slice(None),
    detector=("mad", MAD),
    references=None,
    target=((0, 99),),
    requests=((0, 99),),
):
    """Largest error over valid samples, and over samples left out."""
    references = references or {0: None}
    counts = np.round((clean + added) / UV_PER_COUNT).astype(np.int16)
    index = np.arange(N_TIME)[keep]
    times = index / RATE
    found = run_all_steps(
        counts[index], times, edges, *detector, references, target, requests
    )
    raw_index = index[found.raw_index]
    truth, std = clean_result(clean, edges, references, raw_index, found.bounds)

    # The reference itself is unreliable at the ends of the clean recording.
    known = (raw_index > 3 * RATE) & (raw_index < N_TIME - 3 * RATE)
    ok = found.is_valid & known
    difference = np.abs(found.band / std - truth.real)
    phase = np.degrees(np.abs(np.angle(found.analytic * np.conj(truth))))
    has_phase = ok[:, None] & (np.abs(truth) >= 1)
    return SimpleNamespace(
        amplitude=difference[ok].max(),
        analytic=np.abs(found.analytic / std - truth)[ok].max(),
        phase=phase[has_phase].max(),
        left_out=difference[known & ~found.is_valid].max(initial=0),
        valid_index=raw_index[ok],
        n_artifacts=found.n_artifacts,
    )


def _without(start, n_samples):
    """Boolean mask that cuts a gap."""
    return (np.arange(N_TIME) < start) | (
        np.arange(N_TIME) >= start + n_samples
    )


NONE = ("none", {})
CASES = {
    "gap of 4 raw samples": dict(keep=_without(MIDDLE, 4), detector=NONE),
    "gap of 5 s": dict(keep=_without(MIDDLE, 5 * RATE + 17), detector=NONE),
    "recording end": dict(keep=slice(8 * RATE, 32 * RATE), detector=NONE),
    "LFP made for part of the recording": dict(
        requests=((8.01, 20.0), (24, 31.9)), detector=NONE
    ),
    "band made for part of the LFP": dict(
        target=((8.01, 20.0), (24, 31.9)), detector=NONE
    ),
    "artifact": dict(added=_pulse(MIDDLE, 3000, 20)),
    "artifact found by difference": dict(
        added=_pulse(MIDDLE, 3000, 5), detector=("difference", DIFFERENCE)
    ),
    "overlapping artifacts": dict(
        added=_pulse(MIDDLE, 3000, 20) - _pulse(MIDDLE + 1200, 4000, 20)
    ),
    "artifact before a gap": dict(
        added=_pulse(MIDDLE, 3000, 20), keep=_without(MIDDLE + 1500, RATE)
    ),
    "artifact after a gap": dict(
        added=_pulse(MIDDLE - 300, 3000, 20), keep=_without(MIDDLE - RATE, RATE)
    ),
    "artifact at the start of the LFP": dict(
        added=_pulse(MIDDLE, 3000, 20),
        requests=((MIDDLE / RATE + 0.01, 99),),
    ),
}


@pytest.mark.parametrize("band", BANDS)
@pytest.mark.parametrize("case", CASES)
def test_valid_samples_match_clean_recording(
    run_all_steps, clean_result, make_lfp_like, case, band
):
    max_amplitude, max_phase = TOLERANCE[band]
    worst_left_out = 0
    for seed in range(4):
        errors = _errors(
            run_all_steps,
            clean_result,
            make_lfp_like(seed, N_TIME, 1),
            BANDS[band],
            **CASES[case],
        )
        assert (errors.n_artifacts > 0) == ("artifact" in case)
        assert errors.amplitude < max_amplitude
        assert errors.analytic < max_amplitude
        assert errors.phase < max_phase
        worst_left_out = max(worst_left_out, errors.left_out)
        if case == "band made for part of the LFP":
            # The band itself is right up to its ends, where it saw real data.
            assert errors.amplitude < 0.01
    if case != "band made for part of the LFP":
        # The samples left out are worse than the tolerance.
        assert worst_left_out > max_amplitude


def test_slowly_decaying_artifact(run_all_steps, clean_result, make_lfp_like):
    """The tail that stays below the threshold disturbs theta the most."""
    for seed in range(4):
        errors = _errors(
            run_all_steps,
            clean_result,
            make_lfp_like(seed, N_TIME, 1),
            BANDS["theta"],
            added=_pulse(MIDDLE, 1500, 50),
        )
        assert errors.n_artifacts > 0
        assert errors.amplitude < 0.55
        assert errors.analytic < 0.55
        assert errors.phase < 25


@pytest.mark.parametrize("band", BANDS)
def test_artifact_on_the_reference_only(
    run_all_steps, clean_result, make_lfp_like, band
):
    """One electrode of four has the artifact, too few for the detector."""
    clean = make_lfp_like(0, N_TIME, 4)
    added = _pulse(MIDDLE, 3000, 20) * [0, 0, 0, 1]
    detector = ("mad", dict(MAD, proportion_above_thresh=0.5))
    run = (run_all_steps, clean_result, clean, BANDS[band], added)
    referenced = _errors(
        *run, detector=detector, references={0: 3, 1: 3, 2: None}
    )
    max_amplitude, max_phase = TOLERANCE[band]
    assert referenced.n_artifacts == 1
    assert referenced.amplitude < max_amplitude
    assert referenced.analytic < max_amplitude
    assert referenced.phase < max_phase
    # Without the reference no artifact is found, and none is needed.
    alone = _errors(*run, detector=detector, references={0: None, 1: 2})
    assert alone.n_artifacts == 0
    assert alone.amplitude < 0.01
    # The same artifact on a signal electrode is not removed.
    missed = _errors(*run, detector=detector, references={3: None})
    assert missed.n_artifacts == 0
    assert missed.amplitude > 2


@pytest.mark.parametrize("band", BANDS)
def test_phase_needs_the_margin_at_every_stored_end(
    v2, design_reference, make_lfp_like, band
):
    """Cutting a correct band signal spoils its phase near the cuts."""
    taps = design_reference(BANDS[band], 1000)
    x = make_lfp_like(0, 60_000, 1, rate=1000)
    clean = oaconvolve(x, taps[:, None], mode="same", axes=0)
    stored = slice(20_000, 40_000)
    truth = hilbert(clean, axis=0)[stored]
    strong = np.abs(truth) > clean[10_000:50_000].std()
    margin = v2.filtering.edge_margin_samples(taps)
    found = v2.analytic.analytic_signal(clean[stored], np.array([[0, 20_000]]))
    error = np.degrees(np.abs(np.angle(found * np.conj(truth))))
    error[~strong] = 0
    assert error.max() > 10
    assert error[margin:-margin].max() < 3
