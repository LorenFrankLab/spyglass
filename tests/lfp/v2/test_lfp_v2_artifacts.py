from types import SimpleNamespace

import numpy as np
import pytest

MAD = dict(mad_thresh=6.0, proportion_above_thresh=0.1, removal_window_ms=10.0)
DIFFERENCE = dict(
    amplitude_thresh_1st_uv=500.0,
    proportion_above_thresh_1st=0.1,
    amplitude_thresh_2nd_uv=1000.0,
    proportion_above_thresh_2nd=0.05,
    removal_window_ms=10.0,
    local_window_ms=40.0,
)


@pytest.fixture
def detect(v2, as_source, make_segments):
    """Run a detector on an array split into segments; returns bounds too."""

    def run(x, algorithm, params, lengths=None, rate=1000.0):
        times, segments = make_segments(lengths or [len(x)], rate)
        found = v2.artifacts.detect_artifacts(
            as_source(x),
            times,
            segments,
            v2.artifacts.parse_artifact_params(algorithm, params),
        )
        to_bounds = v2.segments.times_to_bounds
        return SimpleNamespace(
            times=times,
            segments=segments,
            found=found,
            group=to_bounds(times, found.group).tolist(),
            by_electrode={
                k: to_bounds(times, t).tolist()
                for k, t in found.by_electrode.items()
            },
        )

    return run


def _noise(n_time, n_electrodes, seed=0, scale=100.0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-scale, scale, (n_time, n_electrodes))


@pytest.mark.parametrize(
    "algorithm, change, message",
    [
        ("magic", {}, "Unknown artifact algorithm 'magic'"),
        ("none", {"mad_thresh": 1}, r"unknown \['mad_thresh'\]"),
        ("mad", {"mad_thresh": None}, "missing"),
        ("mad", {"mad_tresh": 6}, "unknown"),
        ("mad", {"mad_thresh": 0}, "mad_thresh"),
        ("mad", {"mad_thresh": np.nan}, "mad_thresh"),
        ("mad", {"mad_thresh": "6"}, "mad_thresh"),
        ("mad", {"proportion_above_thresh": 1.0}, "below 1"),
        ("mad", {"proportion_above_thresh": -0.1}, "below 1"),
        ("mad", {"removal_window_ms": -1}, "removal_window_ms"),
        (
            "difference",
            {"amplitude_thresh_2nd_uv": -1},
            "amplitude_thresh_2nd_uv",
        ),
        ("difference", {"proportion_above_thresh_1st": 0}, "1st"),
        ("difference", {"proportion_above_thresh_2nd": 1.1}, "2nd"),
        ("difference", {"local_window_ms": np.inf}, "local_window_ms"),
    ],
)
def test_bad_parameters(v2, algorithm, change, message):
    """A value of None in this table stands for a missing parameter."""
    params = {"mad": MAD, "difference": DIFFERENCE}.get(algorithm, {})
    params = {k: v for k, v in {**params, **change}.items() if v is not None}
    with pytest.raises(ValueError, match=message):
        v2.artifacts.parse_artifact_params(algorithm, params)


def test_none_finds_nothing(detect):
    x = np.zeros((100, 2))
    x[50] = 1e6
    run = detect(x, "none", {})
    assert run.found.group.shape == (0, 2)
    assert {k: v.shape for k, v in run.found.by_electrode.items()} == {
        0: (0, 2),
        1: (0, 2),
    }


def test_mad_window_and_proportion(detect):
    """The window is centred on the artifact; the proportion is exclusive."""
    x = _noise(2000, 4)
    x[500:503, :2] = 5000
    x[1200, 3] = -5000
    half = dict(MAD, proportion_above_thresh=0.5)
    quarter = dict(MAD, proportion_above_thresh=0.49)
    run = detect(x, "mad", quarter)
    assert run.group == [[495, 508]]
    assert run.by_electrode == {
        0: [[495, 508]],
        1: [[495, 508]],
        2: [],
        3: [[1195, 1206]],
    }
    np.testing.assert_array_equal(run.found.group, [[0.495, 0.507]])
    assert detect(x, "mad", half).group == []


def test_mad_uses_the_whole_recording(detect):
    """One median and MAD per electrode, not one per segment."""
    quiet, loud = _noise(3000, 1, 1, 10.0), _noise(1000, 1, 2, 100.0)
    x = np.concatenate([quiet, loud])
    run = detect(x, "mad", MAD, [3000, 1000])
    threshold = 6 * 1.4826 * np.median(np.abs(x - np.median(x)))
    assert np.abs(loud).max() > threshold > np.abs(quiet).max()
    assert run.group and all(a >= 3000 for a, _ in run.group)


@pytest.mark.parametrize("algorithm", ["mad", "difference"])
def test_windows_stop_at_gaps(detect, algorithm):
    """An artifact on the last sample before a gap leaves the next one alone."""
    params = {"mad": MAD, "difference": DIFFERENCE}[algorithm]
    x = _noise(2000, 2, scale=20.0)
    x[996:1000] = 3000
    run = detect(x, algorithm, params, [1000, 1000])
    ((start, stop),) = run.group
    assert 970 < start <= 991 and stop == 1000
    x = _noise(2000, 2, scale=20.0)
    x[1000:1004] = 3000
    run = detect(x, algorithm, params, [1000, 1000])
    ((start, stop),) = run.group
    assert start == 1000 and 1009 <= stop < 1030


def test_step_across_a_gap_is_not_an_artifact(detect):
    """The difference detector ignores a change of level between segments."""
    x = _noise(2000, 2, scale=20.0)
    x[1000:] += 3000
    assert detect(x, "difference", DIFFERENCE, [1000, 1000]).group == []
    assert len(detect(x, "difference", DIFFERENCE).group) == 1


@pytest.mark.parametrize("rate", [1000.0, 999.967, 1500.0])
def test_windows_are_in_milliseconds(detect, rate):
    """The removed time is the same at any rate, to the nearest sample."""
    x = _noise(6000, 1)
    x[3000] = 5000
    ((start, stop),) = detect(x, "mad", MAD, rate=rate).group
    assert start == 3000 - round(5e-3 * rate)
    assert stop == 3001 + round(5e-3 * rate)

    x = _noise(6000, 1, scale=1.0)
    x[3000:] += 2000
    params = dict(DIFFERENCE, removal_window_ms=0.0)
    ((start, stop),) = detect(x, "difference", params, rate=rate).group
    assert (stop - start) / rate == pytest.approx(0.015, abs=1.1 / rate)


@pytest.mark.parametrize("rate", [1000.0, 2000.0])
def test_local_window_is_in_milliseconds(detect, rate):
    """A ramp needs 25 ms to pass 1000 uV, more than half of the window."""
    ms = np.arange(6000) * 1000 / rate
    x = np.clip(ms - 1500, 0, 30)[:, None] * 40.0  # 40 uV per ms
    assert len(detect(x, "difference", DIFFERENCE, rate=rate).group) == 1


def test_mad_matches_v1(detect, common, lfp):
    from spyglass.lfp.v1.lfp_artifact_MAD_detection import mad_artifact_detector

    x = np.random.default_rng(5).standard_t(3, (5000, 5)) * 50
    run = detect(x, "mad", MAD)
    recording = SimpleNamespace(timestamps=run.times, data=x)
    _, expected = mad_artifact_detector(recording, **MAD)
    assert len(expected) > 10
    np.testing.assert_allclose(run.found.group, expected)


def test_difference_matches_v1(detect, lfp):
    """Same artifact cores as v1, away from the ends of the recording."""
    from spyglass.lfp.v1 import lfp_artifact_difference_detection as v1

    x = np.cumsum(np.random.default_rng(6).normal(0, 60, (6000, 12)), axis=0)
    params = dict(DIFFERENCE, removal_window_ms=0.0)
    run = detect(x, "difference", params)
    with pytest.MonkeyPatch.context() as patch:
        # Its log calls have the wrong number of arguments.
        patch.setattr(v1, "logger", SimpleNamespace(info=lambda *a: None))
        params = {name.removesuffix("_uv"): params[name] for name in params}
        _, found = v1.difference_artifact_detector(x, run.times, **params)
    v1_samples = np.round(np.asarray(found) * 1000).astype(int)
    in_v1 = np.zeros(6000, dtype=bool)
    for a, b in v1_samples:
        in_v1[a : b + 1] = True
    in_v2 = np.zeros(6000, dtype=bool)
    for a, b in run.group:
        in_v2[a:b] = True
    inner = slice(30, -30)
    assert 100 < in_v1.sum() < 5900
    np.testing.assert_array_equal(in_v2[inner], in_v1[inner])


def test_difference_needs_both_conditions(detect):
    """A slow drift is large but not fast; a small step is fast, not large."""
    x = np.zeros((4000, 1))
    x[:, 0] = np.clip(np.arange(4000) - 1000, 0, 100) * 30.0  # 30 uV per ms
    drift = detect(x, "difference", DIFFERENCE)
    x[:, 0] = np.where(np.arange(4000) < 2000, 0, 900)
    step = detect(x, "difference", DIFFERENCE)
    for found in (drift, step):
        assert found.group == found.by_electrode[0] == []
    x[:, 0] = np.where(np.arange(4000) < 2000, 0, 1100)
    assert len(detect(x, "difference", DIFFERENCE).group) == 1


def test_constant_electrode(detect):
    """Without spread to compare with, the threshold is in microvolts."""
    x = _noise(1000, 2)
    x[:, 1] = 7.0
    x[100, 1] += 3
    assert detect(x, "mad", MAD).by_electrode[1] == []


def test_reference_artifacts_count_for_the_band(v2, detect):
    """Artifacts of a reference are added; those of other electrodes are not."""
    x = _noise(3000, 4)
    x[1000, :3] = 5000  # group artifact
    x[1010, 3] = 5000  # overlaps the group artifact once widened
    x[2000, 3] = 5000
    x[2500, 0] = 5000
    run = detect(x, "mad", dict(MAD, proportion_above_thresh=0.5))

    def removed(references):
        return v2.artifacts.band_artifact_bounds(
            run.found.removed_with(references), run.times, run.segments
        ).tolist()

    assert run.group == [[995, 1006]]
    assert removed([None]) == [[995, 1006]]
    assert removed([3, None, 3]) == [[995, 1016], [1995, 2006]]


def test_artifacts_merge_only_within_a_segment(v2, make_segments):
    times, segments = make_segments([100, 100])
    found = v2.artifacts.ArtifactTimes(
        group=times[[[10, 19], [90, 99], [100, 105]]],
        by_electrode={1: times[[[20, 25]]], 2: times[[[27, 30], [5, 12]]]},
    )
    bounds = v2.artifacts.band_artifact_bounds(
        found.removed_with([2, 1]), times, segments
    )
    assert bounds.tolist() == [[5, 26], [27, 31], [90, 100], [100, 106]]
