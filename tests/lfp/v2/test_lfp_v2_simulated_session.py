"""One simulated session, from the raw file to the ripples in its band.

``simulated_session`` describes the brain events, artifacts and gaps.
"""

import re

import numpy as np
import pandas as pd
import pytest
from scipy.signal import oaconvolve, welch

from tests.lfp.v2.simulated_session import RATE, simulate_session

# Simulating and running the session takes about a minute.
pytestmark = pytest.mark.slow

START = 1000.0
EDGES = {"ripple_150_250": (140, 150, 250, 260), "theta_5_11": (4, 5, 11, 12)}
# How far the filter spreads a burst of muscle, in seconds.
REACH = {"ripple_150_250": 0.2, "theta_5_11": 0.6}


def _overlaps(intervals, others, margin=0.0):
    """Which intervals come within a margin of any of the others."""
    starts, stops = np.asarray(intervals).reshape(-1, 2).T
    others = np.asarray(others).reshape(-1, 2)
    return np.any(
        (starts[:, None] < others[:, 1] + margin)
        & (stops[:, None] > others[:, 0] - margin),
        axis=1,
    )


def _is_near(times, intervals, margin):
    """Which times are within a margin of any of the intervals."""
    return _overlaps(np.column_stack([times, times]), intervals, margin)


def _without_artifact(simulated, name):
    """Intervals of a kind of brain event that no artifact overlaps."""
    events = getattr(simulated, name)
    artifacts = np.concatenate(list(simulated.artifacts.values()))
    return events[~_overlaps(events, artifacts)]


def _find_ripples(band, is_used=True):
    """Kay detector on the valid samples, without a limit on speed."""
    from ripple_detection import Kay_ripple_detector

    events = Kay_ripple_detector(
        band.index.to_numpy(),
        np.where(np.atleast_1d(is_used)[:, None], band, np.nan),
        np.zeros(len(band)),
        1000,
    )
    return events[["start_time", "end_time"]].to_numpy()


@pytest.fixture(scope="module")
def simulated():
    return simulate_session(seed=0, start_s=START)


@pytest.fixture(scope="module")
def run(tables, ingest_recording, simulated):
    from spyglass.lfp.v2.pipeline import run_lfp_v2

    electrodes = [4 * column for column in range(simulated.uv.shape[1])]
    name = ingest_recording(
        "lfpv2simulated",
        simulated.uv,
        electrodes,
        timestamps=simulated.times,
    )
    tables.group.create_lfp_electrode_group(name, "all", electrodes)
    return run_lfp_v2(
        name,
        "all",
        "raw data valid times",
        artifact_params_name="mad_default",
        bands=list(EDGES),
    )


@pytest.fixture(scope="module")
def bands(run):
    return {name: run.band(name).fetch1_dataframe() for name in EDGES}


@pytest.fixture(scope="module")
def clean_bands(simulated, design_reference, bands):
    """The undamaged recording filtered by SciPy, at the times of the bands."""

    def filter_columns(signal, edges, rate):
        coefficients = design_reference(edges, rate)
        columns = [oaconvolve(x, coefficients, "same") for x in signal.T]
        return np.column_stack(columns)

    lfp = filter_columns(simulated.clean_uv, (400, 500), RATE)[::30]
    clean = {}
    for name, band in bands.items():
        ms = (band.index.to_numpy() - START) * 1000
        sample = np.round(ms).astype(int)
        np.testing.assert_allclose(ms, sample, atol=1e-3)
        signal = filter_columns(lfp, EDGES[name], 1000)[sample]
        clean[name] = pd.DataFrame(signal, band.index, band.columns)
    return clean


@pytest.fixture(scope="module")
def artifact_times(tables, run):
    return (tables.artifacts & run.artifact_key).fetch1("artifact_times")


@pytest.fixture(scope="module")
def muscle(simulated):
    return np.concatenate(
        [simulated.artifacts[f"{size} muscle"] for size in ("small", "large")]
    )


def test_simulation_resembles_recordings(simulated, run):
    """The ranges are those of the LFP of 14 animals.

    Power falls as 1/f^n, less steeply below about 15 Hz, and the largest
    sharp waves are larger than what counts as an artifact.
    """
    lfp = run.lfp().fetch1_dataframe()
    frequency, power = welch(
        lfp.to_numpy(), 1000, nperseg=2048, axis=0, average="median"
    )

    def falloff(low, high, without=(0, 0)):
        used = (frequency >= low) & (frequency <= high)
        used &= (frequency < without[0]) | (frequency > without[1])
        log = np.log10(frequency[used]), np.log10(power[used])
        return np.median(-np.polyfit(*log, 1)[0])

    assert 0.1 < falloff(1.5, 40, without=(5, 18)) < 1.4
    assert 0.9 < falloff(30, 140) < 3.4

    size = (lfp - lfp.median()).abs()
    size /= 1.4826 * size.median()
    ripples = _without_artifact(simulated, "ripples")
    peaks = np.array([size.loc[start:stop].max() for start, stop in ripples])
    assert 1.2 < np.median(peaks) < 3.5
    assert 4 < np.percentile(peaks, 99) < 65
    assert peaks.max() > 6


@pytest.mark.parametrize("kind", ["jump", "on a ripple", "large muscle"])
def test_large_artifacts_are_found(simulated, artifact_times, kind):
    assert _overlaps(simulated.artifacts[kind], artifact_times).all()


def test_brain_events_are_not_taken_for_artifacts(
    tables, simulated, run, detect_in, artifact_times
):
    """With the proportion of v1, two electrodes are enough to remove them."""
    algorithm, params = (
        tables.artifact_params & {"lfp_artifact_params_name": "mad_default"}
    ).fetch1("algorithm", "params")
    tables.artifact_params.insert1(
        {
            "lfp_artifact_params_name": "mad 10 percent",
            "algorithm": algorithm,
            "params": {**params, "proportion_above_thresh": 0.1},
        }
    )
    key = detect_in(
        run.lfp_key["nwb_file_name"], run.lfp_merge_id, "mad 10 percent"
    )
    with_v1_proportion = (tables.artifacts & key).fetch1("artifact_times")

    spikes = _without_artifact(simulated, "dentate_spikes")
    assert not _overlaps(spikes, artifact_times).any()
    assert _overlaps(spikes, with_v1_proportion).all()
    ripples = _without_artifact(simulated, "ripples")
    marked = _overlaps(ripples, artifact_times).mean()
    assert marked < 0.05
    assert _overlaps(ripples, with_v1_proportion).mean() > marked


def test_artifacts_on_one_electrode_are_reported(simulated, run):
    """The summary also counts sharp waves and dentate spikes."""
    (line,) = [x for x in run.summary().splitlines() if "too few" in x]
    counts = dict(re.findall(r"(\d+) \((\d+)\)", line))
    n_artifacts = len(simulated.artifacts["one electrode"])
    assert int(counts[str(4 * simulated.noisy_electrode)]) >= n_artifacts
    for column in np.flatnonzero(simulated.layers == "dentate"):
        assert str(4 * column) in counts
    assert "dentate spikes" in line


@pytest.mark.parametrize("name, tolerance", [*zip(EDGES, (0.2, 0.35))])
def test_valid_samples_match_the_undamaged_recording(
    simulated, bands, clean_bands, muscle, name, tolerance
):
    """Largest error in standard deviations (SD) of the band.

    The noisy electrode and the bursts of muscle are left out. So are the ends,
    where the undamaged recording was filtered without a margin.
    """
    error = (bands[name] - clean_bands[name]).abs() / clean_bands[name].std()
    error = error.drop(columns=error.columns[simulated.noisy_electrode])
    error = error.max(axis=1).loc[error.index[0] + 3 : error.index[-1] - 3]
    error = error[~_is_near(error.index, muscle, REACH[name])]
    assert error.notna().mean() > 0.7
    # A ripple of many SD is partly missing beside an artifact that covers it.
    covered = simulated.artifacts["on a ripple"]
    is_beside = _is_near(error.index, covered, 0.2)
    assert error[~is_beside].max() < tolerance
    if name == "ripple_150_250":
        assert error[is_beside].max() < 0.6
    else:
        # Its margin is longer than that.
        assert error[is_beside].isna().all()


def test_ripples_are_those_of_the_undamaged_recording(
    simulated, bands, clean_bands, muscle
):
    """Jumps on every electrode make no ripple, and no valid ripple is lost.

    Ripples are looked for on the electrodes in the cell layer, as usual. The
    noisy one is left out, as the warning of the run says, because its jumps
    can make a ripple. So are the bursts of muscle, which make some, as the
    next test shows. Three gaps are too few to say that gaps make none.
    """
    is_used = simulated.layers == "pyramidal"
    is_used[simulated.noisy_electrode] = False
    band, clean = (
        x["ripple_150_250"].loc[:, is_used] for x in (bands, clean_bands)
    )
    with_muscle = _is_near(band.index, muscle, REACH["ripple_150_250"])
    is_compared = ~with_muscle & band.notna().all(axis=1).to_numpy()
    found = _find_ripples(band, is_compared)
    expected = _find_ripples(clean, is_compared)

    ripples = simulated.ripples
    valid = np.array(bands["ripple_150_250"].attrs["valid_times"])
    is_valid = np.any(
        (valid[:, 0] <= ripples[:, :1]) & (valid[:, 1] >= ripples[:, 1:]),
        axis=1,
    )
    assert is_valid.mean() > 0.8
    # The detector misses many small ripples, also without any damage.
    is_expected = is_valid & _overlaps(ripples, expected)
    assert is_expected.sum() > 0.6 * is_valid.sum()
    assert _overlaps(ripples[is_expected], found).all()
    assert _overlaps(found, np.concatenate([ripples, expected])).all()


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="mad_default looks at the size of the LFP, not at its frequency",
)
@pytest.mark.parametrize("kind", ["small muscle", "large muscle"])
def test_muscle_bursts_are_not_taken_for_ripples(simulated, bands, kind):
    """Small bursts are not found, and large ones can leave their weak ends."""
    is_used = simulated.layers == "pyramidal"
    is_used[simulated.noisy_electrode] = False
    found = _find_ripples(bands["ripple_150_250"].loc[:, is_used])
    assert not _overlaps(simulated.artifacts[kind], found).any()
