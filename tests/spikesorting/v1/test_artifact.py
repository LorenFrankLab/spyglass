import numpy as np
import pytest


@pytest.fixture
def art_interval(common, spike_v1, pop_art):
    id = str((spike_v1.ArtifactDetection & pop_art).fetch1("artifact_id"))
    yield (common.IntervalList & {"interval_list_name": id}).fetch1()


def test_artifact_detection(art_interval):
    assert (
        art_interval["pipeline"] == "spikesorting_artifact_v1"
    ), "Artifact detection failed to populate interval list"


def test_null_artifact_detection(spike_v1, art_interval):
    from spyglass.spikesorting.v1.artifact import _get_artifact_times

    rec_key = spike_v1.SpikeSortingRecording.fetch("KEY")[0]
    rec = spike_v1.SpikeSortingRecording.get_recording(rec_key)

    input_times = art_interval["valid_times"]
    if len(input_times) == 1:
        input_times = input_times[0]
    null_times = np.concatenate(_get_artifact_times(rec, input_times))

    assert np.array_equal(
        input_times, null_times
    ), "Null artifact detection failed"


def test_artifact_across_gap_removed(spike_v1):
    """An artifact running across a gap is removed on both sides of it."""
    import spikeinterface as si

    from spyglass.common.common_interval import Interval
    from spyglass.spikesorting.v1.artifact import _get_artifact_times

    fs = 1000.0
    times = np.concatenate([np.arange(2000), np.arange(10000, 13000)]) / fs
    traces = np.zeros((len(times), 2), dtype=np.float32)
    traces[1999:2050] = 1000  # last sample before the gap, 50 after it
    recording = si.NumpyRecording([traces], sampling_frequency=fs)
    recording.set_times(times)
    sort_interval = Interval([[0, 1.999], [10, 12.999]])

    valid_times, _ = _get_artifact_times(
        recording, sort_interval, amplitude_thresh_uV=500
    )

    np.testing.assert_allclose(
        valid_times, [[0, 1.9985], [10.0495, 12.999]], atol=1e-9
    )


@pytest.mark.parametrize(
    "valid_times, n_flagged",
    [
        ([[0, 1.5], [10, 13]], 1),  # end removed, next start kept
        ([[0, 2], [10.5, 13]], 0),  # end kept
        ([[0, 1.5], [10.5, 13]], 0),  # next start removed too
    ],
)
def test_flagged_gaps(spike_v1, valid_times, n_flagged):
    """Only an earlier row cut at its end next to a kept start is flagged."""
    from spyglass.spikesorting.v1.artifact import _flagged_gaps

    sort_times = np.array([[0, 2], [10, 13]])
    gaps = _flagged_gaps(sort_times, np.array(valid_times))
    assert gaps.tolist() == [[2, 10]] * n_flagged
    assert not len(_flagged_gaps(sort_times[:1], np.array(valid_times)))


def _subtract_before_1692(base, removals):
    """`Interval.subtract` with the #1692 bug: one pointer across rows."""
    result = []
    j = 0
    for start1, end1 in base:
        while j < len(removals) and removals[j][1] <= start1:
            j += 1
        current_start = start1
        while j < len(removals) and removals[j][0] < end1:
            start2, end2 = removals[j]
            if current_start < start2:
                result.append((current_start, min(start2, end1)))
            current_start = max(current_start, end2)
            j += 1
        if current_start < end1:
            result.append((current_start, end1))
    return result


def _v1_finish(times):
    """Apply v1's min_length=1, then union_consolidate."""
    from spyglass.common.common_interval import Interval

    times = Interval._by_length(np.reshape(times, (-1, 2)), min_length=1)
    if not len(times):
        return times
    return np.reshape(Interval(times).union_consolidate().times, (-1, 2))


def test_flagged_gaps_cover_every_change(spike_v1):
    """Every row the fix changes has a flagged gap, as v1 subtracts."""
    from spyglass.common.common_interval import Interval
    from spyglass.spikesorting.v1.artifact import _flagged_gaps

    rng = np.random.default_rng(1692)
    n_changed = 0
    for _ in range(3000):
        # Sorted, separate rows on a half-second grid, sometimes touching
        edges = np.cumsum(rng.integers(0, 6, size=2 * rng.integers(2, 5)))
        base = np.reshape(edges / 2, (-1, 2))
        base = base[np.diff(base, axis=1).ravel() > 0]
        # Sorted, separate removals, as artifact windows are
        edges = np.unique(rng.integers(-2, edges[-1] + 2, size=2 * 3))
        removals = np.reshape(edges[: len(edges) // 2 * 2] / 2, (-1, 2))
        if len(base) < 2 or not len(removals):
            continue

        before = _v1_finish(_subtract_before_1692(base, removals))
        after = _v1_finish(
            Interval(base).subtract(removals, min_length=1).times
        )
        if before.shape == after.shape and np.allclose(before, after):
            continue
        n_changed += 1
        assert len(_flagged_gaps(base, before)), (base, removals, before)

    assert n_changed > 100, "Too few changed draws to test the filter"


@pytest.mark.parametrize(
    "params",
    [
        dict(
            amplitude_thresh_uV=100,
            proportion_above_thresh=0.7,
            removal_window_ms=1.0,
        ),
        dict(
            amplitude_thresh_uV=100,
            zscore_thresh=1.5,
            proportion_above_thresh=0.5,
            removal_window_ms=2.0,
        ),
    ],
)
def test_seconds_kept_matches_detection(spike_v1, params, monkeypatch):
    """Reading around gaps gives the time full detection removes."""
    import spikeinterface as si

    from spyglass.common.common_interval import Interval
    from spyglass.spikesorting.v1 import artifact

    fs = 30000.0
    rng = np.random.default_rng(1692)
    n_changed = 0
    for _ in range(60):
        n_rows = rng.integers(2, 6)
        # Long enough that some valid time survives: `make` fails otherwise
        row_len = rng.integers(int(3 * fs), int(5 * fs), size=n_rows)
        gaps = rng.choice([3 / fs, 0.0007, 0.002, 0.5, 2.0], size=n_rows)
        times, start = [], 0.0
        for length, gap in zip(row_len, gaps):
            times.append(start + np.arange(length) / fs)
            start = times[-1][-1] + gap
        times = np.concatenate(times)
        bounds = np.cumsum(row_len)
        traces = rng.normal(0, 10, size=(len(times), 4)).astype(np.float32)
        for bound in bounds[:-1]:  # artifacts running across most gaps
            if rng.random() < 0.8:
                first = bound - rng.integers(0, 40)
                last = bound + rng.choice([1, 5, 30, 300, 3000, 40000])
                channels = rng.choice(4, size=rng.choice([2, 3, 4]))
                traces[first:last, channels] = 1000
        for _ in range(rng.integers(0, 6)):  # and some elsewhere
            first = rng.integers(0, len(times) - 10)
            traces[first : first + rng.integers(1, 3000)] = 1000
        recording = si.NumpyRecording([traces], sampling_frequency=fs)
        recording.set_times(times)
        starts = np.concatenate([[0], bounds[:-1]])
        sort_times = np.stack([times[starts], times[bounds - 1]], axis=1)

        removals = []
        subtract = Interval.subtract

        def record_removals(self, other, *args, **kwargs):
            removals.append(Interval(other).times)
            return subtract(self, other, *args, **kwargs)

        monkeypatch.setattr(Interval, "subtract", record_removals)
        fixed, _ = artifact._get_artifact_times(
            recording, Interval(sort_times), n_jobs=1, **params
        )
        monkeypatch.setattr(Interval, "subtract", subtract)
        if not removals:
            continue  # nothing detected
        stored = _v1_finish(
            _subtract_before_1692(sort_times, np.reshape(removals[0], (-1, 2)))
        )
        expected = np.diff(stored).sum() - np.diff(fixed).sum()
        n_changed += expected > 1e-9

        found = artifact._seconds_kept(
            traces,
            times,
            artifact._flagged_gaps(sort_times, stored),
            stored,
            params,
        )

        assert found == pytest.approx(expected, abs=1e-6)
    assert n_changed > 20, "Too few changed recordings to test"


@pytest.mark.parametrize(
    "restriction, n_gaps, kept, n_calls, n_reported",
    [
        ({"nwb_file_name": "not_a_session_.nwb"}, 1, 0.25, 0, 0),
        (None, 0, 0.25, 0, 0),  # no flagged gap, so nothing is read
        (None, 1, 0.25, 1, 1),
        (None, 1, OSError("recording not found"), 1, 0),
    ],
)
def test_check_1692_reports(
    spike_v1,
    pop_art,
    monkeypatch,
    restriction,
    n_gaps,
    kept,
    n_calls,
    n_reported,
):
    """Report flagged rows that keep artifact time, and skip unreadable ones."""
    from spyglass.spikesorting.v1 import artifact

    calls = []

    def seconds_kept(*args):
        calls.append(args)
        if isinstance(kept, Exception):
            raise kept
        return kept

    monkeypatch.setattr(
        artifact, "_flagged_gaps", lambda *_: np.zeros((n_gaps, 2))
    )
    monkeypatch.setattr(artifact, "_seconds_kept", seconds_kept)

    changed = spike_v1.ArtifactDetection().check_1692(
        pop_art if restriction is None else restriction
    )

    assert len(calls) == n_calls
    assert [row["seconds_kept"] for row in changed] == [kept] * n_reported
    assert all(row["artifact_id"] == pop_art["artifact_id"] for row in changed)


def test_check_1692_reads_recording(
    spike_v1, pop_art, art_interval, monkeypatch
):
    """A flagged gap is read from the row's own recording file."""
    from spyglass.spikesorting.v1 import artifact

    start = np.reshape(art_interval["valid_times"], (-1, 2))[0, 0]
    monkeypatch.setattr(
        artifact, "_flagged_gaps", lambda *_: np.array([[start, start + 1]])
    )
    read = []
    seconds_kept = artifact._seconds_kept

    def record(data, times, *args):
        read.append((data.shape, times.shape))
        return seconds_kept(data, times, *args)

    monkeypatch.setattr(artifact, "_seconds_kept", record)

    # The test recording has no detected artifacts, so nothing is kept
    assert spike_v1.ArtifactDetection().check_1692(pop_art) == []
    assert len(read) == 1 and read[0][0][0] == read[0][1][0] > 0
