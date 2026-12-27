import tracemalloc

import h5py
import numpy as np
import pytest
from pynwb import TimeSeries


@pytest.mark.parametrize("step, n_segments", [(1.74, 1), (1.76, 2)])
def test_gap_threshold(v2, step, n_segments):
    """A step just over 1.75 samples splits the recording, one under does not."""
    steps = np.ones(5000)
    steps[2000] = step
    # Seconds since 1970, where float64 resolves only 0.7% of a sample.
    times = 1.6e9 + np.r_[0, np.cumsum(steps)] / 30_000
    segments = v2.segments.find_segments(times)
    assert len(segments.bounds) == n_segments
    if n_segments == 2:
        np.testing.assert_array_equal(
            segments.bounds, [[0, 2001], [2001, 5001]]
        )
        np.testing.assert_array_equal(
            segments.times,
            [[times[0], times[2000]], [times[2001], times[5000]]],
        )


@pytest.mark.parametrize("chunk", [1, 7, 99, 100, 101, 10_000])
def test_segments_do_not_depend_on_chunk(v2, tmp_path, chunk):
    """Gaps on, before and after a chunk boundary are all found."""
    times = np.arange(1000) / 1000
    for first in (99, 100, 101, 700):
        times[first:] += 0.5
    with h5py.File(tmp_path / "times.h5", "w") as f:
        on_disk = f.create_dataset("t", data=times)
        segments = v2.segments.find_segments(on_disk, chunk_samples=chunk)
    np.testing.assert_array_equal(
        segments.bounds,
        [[0, 99], [99, 100], [100, 101], [101, 700], [700, 1000]],
    )
    assert segments.sampling_rate == pytest.approx(1000, rel=1e-12)


@pytest.mark.parametrize("rate", [29_999, 29_999.4])
def test_true_rate_is_not_rounded(v2, rate):
    """Gaps do not bias the rate, and it need not be a whole number."""
    times = np.arange(300_000) / rate
    times[100_000:] += 12.3
    segments = v2.segments.find_segments(times)
    assert segments.sampling_rate == pytest.approx(rate, abs=1e-4)


@pytest.mark.parametrize("bad", [np.nan, 0.0499, 0.0])
def test_timestamps_must_increase(v2, bad):
    times = np.arange(100) / 1000
    times[50] = bad if bad != 0.0499 else times[49]
    with pytest.raises(ValueError, match="after sample 49"):
        v2.segments.find_segments(times, chunk_samples=20)


@pytest.mark.parametrize("times", [[1.0], [1.0, 1.001, 5.0, 5.001]])
def test_few_timestamps(v2, times):
    times = np.array(times)
    if len(times) == 1:
        with pytest.raises(ValueError, match="at least 2"):
            v2.segments.find_segments(times)
    else:
        segments = v2.segments.find_segments(times)
        np.testing.assert_array_equal(segments.bounds, [[0, 2], [2, 4]])
        assert segments.sampling_rate == pytest.approx(1000)


def _with_gaps(first_after_gap, n_time=200_000, rate=1000.0):
    times = np.arange(n_time) / rate
    for first in first_after_gap:
        times[first:] += 0.5
    return times


def test_segments_from_valid_times(v2, tmp_path):
    """Valid times as ``Raw`` stores them give the same segments."""
    from spyglass.utils.nwb_helper_fn import get_valid_intervals

    times = _with_gaps([500, 501, 90_000])
    valid = get_valid_intervals(times, 1000.0, 1.75, 0)
    expected = v2.segments.find_segments(times)
    with h5py.File(tmp_path / "times.h5", "w") as f:
        found = v2.segments.segments_from_valid_times(
            f.create_dataset("t", data=times), valid[::-1]
        )
    np.testing.assert_array_equal(found.bounds, expected.bounds)
    np.testing.assert_array_equal(found.times, expected.times)
    assert found.sampling_rate == expected.sampling_rate


def test_segments_from_shortened_valid_times(v2, monkeypatch):
    """They are followed to the gap, or as far as a filter reaches."""
    monkeypatch.setattr(v2.segments, "_LOOK_AROUND", 1000)
    times = _with_gaps([500, 90_000])
    inside = [[600, 700], [1500, 1600], [50_000, 60_000], [199_900, 199_950]]
    found = v2.segments.segments_from_valid_times(times, times[inside])
    np.testing.assert_array_equal(
        found.bounds, [[500, 2601], [49_000, 61_001], [198_900, 200_000]]
    )
    assert found.sampling_rate == pytest.approx(1000)
    with pytest.raises(ValueError, match="no sample"):
        v2.segments.segments_from_valid_times(times, np.array([[900, 901]]))


def test_segments_from_valid_times_read_little(v2):
    """A long recording is looked up, not read."""

    class Counted:
        n_read = 0

        def __init__(self, values):
            self.values = values

        def __len__(self):
            return len(self.values)

        def __getitem__(self, item):
            found = self.values[item]
            self.n_read += np.size(found)
            return found

    times = Counted(np.arange(20_000_000) / 30_000)
    valid = np.array([[0, 300], [400, 600]])
    segments = v2.segments.segments_from_valid_times(times, valid)
    assert segments.sampling_rate == pytest.approx(30_000)
    assert times.n_read < 1_500_000


def test_evenly_spaced_segments(v2, make_segments):
    times, segments = make_segments([1000, 1, 73])
    found_times, found = v2.segments.evenly_spaced_segments(
        segments.times, segments.sampling_rate
    )
    np.testing.assert_allclose(found_times, times, atol=1e-12)
    np.testing.assert_array_equal(found.bounds, segments.bounds)
    np.testing.assert_array_equal(found.times, segments.times)


def test_series_with_only_a_rate(v2):
    """Times are computed on demand from the rate and the starting time."""
    series = TimeSeries(
        name="x",
        data=np.zeros(1000),
        unit="V",
        rate=29_999.0,
        starting_time=5.0,
    )
    times = v2.segments.get_timestamps(series)
    expected = 5 + np.arange(1000) / 29_999
    assert len(times) == 1000
    np.testing.assert_allclose(times[:], expected, rtol=1e-15)
    np.testing.assert_allclose(times[10:20:3], expected[10:20:3], rtol=1e-15)
    assert times[999] == pytest.approx(expected[-1], rel=1e-15)

    segments = v2.segments.find_segments(times)
    np.testing.assert_array_equal(segments.bounds, [[0, 1000]])
    np.testing.assert_allclose(segments.times, expected[[[0, -1]]])
    assert segments.sampling_rate == 29_999.0

    grid = v2.segments.plan_output(times, segments, [[5.01, 5.02]], 30)
    kept = grid.read_timestamps(times)
    np.testing.assert_allclose(kept, expected[grid.input_indices()])
    assert kept[0] >= 5.01 and kept[-1] <= 5.02


def test_series_with_timestamps(v2):
    stored = np.arange(10) / 7
    series = TimeSeries(
        name="x", data=np.zeros(10), unit="V", timestamps=stored
    )
    np.testing.assert_array_equal(v2.segments.get_timestamps(series)[:], stored)


def test_ignored_starting_time_is_refused(v2):
    """``Raw`` writes valid times from zero whatever the starting time."""
    regular = v2.segments.RegularTimestamps
    check = v2.segments.check_raw_valid_times
    with pytest.raises(ValueError, match=r"\[\[5.0, 15.0\]\]"):
        check(regular(10_000, 1000.0, 5.0), np.array([[0, 10]]))
    with pytest.raises(ValueError, match="run from -5.0 to 5.0 s"):
        check(regular(10_000, 1000.0, -5.0), np.array([[0, 10]]))
    with pytest.raises(ValueError, match="starting_time"):
        # Shortened, but still counted from zero.
        check(regular(10_000, 1000.0, 50.0), np.array([[2, 3], [4, 8]]))
    check(regular(10_000, 1000.0, 5.0), np.array([[5, 15]]))
    check(regular(10_000, 1000.0, 0.0), np.array([[0, 10]]))
    check(5 + np.arange(10_000) / 1000, np.array([[0, 10]]))


@pytest.mark.parametrize("start", [-5.0, 0.0, 5.0, 50.0])
def test_shortened_valid_times_are_accepted(v2, start):
    """Someone left out a noisy start, a noisy end and a middle part."""
    times = v2.segments.RegularTimestamps(10_000, 1000.0, start)
    shortened = start + np.array([[1.5, 4.0], [6.0, 9.5]])
    v2.segments.check_raw_valid_times(times, shortened)


def test_output_grid_starts_at_the_segment(v2, make_segments):
    """Kept samples are counted from the segment start, not the request."""
    times, segments = make_segments([100, 95])
    grid = v2.segments.plan_output(times, segments, [[0.012, 9]], 10)
    np.testing.assert_array_equal(
        grid.input_indices(), np.r_[20:100:10, 100:195:10]
    )
    np.testing.assert_array_equal(grid.output_bounds, [[0, 8], [8, 18]])
    np.testing.assert_array_equal(grid.segment_bounds, segments.bounds)
    np.testing.assert_array_equal(
        grid.read_timestamps(times), times[grid.input_indices()]
    )


@pytest.mark.parametrize(
    "intervals, expected",
    [
        ([[0.02, 0.04]], np.arange(20, 41, 10)),  # both ends included
        ([[0.0201, 0.0399]], [30]),
        ([[0, 0.05], [0.03, 0.08]], np.arange(0, 81, 10)),  # overlapping
        (
            [[0.06, 0.08], [0, 0.0505]],
            np.arange(0, 81, 10),
        ),  # no sample between
        ([[0.06, 0.08], [0, 0.03]], [0, 10, 20, 30, 60, 70, 80]),
        ([[-5, 50]], np.arange(0, 100, 10)),
    ],
)
def test_requested_samples(v2, make_segments, intervals, expected):
    """Each kept sample is stored once, however the requests overlap."""
    times, segments = make_segments([100])
    grid = v2.segments.plan_output(times, segments, intervals, 10)
    np.testing.assert_array_equal(grid.input_indices(), expected)


def test_grid_timestamps_across_read_chunks(v2, monkeypatch, make_segments):
    monkeypatch.setattr(v2.segments, "_TIME_CHUNK", 25)
    times, segments = make_segments([100, 1, 73])
    grid = v2.segments.plan_output(times, segments, [[0, 9]], 7)
    np.testing.assert_array_equal(
        grid.read_timestamps(times), times[grid.input_indices()]
    )
    assert grid.n_samples == 15 + 1 + 11


def test_grid_keeps_only_its_own_timestamps_in_memory(v2, monkeypatch):
    """Hours of raw timestamps take gigabytes."""
    monkeypatch.setattr(v2.segments, "_TIME_CHUNK", 30_000)
    times = v2.segments.RegularTimestamps(3_000_000, 30_000.0, 0.0)
    segments = v2.segments.find_segments(times)
    grid = v2.segments.plan_output(times, segments, [[0, 100]], 30)
    tracemalloc.start()
    kept = grid.read_timestamps(times)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(kept) == 100_000
    assert peak < 4 * kept.nbytes


@pytest.mark.parametrize(
    "intervals, message",
    [
        ([[0.2, 0.9]], "No samples to filter"),  # inside the gap
        ([[50, 60]], "No samples to filter"),
        ([[0.011, 0.019]], "No samples to filter"),  # between kept samples
        ([[0.05, 0.01]], "stop at or after"),
        ([[np.nan, 0.01]], "stop at or after"),
    ],
)
def test_bad_requests(v2, make_segments, intervals, message):
    times, segments = make_segments([100, 100])
    with pytest.raises(ValueError, match=message):
        v2.segments.plan_output(times, segments, intervals, 10)


def test_stored_segments_round_trip(v2):
    """Segments saved as times come back, even where no gap can be seen."""
    times = np.arange(300) / 1000
    stored = np.array([[times[0], times[99]], [times[100], times[299]]])
    segments = v2.segments.segments_from_times(times, stored, 999.9)
    np.testing.assert_array_equal(segments.bounds, [[0, 100], [100, 300]])
    assert segments.sampling_rate == 999.9
    for wrong in (stored[:1], stored[1:], stored + [[0, 0.01], [0, 0]]):
        with pytest.raises(ValueError, match="cover every sample once"):
            v2.segments.segments_from_times(times, wrong, 999.9)


def test_breaks_that_timestamps_do_not_show(v2):
    """Valid times end a segment, unless they left out samples in between."""
    hidden = 0.1003
    times = np.r_[np.arange(100) / 1000, hidden + np.arange(200) / 1000]
    found = v2.segments.find_segments(times)
    assert len(found.bounds) == 1
    stop, last = times[99], times[-1]
    for valid, bounds in (
        ([[0, stop], [hidden, last]], [[0, 100], [100, 300]]),
        ([[hidden, last], [0, stop]], [[0, 100], [100, 300]]),
        # As stored for raw data: a little wider than the samples.
        ([[-1e-7, stop + 1e-7], [hidden - 1e-7, 1]], [[0, 100], [100, 300]]),
        ([[0, 0.05], [0.06, last]], [[0, 300]]),
        ([[0, last], [0.01, stop], [hidden, 0.2]], [[0, 300]]),
        ([[0, last]], [[0, 300]]),
        ([[5, 6], [7, 8]], [[0, 300]]),
    ):
        split = v2.segments.split_at_breaks(times, found, np.array(valid))
        np.testing.assert_array_equal(split.bounds, bounds)
    split = v2.segments.split_at_breaks(
        times, found, np.array([[0, stop], [hidden, last]])
    )
    assert split.sampling_rate == pytest.approx(1000, abs=1e-6)
    assert found.sampling_rate < 999.9


def test_bounds_and_masks(v2):
    """Runs of marked samples end at segment edges."""
    segments = np.array([[0, 5], [5, 6], [6, 12]])
    mask = np.array([0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1], dtype=bool)
    bounds = v2.segments.mask_to_bounds(mask, segments)
    np.testing.assert_array_equal(
        bounds, [[1, 3], [4, 5], [5, 6], [6, 8], [11, 12]]
    )
    np.testing.assert_array_equal(v2.segments.bounds_to_mask(bounds, 12), mask)
    np.testing.assert_array_equal(
        v2.segments.widen_bounds(bounds, 2, segments),
        [[0, 5], [2, 5], [5, 6], [6, 10], [9, 12]],
    )
