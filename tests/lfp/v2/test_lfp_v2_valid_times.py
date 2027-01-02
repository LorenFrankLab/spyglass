import numpy as np
import pytest

NO_ARTIFACTS = np.empty((0, 2), dtype=int)


def test_lfp_margin_only_at_gaps_and_ends(v2, make_segments):
    """The edge of a request inside continuous data keeps its samples."""
    times, segments = make_segments([1000, 1000])
    # The second segment starts at 2.0 s, a second later than without a gap.
    grid = v2.segments.plan_output(times, segments, [[0.25, 2.5]], 10)
    valid = v2.valid.lfp_valid_times(grid, times, 25, 0.0)
    # The last raw sample of the first segment is 999, so 974 is the limit.
    np.testing.assert_allclose(valid, [[0.25, 0.97], [2.03, 2.5]])


@pytest.mark.parametrize("step", [1, 7, 30])
def test_lfp_margin_sample_by_sample(v2, make_segments, step):
    """Every kept sample outside the margin is valid, and no other."""
    lengths = [400, 90, 1000, 61]
    times, segments = make_segments(lengths)
    requests = [[0.013, 0.2], [0.33, 1.44], [2.6, 2.9], [3.1, 9]]
    grid = v2.segments.plan_output(times, segments, requests, step)
    valid = v2.valid.lfp_valid_times(grid, times, 37, 0.0)
    stops = np.cumsum(lengths)
    expected = [
        times[i]
        for i in grid.input_indices()
        for segment in [np.searchsorted(stops, i, side="right")]
        if 37 <= i - (stops[segment] - lengths[segment])
        and i < stops[segment] - 37
    ]
    kept = times[grid.input_indices()]
    is_valid = v2.valid.samples_in_intervals(kept, valid)
    np.testing.assert_array_equal(kept[is_valid], expected)
    assert np.isin(valid, expected).all()


def test_lfp_short_stretches_are_dropped(v2, make_segments):
    times, segments = make_segments([1000, 200, 40])
    grid = v2.segments.plan_output(times, segments, [[0, 99]], 1)
    find = v2.valid.lfp_valid_times
    np.testing.assert_allclose(
        find(grid, times, 25, 0.149), [[0.025, 0.974], [2.025, 2.174]]
    )
    np.testing.assert_allclose(find(grid, times, 25, 0.15), [[0.025, 0.974]])
    with pytest.raises(ValueError, match="shorter than 1.0 s"):
        find(grid, times, 25, 1.0)
    with pytest.raises(ValueError, match="filter margin at gaps and ends"):
        find(grid, times, 500, 0.0)


def _band_by_hand(times, lengths, target, source, artifacts, margin):
    """Decide sample by sample whether it is valid."""
    stops = np.cumsum(lengths)
    keep = []
    for i, t in enumerate(times):
        segment = np.searchsorted(stops, i, side="right")
        a, b = stops[segment] - lengths[segment], stops[segment]
        keep.append(
            any(x <= t <= y for x, y in target)
            and any(x <= t <= y for x, y in source)
            and a + margin <= i < b - margin
            and not any(
                x - margin <= i < y + margin and a <= x < b
                for x, y in artifacts
            )
        )
    return np.array(keep)


def test_band_valid_times(v2, make_segments):
    """Artifacts that end one segment and start the next are both removed."""
    lengths = [500, 300, 20, 400]
    times, segments = make_segments(lengths)
    target = np.array([[0.05, 1.9], [3.0, 4.1]])
    source = np.array([[0.01, 0.6], [1.0, 4.08]])
    artifacts = np.array([[200, 210], [490, 500], [500, 505], [1000, 1001]])
    args = (target, source, artifacts, 12)
    valid = v2.valid.band_valid_times(times, segments, *args, 0.0)
    expected = _band_by_hand(times, lengths, *args)
    np.testing.assert_array_equal(
        v2.valid.samples_in_intervals(times, valid), expected
    )
    np.testing.assert_allclose(
        valid,
        [
            times[[50, 187]],
            times[[222, 477]],
            times[[517, 787]],
            times[[832, 987]],
            times[[1013, 1080]],
        ],
    )


def test_artifact_free_times(v2, make_segments):
    """A gap still splits the times, and nothing beside an artifact is lost."""
    times, segments = make_segments([100, 100])
    free = v2.valid.artifact_free_times(
        times,
        segments,
        np.array([[0.01, 9]]),
        np.array([times[[20, 29]], times[[190, 199]]]),
    )
    np.testing.assert_allclose(
        free, [times[[10, 19]], times[[30, 99]], times[[100, 189]]]
    )


def test_segment_shorter_than_its_margins(v2, make_segments):
    """Two margins that overlap remove the segment and nothing beside it."""
    times, segments = make_segments([100, 10, 100])
    everything = np.array([[0, 9]])
    valid = v2.valid.band_valid_times(
        times, segments, everything, everything, NO_ARTIFACTS, 20, 0.0
    )
    np.testing.assert_allclose(valid, times[[[20, 79], [130, 189]]])


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(target=[[50, 60]]), "target interval"),
        (dict(source=[[1.5, 1.6]]), "valid times of the LFP"),
        (dict(artifacts=[[0, 1000]]), "artifacts"),
        (dict(margin=500), "margin at gaps and ends"),
        (dict(min_segment_s=2.0), "shorter than 2.0 s"),
    ],
)
def test_error_names_the_step(v2, make_segments, change, message):
    times, segments = make_segments([1000])
    args = dict(
        target=[[0, 1]],
        source=[[0, 1]],
        artifacts=NO_ARTIFACTS,
        margin=10,
        min_segment_s=0.1,
    )
    args.update(change)
    with pytest.raises(ValueError, match=message):
        v2.valid.band_valid_times(
            times, segments, *(np.asarray(v) for v in args.values())
        )


def test_overlap_any(v2):
    others = np.array([[1, 2], [4, 5]])
    times = np.array([[0, 0.5], [0, 1], [1.2, 1.3], [2.5, 3], [3, 9], [6, 7]])
    np.testing.assert_array_equal(
        v2.valid.overlap_any(times, others),
        [False, True, True, False, True, False],
    )
