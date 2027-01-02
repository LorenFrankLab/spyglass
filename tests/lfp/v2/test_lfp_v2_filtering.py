import tracemalloc

import h5py
import numpy as np
import pytest
from scipy.signal import freqz

LOWPASS = (400, 500)
RIPPLE = (140, 150, 250, 260)
THETA = (4, 5, 11, 12)
UNEVEN = (2, 4, 8, 20)


@pytest.mark.parametrize(
    "edges, rate",
    [
        (LOWPASS, 30_000),
        (LOWPASS, 29_999),
        (THETA, 999.967),
        (UNEVEN, 1000),
    ],
)
def test_filter_response(v2, edges, rate):
    """Gain is 1 in the passband and tiny in both stopbands."""
    coefficients = v2.filtering.design_filter(edges, rate)
    np.testing.assert_array_equal(coefficients, coefficients[::-1])
    freq, response = freqz(coefficients, worN=2**17, fs=rate)
    gain = np.abs(response)
    if len(edges) == 2:
        in_pass, in_stop = freq <= edges[0], freq >= edges[1]
    else:
        in_pass = (freq >= edges[1]) & (freq <= edges[2])
        in_stop = (freq <= edges[0]) | (freq >= edges[3])
    assert np.abs(gain[in_pass] - 1).max() < 0.01
    assert gain[in_stop].max() < 0.01


@pytest.mark.parametrize(
    "edges, message",
    [
        ((400,), "2 frequencies"),
        ((1, 2, 3), "2 frequencies"),
        ((500, 400), "increasing"),
        ((0, 5, 11, 12), "increasing"),
        ((4, 5, 5, 12), "increasing"),
        ((400, np.nan), "increasing"),
        ((400, 500), "half the sampling rate"),
    ],
)
def test_bad_filter_edges(v2, edges, message):
    with pytest.raises(ValueError, match=message):
        v2.filtering.design_filter(edges, 1000)


@pytest.mark.parametrize(
    "coefficients, expected",
    [
        ([1.0], 1),
        ([0.04, 0.92, 0.04], 1),
        ([0.2, 0.6, -0.2], 2),
        ([-0.02, 0.2, 0.56, 0.2, -0.02], 2),
        ([0.06, 0.1, 0.68, 0.1, 0.06], 3),
    ],
)
def test_edge_margin_by_hand(v2, coefficients, expected):
    """Weights at the margin and beyond total less than 10%, absolute values."""
    coefficients = np.array(coefficients)
    assert v2.filtering.edge_margin_samples(coefficients) == expected


@pytest.mark.parametrize("edges, expected", [(RIPPLE, 53), (THETA, 553)])
def test_edge_margin_of_bands(v2, edges, expected):
    coefficients = v2.filtering.design_filter(edges, 1000)
    assert v2.filtering.edge_margin_samples(coefficients) == expected


@pytest.mark.parametrize(
    "rate, target, factor",
    [
        (30_000, 1000, 30),
        (29_999, 1000, 30),
        (30_003, 1000, 30),
        (24_414, 1000, 24),
        (999.967, 1000, 1),
        (999.967, None, 1),
    ],
)
def test_decimation(v2, rate, target, factor):
    """The factor is rounded to nearest and the true rate is kept."""
    assert v2.filtering.plan_decimation(rate, target, (400, 500)) == (
        factor,
        rate / factor,
    )


@pytest.mark.parametrize(
    "rate, target, edges, message",
    [
        (1000, 1400, (100, 200), "Cannot reach 1400"),
        (2500, 1000, (100, 200), "Cannot reach 1000"),
        (30_000, 1000, (400, 601), "alias"),
        (1000, 500, RIPPLE, "alias"),
    ],
)
def test_bad_output_rate(v2, rate, target, edges, message):
    with pytest.raises(ValueError, match=message):
        v2.filtering.plan_decimation(rate, target, edges)


def test_aliasing_limit(v2):
    """A stop frequency that folds exactly onto the pass edge is allowed."""
    v2.filtering.plan_decimation(30_000, 1000, (400, 600))


@pytest.mark.parametrize("rate", [30_000, 29_999])
def test_known_sinusoid(v2, rate):
    """int16 counts give the right amplitude, phase and times in microvolts."""
    times = 100 + np.arange(20 * rate) / rate
    segments = v2.segments.find_segments(times)
    amplitude, freq, uv_per_count = 800.0, 37.0, 0.195
    wave = amplitude * np.sin(2 * np.pi * freq * times)
    counts = np.round(wave / uv_per_count).astype(np.int16)[:, None]
    source = v2.sources.MicrovoltSource(
        counts, np.array([7]), np.array([0]), np.array([uv_per_count]), 0.0
    )
    plan = v2.filtering.plan_filter(LOWPASS, segments.sampling_rate, 1000)
    assert plan.output_rate == pytest.approx(rate / 30, rel=1e-9)
    grid = v2.segments.plan_output(
        times, segments, [[105, 115]], plan.decimation
    )
    lfp = v2.filtering.filter_and_decimate(source, plan.coefficients, grid)
    kept = grid.read_timestamps(times)

    assert lfp.dtype == np.float32
    np.testing.assert_allclose(np.diff(kept), 30 / rate, rtol=1e-6)
    expected = amplitude * np.sin(2 * np.pi * freq * kept)
    # The passband ripple of the filter is under 0.1%.
    np.testing.assert_allclose(lfp[:, 0], expected, atol=1e-3 * amplitude)


@pytest.mark.parametrize("decimation", [1, 30])
@pytest.mark.parametrize("chunk", [1, 29, 1000, 2000, 2001, 5000])
def test_output_does_not_depend_on_chunk(
    v2, make_lfp_like, as_source, make_segments, tmp_path, chunk, decimation
):
    """Chunks may end on a gap (2000), beside it, or hold less than a step."""
    x = make_lfp_like(0, 6000, 3)
    times, segments = make_segments([2000, 500, 3500], rate=30_000.0)
    coefficients = v2.filtering.design_filter(LOWPASS, 30_000)
    grid = v2.segments.plan_output(times, segments, [[0, 9]], decimation)
    if chunk == 1 and decimation == 1:
        chunk = 11  # one sample at a time takes minutes and tests no more
    whole = v2.filtering.filter_and_decimate(
        as_source(x), coefficients, grid, chunk_samples=10**9
    )
    with h5py.File(tmp_path / "x.h5", "w") as f:
        out = f.create_dataset("out", whole.shape, dtype="f4")
        v2.filtering.filter_and_decimate(
            as_source(f.create_dataset("x", data=x)),
            coefficients,
            grid,
            chunk_samples=chunk,
            out=out,
        )
        np.testing.assert_allclose(out[:], whole, atol=2e-4, rtol=0)


def test_each_side_of_a_gap_is_filtered_alone(
    v2, make_lfp_like, as_source, make_segments, filter_with_padding
):
    """Includes segments of 1 and 40 samples, far shorter than the filter."""
    lengths = [3000, 1, 40, 4000]
    x = make_lfp_like(1, sum(lengths), 2)
    times, segments = make_segments(lengths, rate=30_000.0)
    coefficients = v2.filtering.design_filter(LOWPASS, 30_000)
    grid = v2.segments.plan_output(times, segments, [[0, 9]], 30)
    lfp = v2.filtering.filter_and_decimate(as_source(x), coefficients, grid)
    expected = np.concatenate(
        [
            filter_with_padding(x[a:b], coefficients)[::30]
            for a, b in segments.bounds
        ]
    )
    np.testing.assert_allclose(lfp, expected, atol=1e-4, rtol=0)


def test_requests_share_samples(
    v2, make_lfp_like, as_source, filter_with_padding
):
    """Overlapping requests agree, and use data from outside the request."""
    x = make_lfp_like(2, 60_000, 2)
    times = np.arange(60_000) / 30_000
    segments = v2.segments.find_segments(times)
    coefficients = v2.filtering.design_filter(LOWPASS, 30_000)
    whole = filter_with_padding(x, coefficients)
    found = {}
    for request in ([0.31234, 1.2], [0.80001, 1.7]):
        grid = v2.segments.plan_output(times, segments, [request], 30)
        lfp = v2.filtering.filter_and_decimate(as_source(x), coefficients, grid)
        index = grid.input_indices()
        np.testing.assert_allclose(lfp, whole[index], atol=1e-4, rtol=0)
        found[len(found)] = dict(zip(index, lfp))
    shared = sorted(set(found[0]) & set(found[1]))
    assert len(shared) == 400
    np.testing.assert_allclose(
        [found[0][i] for i in shared],
        [found[1][i] for i in shared],
        atol=2e-4,
        rtol=0,
    )


def test_agrees_with_v1(v2, common, make_lfp_like, design_reference):
    """Interior samples match the v1 filter code within one raw count."""
    edges = (400, 425)
    x = np.round(make_lfp_like(3, 90_000, 3)).astype(np.int16)
    times = np.arange(90_000) / 30_000
    coefficients = design_reference(edges, 30_000)
    np.testing.assert_array_equal(
        v2.filtering.design_filter(edges, 30_000), coefficients
    )
    v1, v1_times = common.FirFilterParameters().filter_data(
        times, x, coefficients, np.array([[0, times[-1]]]), [2, 0], 30
    )

    segments = v2.segments.find_segments(times)
    grid = v2.segments.plan_output(times, segments, [[0, times[-1]]], 30)
    source = v2.sources.MicrovoltSource(
        x, np.array([12, 10]), np.array([2, 0]), np.ones(2), 0.0
    )
    lfp = v2.filtering.filter_and_decimate(source, coefficients, grid)
    np.testing.assert_array_equal(
        grid.read_timestamps(times)[: len(v1_times)], v1_times
    )
    interior = slice(107, len(v1_times) - 107)  # half length of the filter
    difference = lfp[: len(v1)][interior] - v1[interior]
    # v1 truncates to whole counts, so it differs, but by less than one.
    assert 0.1 < np.abs(difference).max() < 1.001


class _GeneratedData:
    """A recording that is never held in memory."""

    def __init__(self, n_time):
        self.shape = (n_time, 4)

    def __getitem__(self, item):
        rows, columns = item
        rows = np.arange(rows.start, rows.stop)
        columns = np.arange(4)[columns]
        return np.sin(rows[:, None] * 0.001 * (1 + columns)).astype(np.float32)


def _peak_megabytes(v2, n_time, chunk):
    source = v2.sources.MicrovoltSource(
        _GeneratedData(n_time), np.arange(4), np.arange(4), np.ones(4), 0.0
    )
    regular = v2.segments.RegularTimestamps(n_time, 30_000.0)
    segments = v2.segments.find_segments(regular)
    grid = v2.segments.plan_output(regular, segments, [[0, 1e9]], 30)
    coefficients = v2.filtering.design_filter(LOWPASS, 30_000)
    out = np.empty((grid.n_samples, 4), dtype=np.float32)
    tracemalloc.start()
    v2.filtering.filter_and_decimate(
        source, coefficients, grid, chunk_samples=chunk, out=out
    )
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    return peak


def test_memory_depends_on_chunk_not_length(v2):
    short, long = (
        _peak_megabytes(v2, n, 300_000) for n in (1_200_000, 6_000_000)
    )
    assert long < 1.05 * short
    assert _peak_megabytes(v2, 6_000_000, 1_500_000) > 2 * long


@pytest.mark.parametrize(
    "edges, rate, margin_ms",
    [
        ((400, 500), 30_000, 5),
        ((400, 425), 30_000, 19),
        ((140, 150, 250, 260), 1000, 53),
        ((4, 5, 11, 12), 1000, 553),
    ],
)
def test_margins_of_the_shipped_filters(v2, edges, rate, margin_ms):
    """As listed in the documentation."""
    plan = v2.filtering.plan_filter(edges, rate, 1000)
    assert round(1000 * plan.margin_s) == margin_ms


def test_description_names_pass_and_stop(v2):
    lowpass = v2.filtering.plan_filter((400, 500), 30_000, 1000)
    assert "pass 400 Hz, stop 500 Hz" in lowpass.describe()
