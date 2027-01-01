"""Figures of the filters and bands, on waves that are known."""

import numpy as np
import pytest


@pytest.fixture
def plt(monkeypatch):
    """pyplot without a window. Showing a figure is left to the caller."""
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda *a, **k: pytest.fail("shown"))
    yield plt
    plt.close("all")


@pytest.fixture(scope="module")
def make_band(waves, make_band_key, populate_band, add_target):
    """Make a band of ``waves``, with only the first pulse removed."""
    target = add_target(waves.name, "both pulses", [[55, 75]])

    def make(electrodes, references, params):
        return populate_band(
            make_band_key(
                waves.name,
                electrodes,
                references,
                lfp_group="plot",
                band_group=f"{electrodes} {references}",
                artifacts="mad half",
                params=params,
                target=target,
            )
        )

    return make


@pytest.fixture(scope="module")
def plotted(make_band):
    """Bands of electrodes 2 (minus 5) and 5, with one artifact removed."""
    return {
        name: make_band([2, 5], {2: 5}, name)
        for name in ("theta_5_11", "ripple_150_250")
    }


def _spans(ax, start):
    """Shaded times of each kind, in seconds of the recording."""
    return {
        shade.get_label(): np.array(
            [
                [path.vertices[:, 0].min(), path.vertices[:, 0].max()]
                for path in shade.get_paths()
            ]
        )
        + start
        for shade in ax.collections
        if not shade.get_label().startswith("_")
    }


@pytest.mark.parametrize("electrode, reference", [(2, 5), (5, None)])
def test_plot_example_draws_the_waves(
    plt, waves, plotted, electrode, reference
):
    fig = plotted["theta_5_11"].plot_example(electrode, 65, 1)
    top, bottom = fig.axes
    times = 65 + np.arange(1001) / 1000
    x, y = top.lines[0].get_data()
    np.testing.assert_allclose(x, times - 65, atol=1e-9)
    theta, ripple = (
        waves.analytic(band, electrode, reference, times).real
        for band in ("theta", "ripple")
    )
    np.testing.assert_allclose(y, theta + ripple, atol=2)
    for line in bottom.lines:
        np.testing.assert_allclose(line.get_xdata(), times - 65, atol=1e-9)
        np.testing.assert_allclose(line.get_ydata(), theta, atol=2)
    assert "65.000 s" in bottom.get_xlabel()
    minus = f" minus electrode {reference}" if reference else ""
    title = f"electrode {electrode}{minus}"
    assert top.get_title("left").endswith(title)
    assert bottom.get_title("left").endswith(title)
    assert "theta_5_11" in bottom.get_title("left")
    assert top.get_ylabel() == bottom.get_ylabel() == "uV"
    assert _spans(top, 65) == {}


def test_plot_example_marks_what_is_not_valid(plt, tables, plotted):
    """By default around the first artifact, with its margins."""
    band = plotted["ripple_150_250"]
    fig = band.plot_example()
    artifact = (tables.artifacts & band.fetch1("KEY")).fetch1("artifact_times")
    start = artifact.mean() - 1
    values = band.fetch1_dataframe(include_invalid=True)[2]
    values = values[(values.index >= start) & (values.index <= start + 2)]
    valid = band.fetch1_dataframe()[2][values.index]
    assert valid.isna().any() and valid.notna().any()
    first = values.index[0]
    top, bottom = fig.axes
    everything, only_valid = (line.get_ydata() for line in bottom.lines)
    np.testing.assert_array_equal(everything, values)
    np.testing.assert_array_equal(only_valid, valid)
    assert top.lines[0].get_ydata().max() < 3000  # minus the reference

    margin = 0.053  # found from the coefficients by hand
    for ax in fig.axes:
        spans = _spans(ax, first)
        # Each shade reaches up to the next sample.
        np.testing.assert_allclose(
            spans["artifact"], artifact + [[0, 0.001]], atol=1e-6
        )
        np.testing.assert_allclose(
            spans["not valid"],
            [
                [artifact[0, 0] - margin, artifact[0, 0]],
                [artifact[0, 1] + 0.001, artifact[0, 1] + margin + 0.001],
            ],
            atol=1e-6,
        )


def test_plot_example_shades_who_had_the_artifact(plt, waves, make_band):
    """The pulse at 70 s is only on electrode 9."""
    start = waves.pulses["electrode 9"] - 0.5
    spans = {}
    for reference in (9, 5):
        band = make_band([2, 9], {2: reference}, "ripple_150_250")
        for electrode in (2, 9):
            axes = band.plot_example(electrode, start, 1).axes
            top, bottom = (_spans(ax, start) for ax in axes)
            assert list(top) == list(bottom)
            spans[reference, electrode] = top
    # Removed from every electrode, because it was subtracted from one.
    for electrode in (2, 9):
        removed = spans[9, electrode]
        assert list(removed) == ["artifact", "not valid"]
        ((begin, end),) = removed["artifact"]
        assert begin < start + 0.5 and end > start + 0.52
    # Otherwise it stays, and only electrode 9 has it.
    assert spans[5, 2] == {}
    assert list(spans[5, 9]) == ["artifact left in"]
    np.testing.assert_allclose(
        spans[5, 9]["artifact left in"], removed["artifact"]
    )


def test_plot_example_shows_the_lfp_before_referencing(plt, waves, make_band):
    """A pulse on both electrodes only shows there."""
    start = waves.pulses["all"] - 0.5
    band = make_band([2, 5], {2: 5}, "ripple_150_250")
    top = band.plot_example(2, start, 1).axes[0]
    minus_reference, alone = (line.get_ydata() for line in top.lines)
    assert np.abs(alone).max() > 2000 > 1000 > np.abs(minus_reference).max()
    assert top.lines[1].get_label() == "before subtracting the reference"
    assert len(band.plot_example(5, start, 1).axes[0].lines) == 1


def test_plot_example_of_an_artifact_that_was_left_in(plt, waves, make_band):
    """In the middle of the plot, and only if the electrode has one."""
    band = make_band([2, 9], {2: 5}, "ripple_150_250")
    axes = band.plot_example(9, left_in=True).axes
    first = float(axes[1].get_xlabel().split()[2])
    ((begin, end),) = _spans(axes[0], first)["artifact left in"]
    assert begin < waves.pulses["electrode 9"] + 0.01 < end
    assert (begin + end) / 2 == pytest.approx(first + 1, abs=0.002)
    with pytest.raises(ValueError, match=r"electrode 2 was left.*some: \[9\]"):
        band.plot_example(2, left_in=True)


@pytest.fixture(scope="module")
def long_artifacts(ingest_recording, make_band_key, populate_band, add_target):
    """Make a band of a recording with artifacts at 10-14 s and 20-21 s."""
    times = np.arange(300_000) / 10_000
    signal = 100 * np.sin(2 * np.pi * 8 * times)
    for start, stop in ((10, 14), (20, 21)):
        hit = (times >= start) & (times < stop)
        signal[hit] += 3000 * np.sin(2 * np.pi * 3 * times[hit])
    name = ingest_recording("lfpv2long", signal[:, None], [3], timestamps=times)

    def make(params, target):
        return populate_band(
            make_band_key(
                name,
                [3],
                lfp_electrodes=[3],
                params=params,
                target=add_target(name, f"from {target[0]} s", [target]),
            )
        )

    return make


@pytest.mark.parametrize(
    "params, target, expected",
    [
        ("ripple_150_250", [5, 30], 10),  # the edge with valid times before it
        ("ripple_150_250", [12, 30], 14),  # valid times only after it
        ("theta_5_11", [5, 30], 10),
        ("theta_5_11", [16, 30], 20),  # its margins do not fit with it
        ("ripple_150_250", [16, 30], 20.5),  # all of it fits
    ],
)
def test_plot_example_of_a_long_artifact(
    plt, long_artifacts, params, target, expected
):
    """The default plot always has some valid times in it."""
    band = long_artifacts(params, target)
    axes = band.plot_example().axes
    times, drawn = axes[1].lines[1].get_data()
    assert np.mean(np.isfinite(drawn)) > 0.2
    first = float(axes[1].get_xlabel().split()[2])
    assert first + times[-1] / 2 == pytest.approx(expected, abs=0.05)
    assert "artifact" in _spans(axes[0], first)


def test_plot_example_electrode_and_time(plt, plotted):
    band = plotted["theta_5_11"]
    assert "electrode 5" == band.plot_example(5).axes[0].get_title("left")[-11:]
    with pytest.raises(ValueError, match=r"9 is not in this band.*\[2, 5\]"):
        band.plot_example(9)
    with pytest.raises(ValueError, match="no samples from 10 to"):
        band.plot_example(start=10)


def test_plot_breaks_the_line_at_a_gap(plt, tables):
    from spyglass.lfp.v2.plotting import plot_band_window

    times = np.r_[0:0.1:0.001, 0.5:0.6:0.001]
    signal = np.sin(times)
    none = np.empty((0, 2))
    fig = plot_band_window(
        times, signal, times, signal, none, none, np.array([[0, 1]]), "a", "b"
    )
    x, y = fig.axes[0].lines[0].get_data()
    assert np.flatnonzero(np.isnan(y)).tolist() == [100]
    np.testing.assert_array_equal(np.delete(y, 100), signal)


@pytest.mark.parametrize(
    "table, name, rate, edges, margin_ms",
    [
        ("params", "lowpass_400_1khz", 30_000, (400, 500), 161 / 30),
        ("band_params", "theta_5_11", 1000, (4, 5, 11, 12), 553),
    ],
)
def test_plot_response(
    plt, tables, design_reference, table, name, rate, edges, margin_ms
):
    table = getattr(tables, table)
    row = table & {table.primary_key[0]: name}
    by_frequency, by_time = row.plot_response().axes
    coefficients = design_reference(edges, rate)
    lag, drawn = by_time.lines[0].get_data()
    np.testing.assert_allclose(drawn, coefficients)
    assert lag[len(lag) // 2] == 0
    np.testing.assert_allclose(np.diff(lag), 1000 / rate)
    assert f"{margin_ms:.3g} ms" in by_time.get_title("left")

    frequency, gain = by_frequency.lines[0].get_data()
    stop = frequency >= edges[-1]
    keep = (frequency <= edges[-2]) & (
        frequency >= (edges[1] if len(edges) == 4 else 0)
    )
    np.testing.assert_allclose(gain[keep], 0, atol=0.1)
    assert gain[stop].max() < -40
    # One frequency, summed by hand.
    i = np.argmin(np.abs(frequency - (edges[-1] + edges[-2]) / 2))
    phase = 2 * np.pi * frequency[i] * lag / 1000
    by_hand = 20 * np.log10(np.abs(np.sum(coefficients * np.cos(phase))))
    assert gain[i] == pytest.approx(by_hand, abs=1e-3)

    with pytest.raises(KeyError, match="1 entry"):
        table().plot_response()


def test_filter_plot_at_another_rate(plt, tables):
    row = tables.band_params & {"lfp_band_params_name": "ripple_150_250"}
    assert "2000 Hz" in row.plot_response(2000.0).get_suptitle()


def test_shaded_parts_of_the_filter_plot(plt, tables):
    """The passband on the left, and the margin in ms on the right."""
    row = tables.band_params & {"lfp_band_params_name": "ripple_150_250"}
    by_frequency, by_time = row.plot_response().axes
    for ax, expected in ((by_frequency, [150, 250]), (by_time, [-53, 53])):
        (patch,) = ax.patches
        box = patch.get_extents().transformed(ax.transData.inverted())
        np.testing.assert_allclose([box.x0, box.x1], expected, atol=1e-6)


@pytest.mark.parametrize(
    "params, duration_s", [("theta_5_11", 4 * 0.553), ("ripple_150_250", 2)]
)
def test_plot_example_without_artifacts(
    plt, waves, make_band_key, populate_band, add_target, params, duration_s
):
    """It starts with the valid times."""
    target = add_target(waves.name, "no pulse", [[52, 54], [55, 57]])
    band = populate_band(
        make_band_key(
            waves.name, artifacts="none", params=params, target=target
        )
    )
    bottom = band.plot_example().axes[1]
    assert "52.000 s" in bottom.get_xlabel()
    last = bottom.lines[0].get_xdata()[-1]
    assert last == pytest.approx(duration_s, abs=0.002)


def test_plot_example_starts_with_the_first_artifact(tables):
    """In time. Those of the references are listed last."""
    from spyglass.lfp.v2.lfp_band import _choose_start

    artifacts = np.array([[60, 60.1], [40, 40.1]])
    valid = np.array([[30, 39.9], [40.2, 59.9], [60.2, 80]])
    assert _choose_start(artifacts, valid, 0.1, 2) == pytest.approx(39.05)
