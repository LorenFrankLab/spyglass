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
def plotted(tables, waves, make_lfp, detect_in, add_target):
    """Bands of electrodes 2 (minus 5) and 5, with one artifact removed."""
    tables.artifact_params.insert1(
        {
            "lfp_artifact_params_name": "mad half",
            "algorithm": "mad",
            "params": {
                "mad_thresh": 6,
                "proportion_above_thresh": 0.5,
                "removal_window_ms": 50,
            },
        }
    )
    merge_id, group = make_lfp("LFPV2", waves.name, "plot", waves.electrodes)
    key = {
        **detect_in(waves.name, merge_id, "mad half"),
        **tables.band_group.create_group(
            waves.name, group, "plot", [2, 5], {2: 5}
        ),
        "target_interval_list_name": add_target(
            waves.name, "both pulses", [[55, 75]]
        ),
    }
    bands = {}
    for name in ("theta_5_11", "ripple_150_250"):
        band_key = tables.band_selection.insert_selection(
            {**key, "lfp_band_params_name": name}
        )
        tables.band.populate(band_key)
        bands[name] = tables.band & band_key
    return bands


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
        times, signal, times, signal, none, np.array([[0, 1]]), "a", "b"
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
