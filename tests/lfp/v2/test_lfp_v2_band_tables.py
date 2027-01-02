"""Tables that make bands, from raw data to phase, for every source of LFP.

The recording has known theta and ripple waves, so the right band is known
without filtering.
"""

import ast
import re

import numpy as np
import pandas as pd
import pytest
from scipy.signal import hilbert

SOURCES = ["LFPV1", "LFPV2", "ImportedLFP"]
EDGES = {"theta_5_11": (4, 5, 11, 12), "ripple_150_250": (140, 150, 250, 260)}
# Edge margin at 1 kHz in samples, found from the coefficients by hand.
MARGIN = {"theta_5_11": 553, "ripple_150_250": 53}
RAW_TIMES = "raw data valid times"


def _phase_error(phase, analytic):
    """Largest difference from the expected phase, in degrees.

    The expected phase is 0 at the lowest point of the wave.
    """
    expected = np.angle(analytic) + np.pi
    difference = np.angle(np.exp(1j * (phase - expected)))
    return np.degrees(np.nanmax(np.abs(difference)))


# --------------------------------- The chain ---------------------------------


@pytest.mark.parametrize("params", EDGES)
@pytest.mark.parametrize("source", SOURCES)
def test_raw_to_band(
    tables,
    waves,
    make_band_key,
    populate_band,
    add_target,
    design_reference,
    source,
    params,
):
    """Amplitude, phase and power are right in uV, and artifacts are left out."""
    references = {2: 9, 5: None}
    target = add_target(waves.name, "both pulses", [[55.0005, 75.0]])
    key = make_band_key(
        waves.name,
        [5, 2],
        {2: 9},
        source=source,
        band_group="2 to 9",
        params=params,
        target=target,
    )
    row = populate_band(key)
    band = row.fetch1_dataframe()
    phase = row.compute_signal_phase()
    power = row.compute_signal_power()

    # Only the target, at the LFP's own samples.
    times = band.index.to_numpy()
    np.testing.assert_allclose(times, 55.001 + np.arange(20_000) / 1000)
    assert list(band.columns) == [2, 5]
    assert band.attrs["unit"] == "uV"
    assert row.fetch1("lfp_band_sampling_rate") == pytest.approx(1000, abs=1e-6)
    margin = MARGIN[params] / 1000
    assert row.fetch1("edge_margin_s") == pytest.approx(margin)

    # NaN from a margin before each artifact to a margin after it. The second
    # pulse is only on the reference.
    shared = (tables.artifacts & key).fetch1("artifact_times")
    on_reference = (
        tables.artifacts.Electrode & key & {"electrode_id": 9}
    ).fetch1("artifact_times")
    assert not np.any(np.abs(shared - waves.pulses["electrode 9"]) < 1)
    assert np.any(np.abs(on_reference - waves.pulses["electrode 9"]) < 1)
    artifacts = np.concatenate([shared, on_reference])
    distance = np.min(
        [np.maximum(start - times, times - stop) for start, stop in artifacts],
        axis=0,
    )
    is_valid = distance > margin + 1e-4
    assert 0.01 < np.mean(~is_valid) < 0.15
    for frame in (band, phase, power):
        np.testing.assert_array_equal(
            frame.notna(), np.column_stack([is_valid, is_valid])
        )
        assert frame.attrs["valid_times"] == band.attrs["valid_times"]
    edges = np.flatnonzero(np.diff(np.r_[False, is_valid, False]))
    np.testing.assert_allclose(
        band.attrs["valid_times"],
        np.column_stack([times[edges[::2]], times[edges[1::2] - 1]]),
    )

    # Beyond half the filter, nothing is left of an artifact.
    half_filter = len(design_reference(EDGES[params], 1000)) // 2 / 1000
    is_clean = distance > half_filter
    assert np.mean(is_clean) > 0.3
    name = params.split("_")[0]
    for electrode, reference in references.items():
        analytic = waves.analytic(name, electrode, reference, times)
        amplitude = np.abs(analytic[0])
        error = np.abs(band[electrode] - analytic.real).to_numpy()
        assert error[is_clean].max() < 0.01 * amplitude + 0.2
        assert np.nanmax(error) < 0.1 * amplitude
        assert _phase_error(phase[electrode], analytic) < 6
        np.testing.assert_allclose(
            power[electrode][is_clean], amplitude**2, rtol=0.05
        )

    # The interval that others can use holds the same valid times.
    interval = (tables.intervals & row.fetch1()).fetch1()
    assert interval["interval_list_name"].startswith("lfp_band_v2_")
    assert interval["pipeline"] == "lfp_band_v2"
    assert interval["valid_times"].tolist() == band.attrs["valid_times"]


def test_stored_series(tables, waves, make_band_key, populate_band, add_target):
    """The file says that some samples are not data, and holds them."""
    key = make_band_key(
        waves.name,
        [2, 5],
        {2: 9},
        band_group="2 to 9",
        target=add_target(waves.name, "first pulse", [[58, 62]]),
    )
    row = populate_band(key)
    try:
        series = row.fetch_nwb()[0]["lfp_band"]
        assert series.data.dtype == np.float32
        assert series.conversion == 1e-6
        times, values = series.timestamps[:], series.data[:]
        for text in ("straight line", "not data", "mad_default", "{2: 9, 5"):
            assert text in series.description
        for text in ("bandpass", "4.0 Hz", "5.0 to 11.0 Hz", "12.0 Hz"):
            assert text in series.filtering
    finally:
        row.close_nwb()
    # The target and a margin on each side.
    assert times[0] == pytest.approx(58 - 0.553)
    assert times[-1] == pytest.approx(62 + 0.553)
    np.testing.assert_array_equal(
        row.fetch1("segment_times"), [[times[0], times[-1]]]
    )

    everything = row.fetch1_dataframe(include_invalid=True)
    np.testing.assert_array_equal(everything, values[553:-553])
    valid = row.fetch1_dataframe()
    assert everything.notna().all(axis=None)
    assert valid.isna().any(axis=None)
    np.testing.assert_array_equal(
        valid, everything.where(valid.notna(), np.nan)
    )


def _check_refused(tables, key):
    """A changed band is not reused. Returns the message, which deletes it."""
    with pytest.raises(ValueError, match="changed after this band") as error:
        tables.band_selection.insert_selection(key)
    message = str(error.value)
    printed = re.search(r"\(LFPBandV2 & (.*)\)\.delete\(\)", message)[1]
    assert (tables.band & ast.literal_eval(printed)).fetch("KEY") == [key]
    return message


def test_target_that_was_edited(
    tables, waves, make_band_key, populate_band, add_target
):
    """A band keeps its times, and is not reused for other ones."""
    target = add_target(waves.name, "edited", [[52, 56]])
    key = make_band_key(waves.name, target=target)
    row = populate_band(key)
    before = row.fetch1_dataframe()
    interval = {"nwb_file_name": waves.name, "interval_list_name": target}

    def edit(times):
        tables.intervals.update1({**interval, "valid_times": np.array(times)})

    edit([[53.0, 54.5]])
    after = row.fetch1_dataframe()
    pd.testing.assert_frame_equal(after, before)
    assert after.attrs == before.attrs
    np.testing.assert_array_equal(row.fetch1("target_times"), [[52, 56]])
    _check_refused(tables, key)

    # The LFP ends at 80 s, so what lies beyond it does not matter.
    edit([[52.0, 56.0], [90.0, 95.0]])
    assert tables.band_selection.insert_selection(key) == key


@pytest.mark.parametrize("edit", ["reference", "electrode"])
def test_references_that_were_edited(
    tables, waves, make_band_key, populate_band, add_target, edit
):
    """A band keeps its references, and is not reused for other ones."""
    target = add_target(waves.name, "quiet", [[52, 56]])
    group = f"edited {edit}"
    key = make_band_key(
        waves.name, [2], {2: 5}, band_group=group, target=target
    )
    row = populate_band(key)
    before = row.fetch1_dataframe()
    members = tables.band_group.Electrode
    member = (members & key).fetch1()
    if edit == "reference":
        members.update1({**member, "reference_electrode_id": 9})
        now = {2: 9}
    else:
        members.insert1({**member, "electrode_id": 11})
        now = {2: 5, 11: 5}

    pd.testing.assert_frame_equal(row.fetch1_dataframe(), before)
    assert row.fetch1("electrode_references") == {2: 5}
    assert "minus electrode 5" in _titles(row.plot_example())
    assert f"{{2: 5}} then, {now} now" in _check_refused(tables, key)


def _titles(fig):
    import matplotlib.pyplot as plt

    plt.close(fig)
    return " ".join(ax.get_title(loc="left") for ax in fig.axes)


def test_says_how_many_samples_are_nan(
    tables, waves, make_band_key, populate_band, add_target, monkeypatch
):
    target = add_target(waves.name, "first pulse", [[58, 62]])
    row = populate_band(make_band_key(waves.name, target=target))
    messages = []
    monkeypatch.setattr(
        tables.band, "_info_msg", lambda self, message: messages.append(message)
    )
    n_nan = row.fetch1_dataframe().isna().any(axis=1).sum()
    assert messages == [
        f"{n_nan} of 4001 samples are NaN because they are outside the valid "
        "times"
    ]
    row.fetch1_dataframe(include_invalid=True)
    assert len(messages) == 1


def test_chosen_electrodes(waves, make_band_key, populate_band, add_target):
    """Columns follow the request, each with its own electrode's values."""
    target = add_target(waves.name, "quiet", [[52, 56]])
    row = populate_band(make_band_key(waves.name, target=target))
    everything = row.compute_analytic_signal()
    chosen = row.compute_analytic_signal([5, 2])
    assert list(chosen.columns) == [5, 2]
    for electrode in (2, 5):
        np.testing.assert_array_equal(chosen[electrode], everything[electrode])
        expected = waves.analytic("theta", electrode, None, chosen.index)
        np.testing.assert_allclose(chosen[electrode], expected, atol=2)
    with pytest.raises(ValueError, match=r"\[9\] are not in this band"):
        row.compute_signal_phase([2, 9])


def test_only_chosen_electrodes_are_read(
    waves, make_band_key, populate_band, add_target, signal_reads
):
    target = add_target(waves.name, "quiet", [[52, 56]])
    electrodes = [2, 5, 9]
    row = populate_band(
        make_band_key(waves.name, electrodes, band_group="three", target=target)
    )
    everything = row.compute_signal_phase()
    signal_reads.clear()
    phase = row.compute_signal_phase(9)
    pair = row.compute_signal_phase([9, 2, 9])
    assert [width for _, width in signal_reads] == [1, 2]
    np.testing.assert_array_equal(phase, everything[[9]])
    np.testing.assert_array_equal(pair, everything[[9, 2, 9]])


@pytest.mark.parametrize("rate", [None, 250.0])
def test_phase_at_the_edges_of_the_target(
    tables, waves, make_band_key, populate_band, add_target, rate
):
    """A target inside a longer LFP has a right phase at both of its ends."""
    name = f"theta at {rate}"
    tables.band_params.insert1((name, 4, 5, 11, 12, rate, 1.0))
    # Starts between two samples, and holds less than 20 waves.
    target = add_target(waves.name, "short", [[51.7534, 54.0021]])
    row = populate_band(make_band_key(waves.name, params=name, target=target))
    phase = row.compute_signal_phase()
    assert phase.attrs["unit"] == "rad"
    assert phase.notna().all(axis=None)
    step = 1 / (rate or 1000)
    times = phase.index.to_numpy()
    assert 0 <= times[0] - 51.7534 < step
    assert 0 <= 54.0021 - times[-1] < step
    np.testing.assert_allclose(np.diff(times), step)
    for electrode in (2, 5):
        analytic = waves.analytic("theta", electrode, None, times)
        assert _phase_error(phase[electrode], analytic) < 1
    assert phase.to_numpy().min() >= 0
    assert phase.to_numpy().max() <= 2 * np.pi


def test_lfp_file_that_is_not_on_this_computer(
    tables,
    common,
    waves,
    make_band_key,
    populate_band,
    add_target,
    only_remote,
):
    """The LFP is checked, searched and filtered from its remote copy."""
    target = add_target(waves.name, "remote", [[52, 56]])
    local = populate_band(make_band_key(waves.name, target=target))
    lfp = tables.output.LFPV2 & {"merge_id": local.fetch1("lfp_merge_id")}
    row = (tables.lfp & lfp.fetch1()).fetch1()
    path = common.AnalysisNwbfile.get_abs_path(
        row["analysis_file_name"], from_schema=True
    )
    only_remote(path)
    remote = populate_band(
        make_band_key(
            waves.name, artifacts="mad half", band_group="remote", target=target
        )
    )
    pd.testing.assert_frame_equal(
        remote.fetch1_dataframe(), local.fetch1_dataframe()
    )
    assert remote.plot_example()


def test_every_valid_sample_of_a_slower_band_has_a_phase(
    tables, waves, make_band_key, populate_band
):
    """The band is stored at every fourth sample of the LFP."""
    tables.band_params.insert1(("250 Hz", 4, 5, 11, 12, 250, 1.0))
    row = populate_band(make_band_key(waves.name, params="250 Hz"))
    band = row.fetch1_dataframe()
    assert len(band.attrs["valid_times"]) > 1
    phase = row.compute_signal_phase()
    for frame in (phase, row.compute_signal_power()):
        np.testing.assert_array_equal(frame.notna(), band.notna())
    analytic = waves.analytic("theta", 2, None, phase.index.to_numpy())
    assert _phase_error(phase[2], analytic) < 6


@pytest.fixture(scope="module")
def recording_with_gap(ingest_recording):
    """A recording of electrode 3 without five raw samples at 8 s."""
    index = np.r_[0:80_000, 80_005:200_000]
    times = index / 10_000
    # The wave restarts at the gap, so filtering across it would show.
    wave = 200 * np.sin(2 * np.pi * 8 * times + 2 * (index >= 80_005))
    return ingest_recording(
        "lfpv2bandgap", wave[:, None], [3], timestamps=times
    )


def test_gap_is_carried_to_the_band(
    tables,
    recording_with_gap,
    make_band_key,
    populate_band,
    design_reference,
    filter_with_padding,
):
    """Five lost raw samples split the band, though 1 kHz times hide the gap."""
    name = recording_with_gap
    row = populate_band(
        make_band_key(name, [3], lfp_electrodes=[3], artifacts="none")
    )
    band = row.fetch1_dataframe(include_invalid=True)
    lfp_row = tables.lfp & {"nwb_file_name": name}
    lfp = lfp_row.fetch1_dataframe()
    np.testing.assert_array_equal(band.index, lfp.index)

    sides = [slice(0, 8000), slice(8000, None)]
    taps = design_reference(EDGES["theta_5_11"], 1000)
    expected = [
        filter_with_padding(lfp.to_numpy(dtype=float)[side], taps)
        for side in sides
    ]
    np.testing.assert_allclose(band, np.concatenate(expected), atol=1e-3)
    ends = [band.index[side][[0, -1]].tolist() for side in sides]
    assert row.fetch1("segment_times").tolist() == ends
    # The margin of the band covers that of the LFP.
    inside = [band.index[side][[553, -554]].tolist() for side in sides]
    assert band.attrs["valid_times"] == inside
    phase = row.compute_signal_phase()
    is_valid = np.zeros(len(band), dtype=bool)
    is_valid[553 : 8000 - 553] = True
    is_valid[8000 + 553 : len(band) - 553] = True
    np.testing.assert_array_equal(phase[3].notna(), is_valid)
    # Each side is transformed as if the other did not exist.
    analytic = np.concatenate([hilbert(side[:, 0]) for side in expected])
    difference = phase[3][is_valid] - (np.angle(analytic) + np.pi)[is_valid]
    difference = np.angle(np.exp(1j * difference))
    np.testing.assert_allclose(difference, 0, atol=1e-4)


def test_gap_that_only_the_valid_times_of_v1_show(
    recording_with_gap, make_band_key, populate_band
):
    """Five lost raw samples cannot be seen in the timestamps of the LFP."""
    key = make_band_key(
        recording_with_gap,
        [3],
        source="LFPV1",
        lfp_electrodes=[3],
        artifacts="none",
        params="ripple_150_250",
    )
    row = populate_band(key)
    band = row.fetch1_dataframe()
    assert np.diff(band.index).max() < 1.75e-3
    segments = row.fetch1("segment_times")
    np.testing.assert_allclose(segments, [[0, 7.999], [8.0005, 19.9995]])
    np.testing.assert_allclose(
        band.attrs["valid_times"],
        segments + np.array([0.053, -0.053]),
        atol=1e-6,
    )


@pytest.mark.parametrize("rate", [1500.0, 2000.0])
def test_imported_lfp_at_another_rate_and_with_a_gap(
    ingest_recording, make_band_key, populate_band, design_reference, rate
):
    hz = {"theta_5_11": 8, "ripple_150_250": 200}
    amplitude = {"theta_5_11": 200, "ripple_150_250": 50}

    def wave(name, t):
        # It restarts at the gap, so filtering across that would show.
        phase = 2 * np.pi * hz[name] * t + 2 * (t > 8)
        return amplitude[name] * np.sin(phase)

    index = np.arange(int(20 * rate))
    lfp_times = index[(index < 8 * rate) | (index >= 8.01 * rate)] / rate
    raw_times = np.arange(200_000) / 10_000
    name = ingest_recording(
        f"lfpv2imported{rate:.0f}",
        np.zeros((len(raw_times), 1)),
        [3],
        timestamps=raw_times,
        lfp=dict(
            data=sum(wave(band, lfp_times) for band in hz)[:, None] / 1000,
            conversion=1e-3,
            timestamps=lfp_times,
        ),
    )
    for params, edges in EDGES.items():
        key = make_band_key(
            name, [3], source="ImportedLFP", artifacts="none", params=params
        )
        row = populate_band(key)
        stored_rate, margin = row.fetch1(
            "lfp_band_sampling_rate", "edge_margin_s"
        )
        assert stored_rate == pytest.approx(rate, abs=1e-6)
        assert margin == pytest.approx(MARGIN[params] / 1000, abs=2e-3)
        segments = row.fetch1("segment_times")
        assert len(segments) == 2
        band = row.fetch1_dataframe()
        np.testing.assert_allclose(
            band.attrs["valid_times"],
            segments + margin * np.array([1, -1]),
            atol=1e-6,
        )
        half_filter = len(design_reference(edges, rate)) // 2 / rate
        times = band.index.to_numpy()
        error = (band[3] - wave(params, times)).abs()
        assert error.max() < 0.1 * amplitude[params]
        distance = np.abs(times - segments.reshape(-1, 1)).min(axis=0)
        error = error[distance > half_filter]
        assert len(error) > 0.4 * len(band)
        assert error.max() < 0.01 * amplitude[params]


@pytest.mark.parametrize("min_segment_s", [0.0, 1.0])
def test_short_stretches_are_not_valid(
    tables, waves, make_band_key, populate_band, add_target, min_segment_s
):
    """Stretches shorter than ``min_segment_s`` are left out."""
    params = f"ripple at least {min_segment_s} s"
    tables.band_params.insert1(
        (params, 140, 150, 250, 260, None, min_segment_s)
    )
    target = add_target(waves.name, "long and short", [[52, 54], [55, 55.8]])
    row = populate_band(make_band_key(waves.name, params=params, target=target))
    expected = [[52, 54], [55, 55.8]][: 1 if min_segment_s else 2]
    valid = row.fetch1_dataframe().attrs["valid_times"]
    np.testing.assert_allclose(valid, expected, atol=1e-9)


def test_only_valid_lfp_is_valid(
    tables, waves, make_band_key, populate_band, add_target
):
    """The LFP has a stretch that it left out of its own valid times."""
    params = "ripple of any length"
    tables.band_params.insert1((params, 140, 150, 250, 260, None, 0.0))
    target = add_target(waves.name, "long and short", [[52, 54], [55, 55.8]])
    row = populate_band(
        make_band_key(
            waves.name, lfp_group="short", lfp_target=target, params=params
        )
    )
    assert len(row.fetch1("segment_times")) == 2
    # The band has a margin at each end of the stored LFP.
    np.testing.assert_allclose(
        row.fetch1_dataframe().attrs["valid_times"],
        [[52.053, 53.947]],
        atol=1e-9,
    )


# --------------------------------- Artifacts ---------------------------------


def test_artifact_on_a_reference(
    tables, waves, make_band_key, populate_band, add_target
):
    """It is left out only where the reference is used."""
    target = add_target(waves.name, "second pulse", [[66, 74]])
    shared = dict(artifacts="mad half", target=target)
    with_9 = make_band_key(
        waves.name, [2], {2: 9}, band_group="with 9", **shared
    )
    with_5 = make_band_key(
        waves.name, [2], {2: 5}, band_group="with 5", **shared
    )
    assert not np.any(
        np.abs((tables.artifacts & with_9).fetch1("artifact_times") - 70) < 1
    )

    band = populate_band(with_9).fetch1_dataframe()[2]
    before, after = band.attrs["valid_times"]
    assert before[1] < 70 - 0.55 and after[0] > 70.02 + 0.55
    analytic = waves.analytic("theta", 2, 9, band.index.to_numpy())
    assert np.nanmax(np.abs(band - analytic.real)) < 0.1 * np.abs(analytic[0])

    band = populate_band(with_5).fetch1_dataframe()[2]
    assert band.notna().all()
    expected = waves.analytic("theta", 2, 5, band.index.to_numpy()).real
    np.testing.assert_allclose(band, expected, atol=3)

    # Other references are another group, and so another row.
    keys = [(tables.band & key).fetch1("KEY") for key in (with_9, with_5)]
    differ = [field for field in keys[0] if keys[0][field] != keys[1][field]]
    assert differ == ["lfp_band_electrode_group_name"]


def test_nothing_left(tables, waves, make_band_key, add_target):
    target = add_target(waves.name, "in the pulse", [[59.9, 60.1]])
    key = tables.band_selection.insert_selection(
        make_band_key(waves.name, target=target)
    )
    with pytest.raises(
        ValueError, match="LFPBandSelection row.*No valid times.*the artifacts"
    ):
        tables.band.populate(key)
    assert not tables.band & key


# ----------------------------- Electrode groups -----------------------------


@pytest.fixture
def group_args(waves, make_lfp):
    """Session and electrode group of an LFP."""
    _, group = make_lfp("LFPV2", waves.name, "band lfp", waves.electrodes)
    return waves.name, group


def test_group_can_be_repeated(tables, group_args):
    args = (*group_args, "repeat")
    create = tables.band_group.create_group
    key = create(*args, [5, 2], {2: 9})
    assert key == dict(zip(tables.band_group.primary_key, args))
    assert create(*args, np.array([2, 5]), {np.int64(2): 9, 5: None}) == key
    in_capitals = [name.upper() for name in args]
    assert create(*in_capitals, [2, 5], {2: 9}) == key
    assert tables.band_group.fetch_references(key) == {2: 9, 5: None}
    for electrodes, references in (
        ([2], {2: 9}),
        ([2, 5], None),
        ([2, 5], {2: 9, 5: 9}),
        ([2, 5], {5: 9}),
    ):
        with pytest.raises(ValueError, match="repeat.*already used.*new name"):
            create(*args, electrodes, references)
    assert tables.band_group.fetch_references(key) == {2: 9, 5: None}


@pytest.mark.parametrize("references", [{2: 9}, {2: 5}])
def test_group_that_another_process_made(
    tables, group_args, monkeypatch, references
):
    """After the check that the name is free."""
    args = (*group_args[:2], f"parallel {references}", [2])
    safe_context = tables.band_group._safe_context

    def wait():
        monkeypatch.undo()
        tables.band_group.create_group(*args, {2: 9})
        return safe_context()

    monkeypatch.setattr(tables.band_group, "_safe_context", wait)
    if references == {2: 9}:
        key = tables.band_group.create_group(*args, references)
        assert len(tables.band_group & key) == 1
    else:
        with pytest.raises(ValueError, match="already used"):
            tables.band_group.create_group(*args, references)


@pytest.mark.parametrize(
    "electrodes, references, message",
    [
        ([2, 99], None, r"\[99\] are not in the LFP electrode group"),
        ([2], {2: 99}, r"\[99\] are not in the LFP electrode group"),
        ([2], {2: -1}, "leave the electrode out of references"),
        ([2], {5: 9}, r"references has electrodes \[5\]"),
        ([2, 9], {2: 9, 9: 9}, r"\[9\] are their own reference"),
        ([2], {2: 11}, r"reference electrodes \[11\] are marked as bad"),
        ([], None, "no electrodes were given"),
        ([2, 5], [9, 9], r"dictionary of electrode to reference.*\[9, 9\]"),
        ([2, 5], [], "dictionary of electrode to reference"),
        ([2], 9, "dictionary of electrode to reference"),
        ([2], {2: [9]}, r"dictionary of electrode.*such as.*\{2: \[9\]\}"),
        ([2, 5], {(2, 5): 9}, "dictionary of electrode to reference"),
        (5, None, "electrodes must be a list of .*such as.*not 5"),
        ("25", None, "electrodes must be a list of .*not '25'"),
        ([2.5], None, "electrodes must be a list of"),
    ],
)
def test_bad_groups(tables, group_args, electrodes, references, message):
    with pytest.raises(ValueError, match=message):
        tables.band_group.create_group(
            *group_args, "bad", electrodes, references
        )
    assert not tables.band_group & {"lfp_band_electrode_group_name": "bad"}


def test_name_that_is_too_long(tables, group_args):
    create = tables.band_group.create_group
    create(*group_args, "x" * 64, [2])
    with pytest.raises(ValueError, match="65 characters.*at most 64"):
        create(*group_args, "x" * 65, [2])


def test_group_needs_a_session_and_an_lfp_group(tables, group_args):
    session, group = group_args
    file_name = session.replace("_.nwb", ".nwb")
    with pytest.raises(
        ValueError, match=f"session '{file_name}' does not exist.*'_.nwb'"
    ):
        tables.band_group.create_group(file_name, group, "bad", [2])
    with pytest.raises(
        ValueError,
        match=r"group 'ca9' does not exist in this session, which has "
        r"\[.*'band lfp'.*create_lfp_electrode_group",
    ):
        tables.band_group.create_group(session, "ca9", "bad", [2])


def test_bad_signal_electrode_warns(tables, group_args, monkeypatch):
    messages = []
    monkeypatch.setattr(
        tables.band_group,
        "_warn_msg",
        lambda self, message: messages.append(message),
    )
    tables.band_group.create_group(*group_args, "good one", [2, 5])
    assert messages == []
    tables.band_group.create_group(*group_args, "bad one", [2, 11])
    assert len(messages) == 1
    assert "[11] are marked as bad" in messages[0]


# -------------------------------- Parameters --------------------------------


def test_params(tables):
    rows = tables.band_params.fetch(as_dict=True)
    shipped = {r.pop("lfp_band_params_name"): tuple(r.values()) for r in rows}
    assert shipped["theta_5_11"] == (4, 5, 11, 12, None, 1)
    assert shipped["ripple_150_250"] == (140, 150, 250, 260, None, 0.2)

    # Stored without a rate, which pandas holds as NaN.
    copied = tables.band_params.fetch(format="frame").loc[["theta_5_11"]]
    tables.band_params.insert(copied.rename({"theta_5_11": "copied"}))
    copied = tables.band_params & {"lfp_band_params_name": "copied"}
    assert copied.fetch1()["target_sampling_rate"] is None

    row = ("band once", 1, 2, 4, 5, None, 0.5)
    tables.band_params.insert1(row)
    tables.band_params.insert1(row)
    with pytest.raises(ValueError, match="already used"):
        tables.band_params.insert1((*row[:5], 500, 0.5), skip_duplicates=True)
    with pytest.raises(ValueError, match="LFPBandParams.*new name"):
        tables.band_params.update1({"lfp_band_params_name": "band once"})


@pytest.mark.parametrize(
    "values, message",
    [
        ((5, 4, 11, 12, None, 1), "increasing"),
        ((0, 4, 11, 12, None, 1), "positive"),
        ((4, 5, None, 12, None, 1), "must be a number"),
        ((4, 5, 11, 12, 0, 1), "target_sampling_rate"),
        ((4, 5, 11, 12, np.nan, 1), "target_sampling_rate"),
        ((4, 5, 11, 12, None, -1), "min_segment_s"),
    ],
)
def test_bad_params(tables, values, message):
    with pytest.raises(ValueError, match=message):
        tables.band_params.insert([("bad", *values)])
    assert not tables.band_params & {"lfp_band_params_name": "bad"}


# --------------------------------- Selection ---------------------------------


def test_selection_can_be_repeated(tables, waves, make_band_key):
    key = make_band_key(waves.name)
    assert set(tables.band_selection.insert_selection(key)) == set(key)
    n_rows = len(tables.band_selection())
    assert tables.band_selection.insert_selection(key) == key
    assert len(tables.band_selection()) == n_rows


def test_names_in_another_case(tables, waves, make_band_key, add_target):
    """insert_selection stores the names it finds. A plain insert may not."""
    target = add_target(waves.name, "Any case", [[52, 56]])
    key = make_band_key(waves.name, target=target)
    typed = {
        name: value.swapcase() if name.endswith("name") else value
        for name, value in key.items()
    }
    # The file of the session is only found by its exact name.
    by_hand = {**typed, "nwb_file_name": waves.name}
    tables.band_selection.insert1(by_hand)
    tables.band.populate(by_hand)
    assert (tables.band & key).fetch1("KEY") == by_hand
    (tables.band_selection & key).delete(safemode=False)
    assert tables.band_selection.insert_selection(typed) == key


def test_bad_selections(tables, waves, make_band_key, make_lfp, add_target):
    key = make_band_key(waves.name)
    _, other_group = make_lfp("LFPV2", waves.name, "other lfp", [2, 5])
    tables.band_group.create_group(waves.name, other_group, "group", [2, 5])
    outside = add_target(waves.name, "outside", [[100, 200]])
    n_rows = len(tables.band_selection())
    for changes, message in (
        ({"lfp_band_params_name": "x"}, "LFPBandParams.insert_default"),
        (
            {"lfp_electrode_group_name": other_group},
            "made from the electrode group 'band lfp', not from this one",
        ),
        ({"lfp_band_electrode_group_name": "x"}, "create_group"),
        ({"lfp_artifact_params_name": "x"}, "LFPArtifactDetection.populate"),
        ({"target_interval_list_name": "x"}, "'x' does not exist"),
        ({"target_interval_list_name": outside}, r"\(100.0 to 200.0 s\)"),
        ({"interval_list_name": "x"}, "needs exactly"),
    ):
        with pytest.raises(ValueError, match=message):
            tables.band_selection.insert_selection({**key, **changes})
    assert len(tables.band_selection()) == n_rows


def test_group_of_another_session_is_refused(
    tables, waves, second_session, make_band_key
):
    key = make_band_key(waves.name)
    make_band_key(second_session, band_group="only second")
    with pytest.raises(ValueError, match="does not exist in this session"):
        tables.band_selection.insert_selection(
            {**key, "lfp_band_electrode_group_name": "only second"}
        )
    with pytest.raises(ValueError, match=f"belongs to session '{waves.name}'"):
        tables.band_selection.insert_selection(
            {**key, "nwb_file_name": second_session}
        )


def test_restrict_by_session(
    tables, waves, second_session, make_band_key, populate_band, add_target
):
    """The merge id alone would let every session match."""
    target = add_target(waves.name, "quiet", [[52, 56]])
    populate_band(make_band_key(waves.name, target=target))
    populate_band(make_band_key(second_session))
    for table in (
        tables.artifact_selection,
        tables.artifacts,
        tables.artifacts.Electrode,
        tables.band_group,
        tables.band_group.Electrode,
        tables.band_selection,
        tables.band,
    ):
        counts = []
        for name in (waves.name, second_session):
            rows = table & {"nwb_file_name": name}
            assert set(rows.fetch("nwb_file_name")) == {name}
            counts.append(len(rows))
        others = table - [
            {"nwb_file_name": n} for n in (waves.name, second_session)
        ]
        assert sum(counts) + len(others) == len(table())


def test_export_holds_one_session(
    tables,
    waves,
    second_session,
    make_band_key,
    populate_band,
    add_target,
    exported_sessions,
):
    """Every name used here also exists in the other session."""
    target = "quiet"
    add_target(waves.name, target, [[52, 56]])
    add_target(second_session, target, [[2, 6]])
    shared = dict(electrodes=[2, 5], references={2: 9}, band_group="export")
    lfp_key = {
        "lfp_electrode_group_name": "band lfp",
        "target_interval_list_name": RAW_TIMES,
        "lfp_params_name": "lowpass_400_1khz",
    }
    for name in (second_session, waves.name):
        key = make_band_key(name, target=target, **shared)
        row = populate_band(key)

    def use():
        row.fetch1_dataframe()
        row.compute_signal_phase([5])
        (
            tables.lfp & {"nwb_file_name": waves.name, **lfp_key}
        ).fetch1_dataframe()
        tables.selection.insert_selection(
            {"nwb_file_name": waves.name, **lfp_key}
        )
        tables.artifact_selection.insert_selection(
            {k: key[k] for k in tables.artifacts.primary_key}
        )
        tables.band_group.create_group(
            waves.name, "band lfp", "export", [2, 5], {2: 9}
        )
        tables.band_selection.insert_selection(key)

    sessions = exported_sessions(use)
    assert tables.band.full_table_name in sessions
    assert tables.intervals.full_table_name in sessions
    assert {t: s for t, s in sessions.items() if s != {waves.name}} == {}


@pytest.mark.parametrize("fault", ["other group", "bad reference", "no group"])
def test_plain_insert_is_checked_by_make(
    tables, waves, make_band_key, make_lfp, fault
):
    """insert1 skips the checks of insert_selection, so populate repeats them."""
    key = make_band_key(waves.name, artifacts="none")
    group = {k: key[k] for k in ("nwb_file_name", "lfp_electrode_group_name")}
    if fault == "other group":
        _, other = make_lfp("LFPV2", waves.name, "other lfp", [2, 5])
        key["lfp_electrode_group_name"] = other
        tables.band_group.create_group(waves.name, other, "plain", [2])
        message = "made from the electrode group"
    else:
        tables.band_group.insert1(
            {**group, "lfp_band_electrode_group_name": "plain"}
        )
        message = "has no electrodes"
    if fault == "bad reference":
        member = tables.group.LFPElectrode & group & {"electrode_id": 2}
        tables.band_group.Electrode.insert1(
            {
                **member.fetch1("KEY"),
                "lfp_band_electrode_group_name": "plain",
                "reference_electrode_id": 11,
            }
        )
        message = r"\[11\] are marked as bad"
    key["lfp_band_electrode_group_name"] = "plain"
    tables.band_selection.insert1(key)
    try:
        with pytest.raises(ValueError, match=f"LFPBandSelection.*{message}"):
            tables.band.populate(key)
        assert not tables.band & key
    finally:
        (tables.band_group & {"lfp_band_electrode_group_name": "plain"}).delete(
            safemode=False
        )


def test_electrode_group_that_grew_is_refused(tables, waves, make_band_key):
    key = make_band_key(
        waves.name, lfp_group="grown band", lfp_electrodes=[2, 5]
    )
    tables.band_selection.insert_selection(key)
    tables.group.create_lfp_electrode_group(
        waves.name, "grown band", [2, 5, 9], skip_duplicates=True
    )
    for use in (
        lambda: tables.band_selection.insert_selection(key),
        lambda: tables.band.populate(key),
    ):
        with pytest.raises(ValueError, match=r"\[2, 5\] then, \[2, 5, 9\] now"):
            use()


# --------------------------------- Populate ---------------------------------


def test_failed_populate_leaves_no_row(
    tables, waves, make_band_key, add_target, monkeypatch
):
    target = add_target(waves.name, "quiet", [[52, 56]])
    key = tables.band_selection.insert_selection(
        make_band_key(waves.name, [5], band_group="fails", target=target)
    )

    def refuse(self, *args, **kwargs):
        raise RuntimeError("no row")

    monkeypatch.setattr(tables.band, "insert1", refuse)
    before = len(tables.intervals()), len(tables.files())
    with pytest.raises(RuntimeError, match="no row"):
        tables.band.populate(key)
    assert not tables.band & key
    assert (len(tables.intervals()), len(tables.files())) == before


def test_compute_only_reads_the_file_tables(
    tables, waves, make_band_key, add_target, record_queries
):
    """A long computation must not depend on the rest of the database."""
    target = add_target(waves.name, "quiet", [[52, 56]])
    key = make_band_key(
        waves.name, [2], {2: 9}, band_group="queries", target=target
    )
    detection = {k: key[k] for k in tables.artifacts.primary_key}
    for table, table_key in (
        (tables.artifacts(), detection),
        (tables.band(), key),
    ):
        fetched = table.make_fetch(table_key)
        queries = record_queries(
            lambda: table.make_compute(table_key, *fetched)
        )
        # To name the new file and find the raw one that it copies from.
        assert all("`common_nwbfile`" in query for query in queries)
        assert not any("INSERT" in query.upper() for query in queries)


def test_deleting_the_lfp_deletes_what_was_made_from_it(
    tables, waves, make_band_key, populate_band, add_target
):
    target = add_target(waves.name, "quiet", [[52, 56]])
    keys = [
        make_band_key(waves.name, lfp_group=group, target=target)
        for group in ("deleted", "band lfp")
    ]
    for key in keys:
        populate_band(key)
    lfp_key = (
        tables.output.LFPV2 & {"merge_id": keys[0]["lfp_merge_id"]}
    ).fetch1()
    (tables.lfp & lfp_key).delete(safemode=False)
    for table in (
        tables.artifact_selection,
        tables.artifacts,
        tables.artifacts.Electrode,
        tables.band_selection,
        tables.band,
    ):
        left = [
            bool(table & {k: key[k] for k in key if k in table.primary_key})
            for key in keys
        ]
        assert left == [False, True]
    assert not tables.output & {"merge_id": keys[0]["lfp_merge_id"]}

    # The same calls work again, although old interval lists stay behind.
    again = make_band_key(waves.name, lfp_group="deleted", target=target)
    assert len(populate_band(again)) == 1


@pytest.mark.parametrize(
    "method",
    [
        "fetch1_dataframe",
        "compute_analytic_signal",
        "compute_signal_phase",
        "compute_signal_power",
        "plot_example",
    ],
)
def test_reading_needs_one_row(
    waves, tables, make_band_key, populate_band, add_target, method
):
    target = add_target(waves.name, "quiet", [[52, 56]])
    for params in ("theta_5_11", "ripple_150_250"):
        populate_band(make_band_key(waves.name, params=params, target=target))
    rows = tables.band & {"target_interval_list_name": target}
    with pytest.raises(KeyError, match="1 entry"):
        getattr(rows, method)()


def test_target_in_two_parts(waves, make_band_key, populate_band, add_target):
    """The time between them is left out, although values are stored there."""
    target = add_target(waves.name, "two parts", [[52, 54], [55, 56.5]])
    row = populate_band(
        make_band_key(waves.name, params="ripple_150_250", target=target)
    )
    for frame in (
        row.fetch1_dataframe(),
        row.fetch1_dataframe(include_invalid=True),
        row.compute_signal_phase(),
    ):
        times = frame.index.to_numpy()
        assert len(times) == 2001 + 1501
        assert not np.any((times > 54.0005) & (times < 54.9995))


def test_rate_is_not_rounded(ingest_recording, make_band_key, populate_band):
    rate = 9_999.4
    times = np.arange(100_000) / rate
    wave = 100 * np.sin(2 * np.pi * 8 * times)[:, None]
    name = ingest_recording("lfpv2truerate", wave, [3], timestamps=times)
    row = populate_band(
        make_band_key(name, [3], lfp_electrodes=[3], artifacts="none")
    )
    stored = row.fetch1("lfp_band_sampling_rate")
    assert stored == pytest.approx(rate / 10, abs=1e-4)


def test_version_1_band_refuses_a_version_2_lfp(waves, make_lfp):
    """Otherwise it would ask for a filter that cannot be added."""
    from spyglass.lfp.analysis.v1.lfp_band import LFPBandSelection

    merge_id, _ = make_lfp("LFPV2", waves.name, "read", waves.electrodes)
    with pytest.raises(ValueError, match="LFPBandV2"):
        LFPBandSelection().set_lfp_band_electrodes(
            nwb_file_name=waves.name,
            lfp_merge_id=merge_id,
            electrode_list=waves.electrodes[:1],
            filter_name="any",
            interval_list_name="raw data valid times",
            reference_electrode_list=[-1],
            lfp_band_sampling_rate=1000,
        )
