"""Tables that make LFP v2, on the test recording and on small made-up files.

The made-up recordings hold one sinusoid per electrode, stored as int16 counts
of 0.195 uV with a 40 uV offset, so the right LFP is known without filtering.
"""

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pynwb import NWBHDF5IO
from pynwb.ecephys import ElectricalSeries
from pynwb.testing.mock.file import mock_NWBFile, mock_Subject

UV_PER_COUNT = 0.195
OFFSET_UV = 40.0
# Amplitude in uV and frequency in Hz of the sinusoid on each electrode.
SIGNALS = {4: (300.0, 7.0), 7: (120.0, 60.0), 12: (500.0, 200.0)}
COLUMN_ORDER = [12, 4, 7]  # stored order in the raw file
N_RAW = 150_000
DEFAULT = "lowpass_400_1khz"
RAW_TIMES = "raw data valid times"
LOWPASS = (400, 500)
# Raw samples left out at an end or gap, found from the coefficients by hand.
MARGIN = 161


def _signal(electrode_id, t):
    amplitude, frequency = SIGNALS[electrode_id]
    return amplitude * np.sin(2 * np.pi * frequency * t) + OFFSET_UV


def _away_from_ends(kept_times, n_raw):
    """Times of the first and last kept sample outside the margin."""
    first = -(-MARGIN // 30)
    last = (n_raw - MARGIN - 1) // 30
    return [kept_times[first], kept_times[last]]


@pytest.fixture(scope="module")
def tables(lfp):
    """Tables under test, with the shipped parameters."""
    from spyglass.common import AnalysisNwbfile, IntervalList
    from spyglass.lfp.v2.lfp import LFPV2, LFPParams, LFPSelection

    LFPParams.insert_default()
    return SimpleNamespace(
        params=LFPParams,
        selection=LFPSelection,
        lfp=LFPV2,
        group=lfp.LFPElectrodeGroup,
        output=lfp.LFPOutput,
        intervals=IntervalList,
        files=AnalysisNwbfile,
    )


@pytest.fixture(scope="module")
def make_session(common, verbose_context):
    """Write and ingest a recording. Returns its name in the database."""
    from spyglass.data_import import insert_sessions
    from spyglass.settings import raw_dir
    from spyglass.utils.nwb_helper_fn import (
        close_nwb_files,
        get_nwb_copy_filename,
    )

    made = []

    def make(name, signal_times, **times):
        nwbf = mock_NWBFile(
            identifier=name,
            session_description=name,
            session_start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )
        nwbf.subject = mock_Subject()
        group = nwbf.create_electrode_group(
            name="0",
            description="d",
            location="CA1",
            device=nwbf.create_device(name="p"),
        )
        for electrode_id in SIGNALS:
            nwbf.add_electrode(id=electrode_id, location="CA1", group=group)
        uv = np.stack([_signal(e, signal_times) for e in COLUMN_ORDER], axis=1)
        nwbf.add_acquisition(
            ElectricalSeries(
                name="e-series",
                data=np.round((uv - OFFSET_UV) / UV_PER_COUNT).astype(np.int16),
                electrodes=nwbf.create_electrode_table_region(
                    region=[list(SIGNALS).index(e) for e in COLUMN_ORDER],
                    description="d",
                ),
                conversion=UV_PER_COUNT * 1e-6,
                offset=OFFSET_UV * 1e-6,
                **times,
            )
        )
        path = Path(raw_dir) / f"{name}.nwb"
        with NWBHDF5IO(path, "w") as io:
            io.write(nwbf)
        copy_name = get_nwb_copy_filename(path.name)
        made.append((path, copy_name))
        insert_sessions([str(path)], raise_err=True)
        return copy_name

    yield make

    close_nwb_files()
    with verbose_context:
        for path, copy_name in made:
            (common.Nwbfile & {"nwb_file_name": copy_name}).delete(
                safemode=False
            )
            path.unlink()
            path.with_name(copy_name).unlink(missing_ok=True)


@pytest.fixture(scope="module")
def session(make_session):
    """Five seconds at exactly 30 kHz, starting at 50 s, without gaps."""
    times = 50 + np.arange(N_RAW) / 30_000
    return make_session("lfpv2plain", times, timestamps=times)


@pytest.fixture
def make_key(tables):
    """Make an electrode group on a session and the key of an LFP from it."""

    def make(nwb_file_name, group_name, electrodes, params=DEFAULT):
        tables.group.create_lfp_electrode_group(
            nwb_file_name, group_name, electrodes
        )
        return {
            "nwb_file_name": nwb_file_name,
            "lfp_electrode_group_name": group_name,
            "target_interval_list_name": RAW_TIMES,
            "lfp_params_name": params,
        }

    return make


@pytest.fixture
def populate(tables):
    """Select and populate. Returns the restricted table."""

    def run(key):
        key = tables.selection.insert_selection(key)
        tables.lfp.populate(key)
        return tables.lfp & key

    return run


# ------------------------------- Parameters --------------------------------


def _params(name, **changes):
    row = dict(
        lfp_params_name=name,
        pass_hz=100.0,
        stop_hz=1000 / 7,  # needs every digit of a double
        target_sampling_rate=500.0,
        min_segment_s=0.0,
    )
    return {**row, **changes}


def test_shipped_params(tables):
    rows = tables.params.fetch(as_dict=True, order_by="KEY")
    shipped = {r.pop("lfp_params_name"): tuple(r.values()) for r in rows}
    assert shipped[DEFAULT] == (400, 500, 1000, 1)
    assert shipped["v1_400_425_1khz"] == (400, 425, 1000, 1)
    tables.params.insert_default()
    assert len(tables.params()) == len(rows)


def test_shipped_params_do_not_replace_a_stored_row(tables, monkeypatch):
    """A lab that already uses a shipped name keeps its own values."""
    tables.params.insert1(_params("mine"))
    monkeypatch.setattr(
        tables.params, "_default_rows", [("mine", 1.0, 2.0, 10.0, 0.0)]
    )
    tables.params.insert_default()
    assert (tables.params & {"lfp_params_name": "mine"}).fetch1(
        "pass_hz"
    ) == 100


def test_params_name_is_used_once(tables):
    row = _params("once")
    tables.params.insert1(row)
    tables.params.insert1(row)
    tables.params.insert([row, tuple(row.values())])
    tables.params.insert(pd.DataFrame([row]))
    tables.params.insert(pd.DataFrame([row]).to_records(index=False))
    tables.params.insert1({**row, "note": 1}, ignore_extra_fields=True)
    stored = tables.params & {"lfp_params_name": "once"}
    assert stored.fetch1() == row

    changed = {**row, "stop_hz": 150}
    for insert in (
        lambda: tables.params.insert1(changed),
        lambda: tables.params.insert1(changed, skip_duplicates=True),
        lambda: tables.params.insert1(changed, replace=True),
        lambda: tables.params.insert([_params("twice"), changed]),
        lambda: tables.params.insert(pd.DataFrame([changed])),
    ):
        with pytest.raises(ValueError, match="once.*already used.*new name"):
            insert()
    with pytest.raises(ValueError, match="already used"):
        tables.params.insert([_params("twice"), _params("twice", pass_hz=1)])
    with pytest.raises(NotImplementedError, match="new name"):
        tables.params.update1(changed)
    assert stored.fetch1() == row
    assert not tables.params & {"lfp_params_name": "twice"}


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"pass_hz": 200}, "increasing"),
        ({"pass_hz": -1}, "positive"),
        ({"stop_hz": np.nan}, "positive"),
        ({"stop_hz": None}, "number"),
        ({"target_sampling_rate": 0}, "target_sampling_rate"),
        ({"min_segment_s": -1}, "min_segment_s"),
        ({"stop_khz": 1}, r"unknown \['stop_khz'\]"),
    ],
)
def test_bad_params(tables, changes, message):
    """Checked for one row, several rows and rows without column names."""
    bad = _params("bad", **changes)
    for insert in (
        lambda: tables.params.insert1(bad),
        lambda: tables.params.insert([_params("good"), bad]),
    ):
        with pytest.raises(ValueError, match=message):
            insert()
    with pytest.raises(ValueError):
        tables.params.insert([tuple(bad.values())], skip_duplicates=True)
    assert not tables.params & "lfp_params_name in ('good', 'bad')"


def test_params_need_every_column(tables):
    row = _params("short")
    del row["min_segment_s"]
    with pytest.raises(ValueError, match=r"lacks \['min_segment_s'\]"):
        tables.params.insert1(row)


# -------------------------------- Selection --------------------------------


def test_selection_can_be_repeated(tables, session, make_key):
    key = make_key(session, "repeat", [4])
    assert tables.selection.insert_selection(key) == key
    assert tables.selection.insert_selection(key) == key
    assert (tables.selection & key).fetch("KEY") == [key]


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"nwb_file_name": "none_.nwb"}, "insert_sessions"),
        ({"lfp_electrode_group_name": "none"}, "create_lfp_electrode_group"),
        ({"target_interval_list_name": "none"}, "'none' does not exist"),
        ({"lfp_params_name": "none"}, "LFPParams.insert_default"),
        ({"filter_name": "x"}, "needs exactly"),
    ],
)
def test_bad_selection(tables, session, changes, message):
    """The message names the row, the reason and what to do."""
    key = {
        "nwb_file_name": session,
        "lfp_electrode_group_name": "bad selection",
        "target_interval_list_name": RAW_TIMES,
        "lfp_params_name": DEFAULT,
    }
    if not tables.group & key:
        tables.group.create_lfp_electrode_group(session, "bad selection", [4])
    n_before = len(tables.selection())
    with pytest.raises(ValueError, match=message):
        tables.selection.insert_selection({**key, **changes})
    assert len(tables.selection()) == n_before


@pytest.mark.parametrize(
    "contents, message",
    [
        ("no electrodes", "has no electrodes"),
        ("no times", "is empty"),
        ("other times", r"\(100\.0 to 200\.0 s\) has no valid raw data"),
    ],
)
def test_plain_insert_is_checked_by_make(tables, session, contents, message):
    """insert1 skips the checks of insert_selection, so populate repeats them."""
    group = {
        "nwb_file_name": session,
        "lfp_electrode_group_name": f"plain {contents}",
    }
    key = {
        **group,
        "target_interval_list_name": RAW_TIMES,
        "lfp_params_name": DEFAULT,
    }
    if contents == "no electrodes":
        tables.group.insert1(group)
    else:
        tables.group.create_lfp_electrode_group(*group.values(), [4])
        times = {"no times": np.empty((0, 2)), "other times": [[100.0, 200.0]]}
        key["target_interval_list_name"] = contents
        tables.intervals.insert1(
            {
                "nwb_file_name": session,
                "interval_list_name": contents,
                "valid_times": np.array(times[contents]),
            }
        )
    tables.selection.insert1(key)
    with pytest.raises(ValueError, match=message) as error:
        tables.lfp.populate(key)
    assert group["lfp_electrode_group_name"] in str(error.value)
    assert not tables.lfp & key


# ------------------------------------ LFP ------------------------------------


def test_populate_test_recording(
    tables, populate, mini_copy_name, mini_content, design_reference, lfp
):
    """The stored LFP is the raw data filtered by SciPy, in microvolts."""
    from scipy.signal import oaconvolve

    key = {
        "nwb_file_name": mini_copy_name,
        "lfp_electrode_group_name": "lfp v2 test",
        "target_interval_list_name": "lfp v2 test",
        "lfp_params_name": DEFAULT,
    }
    raw = mini_content.acquisition["e-series"]
    raw_times = raw.timestamps[:]
    first, last = 60_000, 150_000
    ids = raw.electrodes.table.id[:][raw.electrodes.data[:]]
    electrodes = [int(ids[5]), int(ids[1])]
    tables.group.create_lfp_electrode_group(
        mini_copy_name, "lfp v2 test", electrodes
    )
    interval = {
        "nwb_file_name": mini_copy_name,
        "interval_list_name": "lfp v2 test",
    }
    tables.intervals.insert1(
        {**interval, "valid_times": raw_times[[[first, last]]]}
    )
    row = populate(key)
    try:
        df = row.fetch1_dataframe()

        columns = [list(ids).index(e) for e in sorted(electrodes)]
        uv = raw.data[: last + 30_000][:, columns] * raw.conversion * 1e6
        # The recording has a gap of 21 s after sample 314,265.
        rate = 1 / np.mean(np.diff(raw_times[:300_000]))
        expected = oaconvolve(
            uv, design_reference(LOWPASS, rate)[:, None], mode="same", axes=0
        )
        kept = slice(first, last + 1, 30)
        assert list(df.columns) == sorted(electrodes)
        np.testing.assert_array_equal(df.index, raw_times[kept])
        np.testing.assert_allclose(df, expected[kept], atol=1e-3)
        # The data continue on both sides, so the edges need no margin.
        assert df.attrs["valid_times"] == [[df.index[0], df.index[-1]]]

        # Registered under its own source, and readable through the merge table.
        part = lfp.LFPOutput.LFPV2 & key
        output = lfp.LFPOutput & part.fetch1("KEY")
        assert output.fetch1("source") == "LFPV2"
        merged = output.fetch1_dataframe()
        assert list(merged.columns) == [0, 1]
        assert merged.attrs["unit"] == "uV"
        np.testing.assert_array_equal(merged, df)
        np.testing.assert_array_equal(merged.index, df.index)
    finally:
        (tables.group & key).delete(safemode=False)
        (tables.intervals & interval).delete(safemode=False)


def test_known_signal(tables, session, make_key, populate):
    """int16 counts with a gain and an offset come back in microvolts."""
    row = populate(make_key(session, "known", [12, 7, 4]))
    df = row.fetch1_dataframe()
    assert df.attrs["unit"] == "uV"
    assert df.index.name == "time"
    assert list(df.columns) == [4, 7, 12]
    assert (df.dtypes == np.float32).all()

    np.testing.assert_allclose(df.index, 50 + np.arange(5000) / 1000)
    # Half the length of the filter, beyond which the ends have no effect.
    inside = df.iloc[60:-60]
    for electrode_id, (amplitude, _) in SIGNALS.items():
        expected = _signal(electrode_id, inside.index.to_numpy())
        assert np.abs(inside[electrode_id] - expected).max() < 0.01 * amplitude

    assert df.attrs["valid_times"] == [_away_from_ends(df.index, N_RAW)]
    stored = (tables.intervals & row.fetch1()).fetch1()
    assert stored["valid_times"].tolist() == df.attrs["valid_times"]
    assert stored["pipeline"] == "lfp_v2"


def test_stored_series(session, make_key, populate):
    """The file says what it holds, so it can be read without the database."""
    from spyglass import __version__

    row = populate(make_key(session, "series", [7]))
    try:
        series = row.fetch_nwb()[0]["lfp"]
        assert series.data.dtype == np.float32
        assert series.conversion == 1e-6
        volts = _signal(7, series.timestamps[60:-60])[:, None] * 1e-6
        np.testing.assert_allclose(
            series.get_data_in_units()[60:-60], volts, atol=1.2e-6
        )
        for text in ("400.0 Hz", "500.0 Hz", "taps", "repeated", "30th"):
            assert text in series.filtering
        assert ".".join(__version__.split(".")[:3]) in series.description
        assert DEFAULT in series.description
    finally:
        row.close_nwb()


def test_compute_only_queries_the_file_tables(
    tables, session, make_key, monkeypatch
):
    """A long computation must not depend on the rest of the database."""
    key = tables.selection.insert_selection(make_key(session, "queries", [4]))
    fetched = tables.lfp().make_fetch(key)
    connection = tables.lfp.connection
    run_query = connection.query
    queries = []

    def record(query, *args, **kwargs):
        queries.append(query)
        return run_query(query, *args, **kwargs)

    table = tables.lfp()
    monkeypatch.setattr(connection, "query", record)
    table.make_compute(key, *fetched)
    assert queries
    assert [q for q in queries if "`common_nwbfile`" not in q] == []


def test_frames_can_be_joined(session, make_key, populate):
    df = populate(make_key(session, "joined", [4, 7])).fetch1_dataframe()
    other = populate(make_key(session, "joined 2", [12])).fetch1_dataframe()
    assert list(pd.concat([df, other], axis=1).columns) == [4, 7, 12]


def test_gap_and_true_rate(
    v2, make_session, make_key, populate, design_reference, filter_with_padding
):
    """Five lost samples split the LFP, though 1 kHz timestamps hide the gap."""
    rate = 29_999.4
    index = np.r_[0:70_000, 70_005:N_RAW]
    times = index / rate
    name = make_session("lfpv2gap", times, timestamps=times)
    row = populate(make_key(name, "gap", [7]))
    df = row.fetch1_dataframe()
    lfp_rate, segment_times = row.fetch1("lfp_sampling_rate", "segment_times")
    assert lfp_rate == pytest.approx(rate / 30, abs=1e-5)

    counts = np.round((_signal(7, times) - OFFSET_UV) / UV_PER_COUNT)
    uv = counts[:, None] * UV_PER_COUNT + OFFSET_UV
    sides = [slice(0, 70_000), slice(70_000, len(times))]
    expected = np.concatenate(
        [
            filter_with_padding(uv[side], design_reference(LOWPASS, rate))[::30]
            for side in sides
        ]
    )
    kept = np.concatenate([times[side][::30] for side in sides])
    np.testing.assert_array_equal(df.index, kept)
    np.testing.assert_allclose(df, expected, atol=1e-2)
    assert np.diff(kept).max() < 1.75 / lfp_rate, "The gap must not be visible"

    # One segment on each side, and a margin beside the gap.
    n_left = len(times[sides[0]][::30])
    np.testing.assert_array_equal(
        segment_times,
        [[kept[0], kept[n_left - 1]], [kept[n_left], kept[-1]]],
    )
    segments = v2.segments.segments_from_times(kept, segment_times, lfp_rate)
    np.testing.assert_array_equal(
        segments.bounds, [[0, n_left], [n_left, len(kept)]]
    )
    assert df.attrs["valid_times"] == [
        _away_from_ends(kept[:n_left], 70_000),
        _away_from_ends(kept[n_left:], len(times) - 70_000),
    ]


def test_file_with_only_a_rate(make_session, make_key, populate):
    times = np.arange(N_RAW) / 30_000
    name = make_session("lfpv2rate", times, rate=30_000.0)
    df = populate(make_key(name, "rate", [4])).fetch1_dataframe()
    np.testing.assert_allclose(df.index, np.arange(5000) / 1000, atol=1e-9)
    inside = df.iloc[60:-60]
    expected = _signal(4, inside.index.to_numpy())
    assert np.abs(inside[4] - expected).max() < 3


def test_rate_with_a_late_start(tables, make_session, make_key, populate):
    """Ingestion ignores the start, so refuse until the interval is fixed."""
    times = 100 + np.arange(N_RAW) / 30_000
    name = make_session("lfpv2late", times, rate=30_000.0, starting_time=100.0)
    key = make_key(name, "late", [4])
    with pytest.raises(
        ValueError, match=r"Set the valid_times.*\[\[100\.0, 105\.0\]\]"
    ):
        populate(key)
    assert not tables.lfp & key

    tables.intervals.update1(
        {
            "nwb_file_name": name,
            "interval_list_name": RAW_TIMES,
            "valid_times": np.array([[100.0, 105.0]]),
        }
    )
    df = populate(key).fetch1_dataframe()
    np.testing.assert_allclose(df.index, 100 + np.arange(5000) / 1000)
    expected = _signal(4, df.index.to_numpy()[60:-60])
    assert np.abs(df[4].to_numpy()[60:-60] - expected).max() < 3


def test_two_v1_and_two_v2_rows(
    session, make_key, populate, lfp, firfilters_table, design_reference
):
    """Four LFPs on one group and interval each get their own merge entry."""
    firfilters_table.create_standard_filters()
    firfilters_table.add_filter(
        "LFP v2 test 0-300 Hz", 30_000, "lowpass", [300, 325], "test"
    )
    key = make_key(session, "both", [4, 7])
    pair = {k: v for k, v in key.items() if k != "lfp_params_name"}

    def make_v1(filter_name):
        v1_key = {
            **pair,
            "filter_name": filter_name,
            "filter_sampling_rate": 30_000,
        }
        lfp.v1.LFPSelection.insert1(v1_key)
        lfp.v1.LFPV1.populate(v1_key)
        return v1_key

    # Alternate, so each version is added beside rows of the other.
    v1_keys = [make_v1("LFP 0-400 Hz")]
    populate(key)
    v1_keys.append(make_v1("LFP v2 test 0-300 Hz"))
    v2 = populate({**key, "lfp_params_name": "v1_400_425_1khz"})

    assert len(lfp.LFPOutput.LFPV1 & pair) == 2
    assert len(lfp.LFPOutput.LFPV2 & pair) == 2
    merge_ids = [
        *(lfp.LFPOutput.LFPV1 & pair).fetch("merge_id"),
        *(lfp.LFPOutput.LFPV2 & pair).fetch("merge_id"),
    ]
    sources = [
        (lfp.LFPOutput & {"merge_id": i}).fetch1("source") for i in merge_ids
    ]
    assert sources == ["LFPV1", "LFPV1", "LFPV2", "LFPV2"]

    # The same filter gives the same LFP. v1 cuts it down to whole counts and
    # leaves out the offset, which the filter scales by the sum of its weights.
    offset = OFFSET_UV * design_reference((400, 425), 30_000).sum()
    v1 = (lfp.v1.LFPV1 & v1_keys[0]).fetch1_dataframe()
    merged_v1 = lfp.LFPOutput & (lfp.LFPOutput.LFPV1 & v1_keys[0]).fetch1("KEY")
    assert "unit" not in merged_v1.fetch1_dataframe().attrs
    v2 = v2.fetch1_dataframe()
    np.testing.assert_array_equal(v1.index, v2.index)
    counts = (v2 - offset) / UV_PER_COUNT
    difference = np.abs(v1.to_numpy() - counts.to_numpy())
    assert difference[120:-120].max() < 1.001


def test_delete_and_make_with_other_electrodes(
    tables, session, make_key, populate, lfp
):
    key = make_key(session, "remade", [4])
    first = populate(key)
    assert list(first.fetch1_dataframe().columns) == [4]
    first_interval = first.fetch1("interval_list_name")

    (tables.group & key).delete(safemode=False)
    assert not tables.lfp & key
    assert not lfp.LFPOutput.LFPV2 & key

    df = populate(make_key(session, "remade", [7, 12])).fetch1_dataframe()
    assert list(df.columns) == [7, 12]
    assert (tables.lfp & key).fetch1("interval_list_name") != first_interval
    merge_id = (lfp.LFPOutput.LFPV2 & key).fetch1("merge_id")
    merged = (lfp.LFPOutput & {"merge_id": merge_id}).fetch1_dataframe()
    np.testing.assert_array_equal(merged, df)


def test_group_that_gained_an_electrode_is_refused(
    tables, session, make_key, populate
):
    """The stored LFP no longer has the electrodes its group names."""
    key = make_key(session, "grown", [4])
    row = populate(key)
    tables.selection.insert_selection(key)
    row.check_electrodes()

    tables.group.create_lfp_electrode_group(
        session, "grown", [4, 12], skip_duplicates=True
    )
    for check in (
        row.check_electrodes,
        lambda: tables.selection.insert_selection(key),
    ):
        with pytest.raises(ValueError, match=r"\[4, 12\].*LFP has \[4\]"):
            check()


@pytest.mark.parametrize("stage", ["compute", "insert"])
def test_failed_populate_leaves_no_row(
    tables, session, make_key, populate, lfp, monkeypatch, stage
):
    if stage == "compute":
        # At 1 kHz, 700 Hz would alias into the passband.
        tables.params.insert1(
            _params("alias", pass_hz=400, stop_hz=700, target_sampling_rate=1e3)
        )
        key = make_key(session, "fails compute", [4], "alias")
        error = pytest.raises(ValueError, match="fails compute.*alias")
    else:

        def refuse(*args, **kwargs):
            raise RuntimeError("no entry")

        monkeypatch.setattr(lfp.LFPOutput, "_merge_insert", refuse)
        key = make_key(session, "fails insert", [4])
        error = pytest.raises(RuntimeError, match="no entry")

    def n_rows():
        return [
            len(t())
            for t in (tables.lfp, tables.intervals, lfp.LFPOutput.LFPV2)
        ]

    before = n_rows()
    with error:
        populate(key)
    assert n_rows() == before


# ---------------------------------- Imports ----------------------------------


@pytest.mark.parametrize(
    "module", ["spyglass.lfp", "spyglass.lfp.lfp_merge", "spyglass.lfp.v2"]
)
def test_import_first(lfp, dj_config, module):
    """Each works as the first import of a new interpreter."""
    script = (
        "import datajoint as dj; "
        f"dj.config.load({dj_config!r}); "
        f"import {module}; "
        "from spyglass.lfp import LFPOutput; "
        "from spyglass.lfp.v2.lfp import LFPV2; "
        "assert 'LFPV2' in LFPOutput().parts(camel_case=True)"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
