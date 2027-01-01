"""Tables that make LFP v2, on the test recording and on small made-up files.

The made-up recordings hold one sinusoid per electrode, stored as int16 counts
of 0.195 uV with a 40 uV offset, so the right LFP is known without filtering.
"""

import ast
import re
import subprocess
import sys
from uuid import UUID

import datajoint as dj
import numpy as np
import pandas as pd
import pytest

UV_PER_COUNT = 0.195  # as in ingest_recording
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
def make_session(ingest_recording):
    """Ingest a recording of ``SIGNALS``. Returns its name in the database."""

    def make(name, signal_times, **times):
        uv = np.stack([_signal(e, signal_times) for e in COLUMN_ORDER], axis=1)
        return ingest_recording(
            name, uv, COLUMN_ORDER, offset=OFFSET_UV, **times
        )

    return make


@pytest.fixture(scope="module")
def session(tables, make_session):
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
    tables.params.insert([row, tuple(row.values()), _params("Once")])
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
        tables.params.insert([_params("twice"), _params("Twice", pass_hz=1)])
    with pytest.raises(ValueError, match="new name"):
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


def test_names_get_their_stored_spelling(
    tables, session, make_key, populate, lfp
):
    """The merge id is a hash of the names, so one LFP must have one key."""
    key = make_key(session, "Spelled", [4])
    typed = {name: value.swapcase() for name, value in key.items()}
    assert tables.selection.insert_selection(typed) == key
    row = populate(typed)
    assert row.fetch1("KEY") == key
    expected = UUID(dj.hash.key_hash({**key, "source": "LFPV2"}))
    assert (lfp.LFPOutput.LFPV2 & key).fetch1("merge_id") == expected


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
def test_plain_insert_is_checked_by_make(
    tables, session, add_target, contents, message
):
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
        add_target(session, contents, times[contents])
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


def test_stored_series(tables, session, make_key, populate):
    """The file says what it holds, so it can be read without the database."""
    row = populate(make_key(session, "series", [7]))
    try:
        series = row.fetch_nwb()[0]["lfp"]
        assert series.data.dtype == np.float32
        assert series.conversion == 1e-6
        volts = _signal(7, series.timestamps[60:-60])[:, None] * 1e-6
        np.testing.assert_allclose(
            series.get_data_in_units()[60:-60], volts, atol=1.2e-6
        )
        for text in ("400.0 Hz", "500.0 Hz", "taps", "repeated", "every 30"):
            assert text in series.filtering
        assert tables.lfp()._spyglass_version in series.description
        assert DEFAULT in series.description
    finally:
        row.close_nwb()


def test_compute_only_queries_the_file_tables(
    tables, session, make_key, record_queries
):
    """A long computation must not depend on the rest of the database."""
    key = tables.selection.insert_selection(make_key(session, "queries", [4]))
    fetched = tables.lfp().make_fetch(key)
    table = tables.lfp()
    queries = record_queries(lambda: table.make_compute(key, *fetched))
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


@pytest.mark.parametrize("min_segment_s", [0.0, 1.0])
def test_kept_and_valid_times(
    tables, make_session, make_key, populate, add_target, min_segment_s
):
    """Raw data that someone marked as not valid is never used as LFP."""
    name = f"lfpv2cut{min_segment_s:.0f}"
    times = 50 + np.arange(N_RAW) / 30_000
    name = make_session(name, times, timestamps=times)
    valid_raw = [[50.5, 52.0], [53.0, 53.6], [53.9, 60.0]]
    tables.intervals.update1(
        {
            "nwb_file_name": name,
            "interval_list_name": RAW_TIMES,
            "valid_times": np.array(valid_raw),
        }
    )
    add_target(name, "everything", [[40, 70]])
    params = f"at least {min_segment_s} s"
    tables.params.insert1((params, 400, 500, 1000, min_segment_s))
    key = make_key(name, "cut", [4], params)
    row = populate({**key, "target_interval_list_name": "everything"})
    df = row.fetch1_dataframe()

    kept = times[::30]
    pieces = [kept[(kept >= a) & (kept <= b)] for a, b in valid_raw]
    np.testing.assert_array_equal(df.index, np.concatenate(pieces))
    # Only the end of the recording needs a margin.
    expected = [[p[0], p[-1]] for p in pieces]
    expected[-1][1] = _away_from_ends(kept, N_RAW)[1]
    if min_segment_s:
        del expected[1]  # 0.6 s
    assert df.attrs["valid_times"] == expected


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


def test_leftover_merge_entry_is_named(
    tables, session, make_key, populate, lfp, firfilters_table, monkeypatch
):
    """Deleting a group shared with an LFPV1 leaves the entry of the LFPV2."""
    firfilters_table.create_standard_filters()
    key = make_key(session, "leftover", [4])
    populate(key)
    merge_id = (lfp.LFPOutput.LFPV2 & key).fetch1("merge_id")
    v1_key = {k: v for k, v in key.items() if k != "lfp_params_name"}
    v1_key.update(filter_name="LFP 0-400 Hz", filter_sampling_rate=30_000)
    lfp.v1.LFPSelection.insert1(v1_key)
    lfp.v1.LFPV1.populate(v1_key)

    (tables.group & key).delete(safemode=False)
    assert not lfp.LFPOutput.LFPV2 & key
    assert lfp.LFPOutput & {"merge_id": merge_id}

    make_key(session, "leftover", [4])
    command = f"(LFPOutput & {{'merge_id': '{merge_id}'}}).super_delete()"
    with pytest.raises(ValueError) as error:
        tables.selection.insert_selection(key)
    assert command in str(error.value)
    assert not tables.selection & key

    # A plain insert skips that check, so populate stops before it computes.
    tables.selection.insert1(key)
    with monkeypatch.context() as patch:
        patch.setattr(
            tables.lfp, "make_compute", lambda *args: pytest.fail("computed")
        )
        with pytest.raises(ValueError) as error:
            tables.lfp.populate(key)
    assert command in str(error.value)

    (lfp.LFPOutput & {"merge_id": str(merge_id)}).super_delete(safemode=False)
    assert not lfp.LFPOutput & {"merge_id": merge_id}
    assert len(populate(key)) == 1
    assert (lfp.LFPOutput.LFPV2 & key).fetch1("merge_id") == merge_id


def test_group_that_gained_an_electrode_is_refused(
    tables, session, make_key, populate
):
    """The stored LFP no longer has the electrodes its group names."""
    from spyglass.lfp.v2.pipeline import find_lfp_results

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
        with pytest.raises(ValueError, match=r"\[4\] then, \[4, 12\] now"):
            check()

    # What is listed is what the file has.
    assert list(row.fetch1_dataframe().columns) == [4]
    assert row.fetch1("electrode_ids") == [4]
    found = find_lfp_results(session)
    found = found[found.lfp_electrode_group_name == "grown"]
    assert list(found.electrodes) == [[4]]


def test_changed_times_are_refused(tables, session, make_key, populate):
    """The name of the target no longer says which times the LFP has."""
    target = {"nwb_file_name": session, "interval_list_name": "edited"}
    tables.intervals.insert1({**target, "valid_times": np.array([[49, 53.0]])})
    key = make_key(session, "times", [4])
    key["target_interval_list_name"] = "edited"
    row = populate(key)
    # The recording starts at 50 s.
    stored = row.fetch1("requested_times")
    np.testing.assert_allclose(stored, [[50, 53]], atol=1e-6)
    assert tables.selection.insert_selection(key) == key

    # A change outside the recording does not matter, and any other does.
    changes = [
        [[48, 53]],
        [[50, 53 + 1e-6]],
        [[50, 51], [51.5, 53]],
    ]
    for i, times in enumerate(changes):
        tables.intervals.update1({**target, "valid_times": np.array(times)})
        if i == 0:
            assert tables.selection.insert_selection(key) == key
            continue
        with pytest.raises(ValueError, match="'edited'.*changed") as error:
            tables.selection.insert_selection(key)
        assert "a new name" in str(error.value)
    printed = re.search(r"\(LFPV2 & (.*)\)\.delete\(\)", str(error.value))[1]
    (tables.lfp & ast.literal_eval(printed)).delete(safemode=False)
    assert not tables.lfp & key
    stored = populate(key).fetch1("requested_times")
    np.testing.assert_allclose(stored, changes[-1], atol=1e-6)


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
            for t in (
                tables.lfp,
                tables.intervals,
                tables.files,
                lfp.LFPOutput.LFPV2,
            )
        ]

    before = n_rows()
    with error:
        populate(key)
    assert n_rows() == before


# ---------------------------------- Imports ----------------------------------


def test_import_first(lfp, dj_config):
    """The package works as the first import of a new interpreter.

    Python imports it before any of its modules.
    """
    script = (
        "import datajoint as dj; "
        f"dj.config.load({dj_config!r}); "
        "from spyglass.lfp import LFPOutput; "
        "from spyglass.lfp.v2.lfp import LFPV2; "
        "import spyglass.lfp.v2.lfp_band; "
        "assert 'LFPV2' in LFPOutput().parts(camel_case=True)"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr


def test_dataframe_needs_one_row(tables, waves, make_lfp):
    for group in ("one", "two"):
        make_lfp("LFPV2", waves.name, group, [2, 5])
    with pytest.raises(KeyError, match="1 entry"):
        (tables.lfp & {"nwb_file_name": waves.name}).fetch1_dataframe()


def test_session_without_raw_data(tables):
    from spyglass.lfp.v2.lfp import fetch_raw

    with pytest.raises(ValueError, match="no raw data in Raw"):
        fetch_raw("none_.nwb")
