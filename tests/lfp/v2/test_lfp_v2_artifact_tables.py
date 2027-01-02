"""Tables that find artifacts, on LFPs from every source of ``LFPOutput``."""

import tracemalloc
from uuid import uuid4

import numpy as np
import pytest
from pynwb import NWBHDF5IO
from pynwb.ecephys import ElectricalSeries
from pynwb.testing.mock.file import mock_NWBFile

SOURCES = ["LFPV1", "LFPV2", "ImportedLFP"]


@pytest.fixture(scope="module")
def stored_lfp(lfp):
    from spyglass.lfp.v2 import stored_lfp

    return stored_lfp


# -------------------------------- Parameters --------------------------------


def test_shipped_params(tables, lfp):
    """v1's numbers, but for two of the MAD detector."""
    lfp.v1.LFPArtifactDetectionParameters().insert_default()

    def v1(name):
        stored = lfp.v1.LFPArtifactDetectionParameters & {
            "artifact_params_name": name
        }
        return stored.fetch1("artifact_params")[
            "artifact_detection_algorithm_params"
        ]

    def v2(name):
        row = tables.artifact_params & {"lfp_artifact_params_name": name}
        return row.fetch1("algorithm", "params")

    assert v2("none") == ("none", {})
    assert v2("mad_default") == (
        "mad",
        {
            **v1("default_mad"),
            "proportion_above_thresh": 0.25,
            "removal_window_ms": 50,
        },
    )


def _mad(name, **changes):
    params = dict(
        mad_thresh=6, proportion_above_thresh=0.5, removal_window_ms=50
    )
    return {
        "lfp_artifact_params_name": name,
        "algorithm": "mad",
        "params": {**params, **changes},
    }


def test_params_name_is_used_once(tables):
    row = _mad("artifact once")
    tables.artifact_params.insert1(row)
    tables.artifact_params.insert1(row)
    tables.artifact_params.insert([tuple(row.values())])
    changed = _mad("artifact once", mad_thresh=7)
    for insert in (
        lambda: tables.artifact_params.insert1(changed, skip_duplicates=True),
        lambda: tables.artifact_params.insert([changed], replace=True),
    ):
        with pytest.raises(ValueError, match="already used.*new name"):
            insert()
    with pytest.raises(ValueError, match="LFPArtifactParams.*new"):
        tables.artifact_params.update1(changed)
    stored = tables.artifact_params & "lfp_artifact_params_name='artifact once'"
    assert stored.fetch1() == row


@pytest.mark.parametrize(
    "row, message",
    [
        (_mad("bad", mad_thresh=-1), "mad_thresh must be above 0"),
        (_mad("bad", mad_thresh=None), "mad_thresh must be above 0"),
        (_mad("bad", threshold=1), r"unknown \['threshold'\]"),
        ({**_mad("bad"), "params": {}}, r"missing \['mad_thresh'"),
        ({**_mad("bad"), "params": None}, "must be a dictionary"),
        ({**_mad("bad"), "algorithm": "zscore"}, "Unknown artifact algorithm"),
    ],
)
def test_bad_params(tables, row, message):
    for insert in (
        lambda: tables.artifact_params.insert1(row),
        lambda: tables.artifact_params.insert([_mad("good"), row]),
        lambda: tables.artifact_params.insert([tuple(row.values())]),
    ):
        with pytest.raises(ValueError, match=message):
            insert()
    assert (
        not tables.artifact_params
        & "lfp_artifact_params_name in ('good', 'bad')"
    )


# -------------------------------- The LFP --------------------------------


@pytest.mark.parametrize("source", SOURCES)
def test_read_lfp_of_each_source(stored_lfp, waves, make_lfp, source):
    """Whatever units the file has, the signal is read in microvolts."""
    merge_id, group = make_lfp(source, waves.name, "read", waves.electrodes)
    found = stored_lfp.fetch_stored_lfp(waves.name, merge_id)
    assert found.lfp_electrode_group_name == group
    with found.open() as (lfp, timestamps, segments):
        assert sorted(lfp.electrode_ids) == waves.electrodes
        # Away from the filter's edges and the first pulse.
        part = slice(1000, 9000)
        uv = lfp.select(waves.electrodes).read(part.start, part.stop)
        times = timestamps[part]
        np.testing.assert_array_equal(segments.bounds, [[0, len(timestamps)]])
        assert segments.sampling_rate == pytest.approx(1000, abs=1e-6)
    np.testing.assert_allclose(times, 51 + np.arange(8000) / 1000)
    for column, electrode in enumerate(waves.electrodes):
        expected = sum(
            waves.analytic(band, electrode, None, times).real
            for band in ("theta", "ripple")
        )
        # v1 drops the fraction of a count, and counts are 0.195 uV.
        np.testing.assert_allclose(uv[:, column], expected, atol=1.5)
    assert np.all(np.abs(found.valid_times - [[50, 80]]) < 0.1)


def test_lookup_does_not_read_the_whole_file(
    tables, stored_lfp, waves, make_lfp, monkeypatch
):
    import datajoint.external

    merge_id, _ = make_lfp("LFPV2", waves.name, "read", waves.electrodes)
    monkeypatch.setattr(
        datajoint.external,
        "uuid_from_file",
        lambda *args, **kwargs: pytest.fail("checksum of the file"),
    )
    assert stored_lfp.fetch_stored_lfp(waves.name, merge_id)
    group = {
        "nwb_file_name": waves.name,
        "lfp_electrode_group_name": "read",
    }
    (tables.lfp & group).check_electrodes()


def test_remote_file_stays_open_while_it_is_read(
    stored_lfp, waves, make_lfp, only_remote, monkeypatch
):
    """The cache closes files that nobody holds when memory runs low."""
    from spyglass.utils import nwb_helper_fn

    cache = nwb_helper_fn.__open_nwb_files
    merge_id, _ = make_lfp("LFPV2", waves.name, "read", waves.electrodes)
    found = stored_lfp.fetch_stored_lfp(waves.name, merge_id)
    only_remote(found.path)
    with found.open() as (lfp, _, _):
        monkeypatch.setattr(type(cache), "_free_ram_ok", lambda self: False)
        cache.make_room()
        assert len(lfp.read(0, 10)) == 10
    assert found.path in cache
    cache.make_room()
    assert found.path not in cache


def test_unknown_lfp(stored_lfp, waves):
    with pytest.raises(ValueError, match="part_name='ImportedLFP'"):
        stored_lfp.fetch_stored_lfp(waves.name, uuid4())


def test_entry_of_a_deleted_v1_lfp(tables, lfp, waves, make_lfp, monkeypatch):
    """It is named before the LFP is computed again."""
    from spyglass.common import AnalysisNwbfile

    args = ("LFPV1", waves.name, "deleted v1", [2, 5])
    merge_id, _ = make_lfp(*args)
    entry = {"merge_id": merge_id}
    key = (tables.output.LFPV1 & entry).fetch1()
    (tables.output.LFPV1 & entry).delete_quick()
    row = lfp.v1.LFPV1 & key
    key = row.fetch1("KEY")
    row.delete_quick()
    with monkeypatch.context() as patch:
        patch.setattr(AnalysisNwbfile, "create", None)
        with pytest.raises(ValueError, match="LFPV1 row.*was deleted") as error:
            lfp.v1.LFPV1.populate(key)
    assert f"'{merge_id}'}}).super_delete()" in str(error.value)
    (tables.output & entry).super_delete(safemode=False)
    lfp.v1.LFPV1.populate(key)
    assert (tables.output.LFPV1 & key).fetch1("merge_id") == merge_id


def test_entry_without_its_lfp(tables, stored_lfp, waves, make_lfp):
    """One delete that reaches LFPs of two sources leaves an entry behind."""
    merge_ids = [
        make_lfp(source, waves.name, "two sources", [2, 5])[0]
        for source in ("LFPV1", "LFPV2")
    ]
    group = tables.group & {
        "nwb_file_name": waves.name,
        "lfp_electrode_group_name": "two sources",
    }
    group.delete(safemode=False)
    left = [m for m in merge_ids if tables.output & {"merge_id": m}]
    assert len(left) == 1
    with pytest.raises(ValueError, match=r"was deleted.*super_delete\(\)"):
        stored_lfp.fetch_stored_lfp(waves.name, left[0])
    (tables.output & {"merge_id": left[0]}).super_delete(safemode=False)
    for source in ("LFPV1", "LFPV2"):
        merge_id, _ = make_lfp(source, waves.name, "two sources", [2, 5])
        assert stored_lfp.fetch_stored_lfp(waves.name, merge_id)


# -------------------------------- Selection --------------------------------


def test_selection_can_be_repeated(tables, waves, make_lfp):
    merge_id, _ = make_lfp("LFPV2", waves.name, "read", waves.electrodes)
    key = {
        "nwb_file_name": waves.name,
        "lfp_merge_id": merge_id,
        "lfp_artifact_params_name": "none",
    }
    assert tables.artifact_selection.insert_selection(key) == key
    n_rows = len(tables.artifact_selection())
    assert tables.artifact_selection.insert_selection(key) == key
    # A merge id that was copied as text selects the same row.
    as_text = {**key, "lfp_merge_id": str(merge_id)}
    assert tables.artifact_selection.insert_selection(as_text) == key
    in_capitals = {
        **key,
        "nwb_file_name": waves.name.upper(),
        "lfp_artifact_params_name": "NONE",
    }
    assert tables.artifact_selection.insert_selection(in_capitals) == key
    assert len(tables.artifact_selection()) == n_rows
    assert (tables.artifact_selection & as_text).fetch("KEY") == [key]


def test_bad_selections(tables, waves, make_lfp, mini_copy_name):
    merge_id, _ = make_lfp("LFPV2", waves.name, "read", waves.electrodes)
    key = {
        "nwb_file_name": waves.name,
        "lfp_merge_id": merge_id,
        "lfp_artifact_params_name": "none",
    }
    n_rows = len(tables.artifact_selection())
    for changes, message in (
        (
            {"nwb_file_name": mini_copy_name},
            f"belongs to session '{waves.name}', not to '{mini_copy_name}'",
        ),
        ({"lfp_merge_id": uuid4()}, "no entry with this lfp_merge_id"),
        ({"lfp_artifact_params_name": "x"}, "LFPArtifactParams.insert_default"),
        ({"merge_id": merge_id}, "needs exactly"),
    ):
        with pytest.raises(ValueError, match=message):
            tables.artifact_selection.insert_selection({**key, **changes})
    assert len(tables.artifact_selection()) == n_rows


def test_plain_insert_with_another_session_fails_in_make(
    tables, waves, make_lfp, mini_copy_name
):
    merge_id, _ = make_lfp("LFPV2", waves.name, "read", waves.electrodes)
    key = {
        "nwb_file_name": mini_copy_name,
        "lfp_merge_id": merge_id,
        "lfp_artifact_params_name": "none",
    }
    tables.artifact_selection.insert1(key)
    try:
        with pytest.raises(
            ValueError, match=f"LFPArtifactSelection row.*'{waves.name}', not"
        ):
            tables.artifacts.populate(key)
        assert not tables.artifacts & key
    finally:
        (tables.artifact_selection & key).delete_quick()


def test_common_lfp_is_refused(tables, common, waves):
    """The oldest LFP table names no electrode group."""
    session = {"nwb_file_name": waves.name}
    common.LFPSelection.insert1(session)
    file_name = tables.files().create(waves.name)
    tables.files().add(waves.name, file_name)
    tables.intervals.insert1(
        {**session, "interval_list_name": "common", "valid_times": [[50, 80]]}
    )
    common.FirFilterParameters().add_filter(
        "common test", 10_000, "lowpass", [400, 425], "test"
    )
    common.LFP.insert1(
        {
            **session,
            "interval_list_name": "common",
            "filter_name": "common test",
            "filter_sampling_rate": 10_000,
            "analysis_file_name": file_name,
            "lfp_object_id": "x",
            "lfp_sampling_rate": 1000,
        },
        allow_direct_insert=True,
    )
    tables.output.insert1(session, part_name="CommonLFP")
    key = {
        **session,
        "lfp_merge_id": (tables.output.CommonLFP & session).fetch1("merge_id"),
        "lfp_artifact_params_name": "none",
    }
    with pytest.raises(ValueError, match="CommonLFP.*not supported.*LFPV2"):
        tables.artifact_selection.insert_selection(key)
    assert not tables.artifact_selection & key


def test_group_that_gained_an_electrode_is_refused(tables, waves, make_lfp):
    merge_id, group = make_lfp("LFPV2", waves.name, "grown", [2, 5])
    key = {
        "nwb_file_name": waves.name,
        "lfp_merge_id": merge_id,
        "lfp_artifact_params_name": "none",
    }
    tables.artifact_selection.insert_selection(key)
    tables.group.create_lfp_electrode_group(
        waves.name, group, [2, 5, 9], skip_duplicates=True
    )
    for use in (
        lambda: tables.artifact_selection.insert_selection(key),
        lambda: tables.artifacts.populate(key),
    ):
        with pytest.raises(ValueError, match=r"\[2, 5\] then, \[2, 5, 9\] now"):
            use()


# -------------------------------- Detection --------------------------------


@pytest.mark.parametrize("source", SOURCES)
def test_pulse_is_found(tables, waves, make_lfp, detect_in, source):
    """The one on all electrodes, but not the one on a single electrode."""
    merge_id, _ = make_lfp(source, waves.name, "read", waves.electrodes)
    row = tables.artifacts & detect_in(waves.name, merge_id, "mad_default")
    artifacts = row.fetch1("artifact_times")
    pulse, half_window = waves.pulses["all"], 0.025
    assert artifacts.min() <= pulse - half_window + 0.002
    assert artifacts.max() >= pulse + 0.019 + half_window - 0.002
    # The lowpass filter can reach further.
    assert np.all(np.abs(artifacts - pulse) < 0.1)

    assert row.fetch1("spyglass_version") == row._spyglass_version

    # The interval is what is left of the valid times.
    interval = (tables.intervals & row.fetch1()).fetch1()
    assert interval["interval_list_name"].startswith("lfp_artifact_v2_")
    assert interval["pipeline"] == "lfp_artifact_v2"
    free = interval["valid_times"]
    assert len(free) == len(artifacts) + 1
    np.testing.assert_allclose(free[:-1, 1], artifacts[:, 0] - 1e-3)
    np.testing.assert_allclose(free[1:, 0], artifacts[:, 1] + 1e-3)


def test_none_keeps_every_valid_time(tables, waves, make_lfp, detect_in):
    merge_id, _ = make_lfp("LFPV2", waves.name, "read", waves.electrodes)
    row = tables.artifacts & detect_in(waves.name, merge_id, "none")
    assert row.fetch1("artifact_times").shape == (0, 2)
    valid = (tables.output.LFPV2 & {"merge_id": merge_id}).fetch1("KEY")
    lfp_row = tables.lfp & (tables.output.LFPV2 & valid).fetch1()
    np.testing.assert_array_equal(
        (tables.intervals & row.fetch1()).fetch1("valid_times"),
        (tables.intervals & lfp_row.fetch1()).fetch1("valid_times"),
    )


@pytest.mark.parametrize("source", SOURCES)
def test_artifact_on_one_electrode(tables, waves, make_lfp, detect_in, source):
    """Too few electrodes for the group, but kept for that electrode.

    The columns of the imported LFP are not in the order of the electrodes.
    """
    merge_id, _ = make_lfp(source, waves.name, "read", waves.electrodes)
    key = detect_in(waves.name, merge_id, "mad half")
    group = (tables.artifacts & key).fetch1("artifact_times")
    electrodes = (tables.artifacts.Electrode & key).fetch(as_dict=True)
    by_electrode = {r["electrode_id"]: r["artifact_times"] for r in electrodes}
    first, second = waves.pulses.values()

    def has(times, pulse):
        return bool(np.any(np.abs(times - pulse) < 0.1))

    assert has(group, first) and not has(group, second)
    assert sorted(by_electrode) == waves.electrodes
    assert all(has(times, first) for times in by_electrode.values())
    assert [e for e in by_electrode if has(by_electrode[e], second)] == [9]


def test_nothing_left(tables, waves, make_lfp, monkeypatch):
    """A window longer than the recording removes everything."""
    tables.artifact_params.insert1(_mad("mad wide", removal_window_ms=1e5))
    merge_id, _ = make_lfp("LFPV2", waves.name, "read", waves.electrodes)
    key = tables.artifact_selection.insert_selection(
        {
            "nwb_file_name": waves.name,
            "lfp_merge_id": merge_id,
            "lfp_artifact_params_name": "mad wide",
        }
    )
    counted = (tables.artifacts, tables.artifacts.Electrode, tables.intervals)
    before = [len(t()) for t in counted]
    with pytest.raises(
        ValueError, match="mad wide.*No valid times.*removing the artifacts"
    ):
        tables.artifacts.populate(key)

    def refuse(*args, **kwargs):
        raise RuntimeError("no electrodes")

    # The master and its interval are already inserted when this fails.
    monkeypatch.setattr(tables.artifacts.Electrode, "insert", refuse)
    tables.artifact_params.insert1(_mad("mad refused"))
    key = tables.artifact_selection.insert_selection(
        {**key, "lfp_artifact_params_name": "mad refused"}
    )
    with pytest.raises(RuntimeError, match="no electrodes"):
        tables.artifacts.populate(key)
    assert [len(t()) for t in counted] == before


@pytest.fixture
def write_lfp(tmp_path, stored_lfp):
    """Store an LFP outside the database, for the compute step only."""

    def write(n_electrodes, n_time=400_000):
        nwbf = mock_NWBFile()
        group = nwbf.create_electrode_group(
            "0", "d", "CA1", device=nwbf.create_device("p")
        )
        for e in range(n_electrodes):
            nwbf.add_electrode(id=e, location="CA1", group=group)
        rng = np.random.default_rng(0)
        series = ElectricalSeries(
            name="lfp",
            data=rng.normal(size=(n_time, n_electrodes)).astype(np.float32),
            electrodes=nwbf.create_electrode_table_region(
                list(range(n_electrodes)), "d"
            ),
            conversion=1e-6,
            rate=1000.0,
        )
        nwbf.add_acquisition(series)
        path = tmp_path / f"{n_electrodes}.nwb"
        with NWBHDF5IO(path, "w") as io:
            io.write(nwbf)
        return stored_lfp.StoredLFP(
            lfp_electrode_group_name="x",
            valid_times=np.array([[0.0, n_time / 1000]]),
            path=str(path),
            object_id=series.object_id,
        )

    return write


def test_memory_does_not_grow_with_electrodes(tables, write_lfp):
    row = tables.artifact_params & {"lfp_artifact_params_name": "mad_default"}
    algorithm, values = row.fetch1("algorithm", "params")
    peaks = []
    for n_electrodes in (4, 24):
        stored = write_lfp(n_electrodes)
        tracemalloc.start()
        tables.artifacts().make_compute({}, algorithm, values, stored)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert peaks[1] < 1.1 * peaks[0]
