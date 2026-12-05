from pathlib import Path

import datajoint as dj
import pytest


@pytest.fixture(scope="session")
def export_tbls(common):
    from spyglass.common.common_usage import Export, ExportSelection

    return ExportSelection(), Export()


@pytest.fixture(scope="session")
def intersect_export_selection(trodes_pos_v1, export_tbls, teardown):
    ExportSelection, _ = export_tbls
    trodes_pos_v1.fetch_nwb()

    ExportSelection.start_export(paper_id="intersect_selection", analysis_id=1)
    _ = trodes_pos_v1 & "interval_list_name = 'pos 0 valid times'"
    ExportSelection.stop_export()

    yield dict(paper_id="intersect_selection")

    if teardown:
        ExportSelection.stop_export()
        ExportSelection.super_delete(warn=False, safemode=False)


@pytest.fixture(scope="session")
def custom_analysis_file(mini_copy_name, dj_conn, common, teardown):
    """Create a custom AnalysisNwbfile table and file for testing."""
    import datajoint as dj

    from spyglass.utils.dj_mixin import SpyglassAnalysis, SpyglassMixin

    prefix = "testexport"
    original_prefix = dj.config.get("custom", {}).get("database.prefix")

    if "custom" not in dj.config:
        dj.config["custom"] = {}
    dj.config["custom"]["database.prefix"] = prefix

    try:
        schema = dj.schema(f"{prefix}_nwbfile")
        Nwbfile = common.common_nwbfile.Nwbfile  # noqa F401

        @schema
        class AnalysisNwbfile(SpyglassAnalysis, dj.Manual):
            definition = """This definition is managed by SpyglassAnalysis"""

        @schema
        class CustomDownstream(SpyglassMixin, dj.Manual):
            definition = """
            foreign_id: int auto_increment
            ---
            -> AnalysisNwbfile
            """

            @property
            def _nwb_table_tuple(self):
                """Return tuple of (table, attr) for NWB file access."""
                return (AnalysisNwbfile, "analysis_file_name")

            def insert_by_name(self, fname):
                super().insert1(dict(analysis_file_name=fname))

        table = AnalysisNwbfile()
        downstream = CustomDownstream()
        table.delete(safemode=False)  # Clean slate
        analysis_file_name = table.create(mini_copy_name)
        table.add(mini_copy_name, analysis_file_name)
        downstream.insert_by_name(analysis_file_name)

        yield table, downstream, analysis_file_name

        if teardown:
            (table & {"analysis_file_name": analysis_file_name}).delete(
                safemode=False
            )

            file_path = Path(table.get_abs_path(analysis_file_name))
            if file_path.exists():
                file_path.unlink()
    finally:
        if original_prefix:
            dj.config["custom"]["database.prefix"] = original_prefix
        elif "database.prefix" in dj.config.get("custom", {}):
            del dj.config["custom"]["database.prefix"]


@pytest.fixture(scope="session")
def gen_export_selection(
    lfp,
    trodes_pos_v1,
    track_graph,
    export_tbls,
    populate_lfp,
    pos_merge_tables,
    pop_common_electrode_group,
    common,
    upsample_position,
    custom_analysis_file,
    teardown,
):
    ExportSelection, _ = export_tbls
    pos_merge, lin_merge = pos_merge_tables
    _ = populate_lfp
    custom_table, custom_downstream, custom_file = custom_analysis_file

    ExportSelection.delete(safemode=False)

    ExportSelection.start_export(paper_id=1, analysis_id=1)
    lfp.v1.LFPV1().fetch_nwb()
    trodes_pos_v1.fetch()

    ExportSelection.start_export(paper_id=1, analysis_id=2)
    track_graph.fetch()

    ExportSelection.start_export(paper_id=1, analysis_id=3)
    _ = pop_common_electrode_group & "electrode_group_name = 1"
    _ = trodes_pos_v1 * (
        common.IntervalList & "interval_list_name = 'pos 0 valid times'"
    )  # Note for PR: table and restriction change because join no longer logs empty results

    ExportSelection.start_export(paper_id=1, analysis_id=4)
    merge_key = (
        pos_merge.TrodesPosV1 & "trodes_pos_params_name LIKE '%ups%'"
    ).fetch1("KEY")
    (pos_merge & merge_key).fetch_nwb()

    ExportSelection.start_export(paper_id=1, analysis_id=5)
    trodes_pos_v1._export_cache.clear()  # Clear cache to ensure proj table is captured
    projected_table = trodes_pos_v1.proj(
        proj_interval_list_name="interval_list_name"
    )
    proj_restr = (
        projected_table & "proj_interval_list_name = 'pos 0 valid times'"
    )
    assert len(proj_restr) > 0, "No entries found for projected table"

    ExportSelection.start_export(paper_id=1, analysis_id=6)
    trodes_pos_v1._export_cache.clear()  # Clear cache to ensure proj table is captured
    _ = trodes_pos_v1 & (
        common.IntervalList & "interval_list_name = 'pos 0 valid times'"
    )

    ExportSelection.start_export(paper_id=1, analysis_id=7)

    # NEW: Test fetch_nwb on downstream table with custom AnalysisNwbfile parent
    # This should trigger _copy_to_master and insert into ExportSelection.File
    custom_downstream.fetch_nwb()

    ExportSelection.stop_export()

    yield dict(
        paper_id=1,
        custom_table=custom_table,
        custom_downstream=custom_downstream,
        custom_file=custom_file,
    )

    if teardown:
        ExportSelection.stop_export()
        ExportSelection.super_delete(warn=False, safemode=False)


def test_custom_analysis_file_setup(custom_analysis_file):
    table, downstream, analysis_file_name = custom_analysis_file

    # Verify the custom AnalysisNwbfile entry exists
    assert (
        len(table & {"analysis_file_name": analysis_file_name}) == 1
    ), "Custom AnalysisNwbfile entry not created"

    # Verify the custom downstream entry exists
    assert (
        len(downstream & {"analysis_file_name": analysis_file_name}) == 1
    ), "Custom downstream entry not created"

    # Verify the analysis_table property is set correctly
    assert (
        downstream.analysis_table.full_table_name == table.full_table_name
    ), "Custom downstream analysis_table property not set correctly"


@pytest.mark.very_slow
def test_export_selection_files(gen_export_selection, export_tbls):
    ExportSelection, _ = export_tbls
    paper_key = {"paper_id": gen_export_selection["paper_id"]}

    len_fi = len(ExportSelection * ExportSelection.File & paper_key)
    assert (
        len_fi == 3
    ), "Selection files not captured correctly (expected 2 standard + 1 custom)"


def test_export_selection_tables(gen_export_selection, export_tbls):
    ExportSelection, _ = export_tbls
    paper_key = {"paper_id": gen_export_selection["paper_id"]}

    paper = ExportSelection * ExportSelection.Table & paper_key
    len_tbl_1 = len(paper & dict(analysis_id=1))
    len_tbl_2 = len(paper & dict(analysis_id=2))
    assert len_tbl_1 == 3, "Selection tables not captured correctly"
    assert len_tbl_2 == 1, "Selection tables not captured correctly"


def test_export_selection_joins(
    gen_export_selection, export_tbls, common, trodes_pos_v1
):
    ExportSelection, _ = export_tbls
    paper_key = {"paper_id": gen_export_selection["paper_id"]}

    restr = (
        ExportSelection * ExportSelection.Table
        & paper_key
        & dict(analysis_id=3)
    )

    elect_grp_tbl = common.ElectrodeGroup.full_table_name
    restr_elect_grp = restr & dict(table_name=elect_grp_tbl)
    assert "electrode_group_name = 1" in restr_elect_grp.fetch1(
        "restriction"
    ), "Export restriction not captured correctly"

    assert "pos 0 valid times" in (
        restr & {"table_name": trodes_pos_v1.full_table_name}
    ).fetch1("restriction"), "Export join not captured correctly"


def test_condense_restrictions_normalizes(export_tbls, common):
    """Order and repeats in the logged restrictions must not change the result.

    The fetch that supplies these has no `order_by`, so the same selection can
    come back in a different order on a later run. Reverting the sort or the
    dedupe has to make this fail, which two identical calls would not catch.
    """
    ExportSelection, _ = export_tbls
    table_name = common.Nwbfile.full_table_name

    restrs = ["nwb_file_name = 'a.nwb'", "nwb_file_name = 'b.nwb'"]

    forward = ExportSelection._condense_restrictions(table_name, restrs)
    reverse = ExportSelection._condense_restrictions(
        table_name, list(reversed(restrs))
    )
    repeated = ExportSelection._condense_restrictions(
        table_name, restrs + [restrs[0]]
    )

    assert forward == reverse, "Condensed restriction depends on input order."
    assert forward == repeated, "Condensed restriction kept a duplicate."
    assert all(r in forward for r in restrs), "Condensing dropped a condition."


@pytest.mark.parametrize("value", ["a%b.nwb", "a%%b.nwb", "50%.nwb"])
def test_condense_restrictions_keeps_percent(export_tbls, common, value):
    """A condensed restriction must carry a single `%` per `%` in the value.

    A logged restriction arrives escaped for immediate use, and this result is
    stored in `Export.Table.restriction` and re-applied.
    """
    from datajoint.condition import make_condition

    from spyglass.utils.sql_helper_fn import bash_escape_sql

    ExportSelection, _ = export_tbls
    table = common.Nwbfile()
    table_name = table.full_table_name

    # As `_log_fetch` -> `_insert_log` writes it
    logged = bash_escape_sql(
        make_condition(table, {"nwb_file_name": value}, set()),
        add_newline=False,
    )
    condensed = ExportSelection._condense_restrictions(table_name, [logged])

    # Re-applying the stored text must reach the server as the plain value
    served = make_condition(table, condensed, set()) % ()
    assert value in served, f"Percent lost re-applying {condensed}: {served}"


def test_export_selection_restr_deterministic(
    gen_export_selection, export_tbls
):
    """The same selection yields the same leaf restrictions end to end."""
    ExportSelection, _ = export_tbls
    paper_key = {"paper_id": gen_export_selection["paper_id"]}

    def leaf_restrictions(graph):
        return {table: graph._get_restr(table) for table in graph.leaves}

    first = leaf_restrictions(
        ExportSelection.get_restr_graph(paper_key, cascade=False)
    )
    second = leaf_restrictions(
        ExportSelection.get_restr_graph(paper_key, cascade=False)
    )

    assert first == second, "Leaf restrictions differed between identical runs."
    assert all(
        isinstance(restr, str) for restr in first.values()
    ), "Leaf restrictions should be plain conditions."


def test_export_selection_merge_fetch(
    gen_export_selection, export_tbls, trodes_pos_v1
):
    ExportSelection, _ = export_tbls
    paper_key = {"paper_id": gen_export_selection["paper_id"]}

    paper = ExportSelection * ExportSelection.Table & paper_key
    restr = paper & dict(analysis_id=4)

    assert trodes_pos_v1.full_table_name in restr.fetch(
        "table_name"
    ), "Export merge not captured correctly"


def test_export_selection_proj(
    gen_export_selection, export_tbls, trodes_pos_v1
):
    ExportSelection, _ = export_tbls
    paper_key = gen_export_selection

    paper = ExportSelection * ExportSelection.Table & paper_key
    restr = paper & dict(analysis_id=5)

    assert trodes_pos_v1.full_table_name in restr.fetch(
        "table_name"
    ), "Export projection not captured correctly"

    assert "proj_interval_list_name" not in restr.fetch1(
        "restriction"
    ), "Export projection restriction not remapped correctly"


def test_export_selection_compound(
    gen_export_selection, export_tbls, trodes_pos_v1, common
):
    ExportSelection, _ = export_tbls
    paper_key = gen_export_selection

    paper = ExportSelection * ExportSelection.Table & paper_key
    restr = paper & dict(analysis_id=6)

    assert trodes_pos_v1.full_table_name in restr.fetch(
        "table_name"
    ), "Export compound did not capture outer table correctly"

    assert common.IntervalList.full_table_name in restr.fetch(
        "table_name"
    ), "Export compound did not capture inner table correctly"

    trodes_restriction = (
        restr & dict(table_name=trodes_pos_v1.full_table_name)
    ).fetch1("restriction")
    assert (
        len(trodes_pos_v1 & trodes_restriction) == 2
    ), "Export compound did not capture outer restriction correctly"


def test_unrestricted_fetch_logs_keys(gen_export_selection, export_tbls):
    """An unrestricted fetch logs the keys it read, not a whole-table match.

    A leaf is the OR of its table's logged restrictions, so a restriction
    matching everything would widen that leaf to the entire table at export
    time -- including rows the analysis never touched.
    """
    ExportSelection, _ = export_tbls
    paper_key = {"paper_id": gen_export_selection["paper_id"]}

    shared = (
        ExportSelection * ExportSelection.Table
        & paper_key
        & "table_name LIKE '`%common%'"
    ).fetch("restriction")
    trivial = [
        r for r in shared if str(r).strip() in ("(True)", "True", "(1)", "1")
    ]
    assert not trivial, f"Whole-table restrictions logged: {trivial}"

    # The fixture fetches TrackGraph unrestricted, so its log entry should
    # name the key it read rather than match everything.
    track_restr = (
        ExportSelection * ExportSelection.Table
        & paper_key
        & "table_name LIKE '%track_graph%'"
    ).fetch("restriction")
    assert track_restr, "No TrackGraph entry logged"
    assert any(
        "track_graph_name" in str(r) for r in track_restr
    ), f"TrackGraph fetch not logged as keys: {track_restr}"


def test_reject_trivially_true(export_tbls):
    """A shared table's whole-table restriction raises instead of exporting."""
    ExportSelection, _ = export_tbls
    shared = "`common_position`.`track_graph`"

    # `((TRUE))` is what `Table & "TRUE"` logs: the string is wrapped in an
    # AndList, and `make_condition` parenthesizes each level.
    for form in ("(True)", "True", "(1)", "1", "((TRUE))"):
        with pytest.raises(ValueError) as err:
            ExportSelection._reject_trivially_true(
                shared, ["track_graph_name = 'a'", form], key={"export_id": 1}
            )
        assert shared in str(err.value), "Error should name the table"
        assert "'export_id': 1" in str(
            err.value
        ), "Error should quote the key, to name the rows to inspect"

    ExportSelection._reject_trivially_true(  # clean list must not raise
        shared, ["track_graph_name = 'a'", "track_graph_name = 'b'"]
    )


def test_condense_restrictions_passes_key(export_tbls):
    """The rejection raised while condensing names the rows to inspect."""
    ExportSelection, _ = export_tbls
    shared = "`common_position`.`track_graph`"

    with pytest.raises(ValueError) as err:
        ExportSelection._condense_restrictions(
            shared, ["track_graph_name = 'a'", "True"], key={"paper_id": "p"}
        )

    assert "'paper_id': 'p'" in str(
        err.value
    ), "Condensing dropped the export key on the way to the rejection"


def test_allow_trivially_true_custom(export_tbls):
    """A user's own table may be exported whole -- that can be the intent."""
    ExportSelection, _ = export_tbls
    custom = "`testexport_nwbfile`.`analysis_nwbfile`"

    ExportSelection._reject_trivially_true(custom, ["(True)"])


def tests_export_selection_max_id(gen_export_selection, export_tbls):
    ExportSelection, _ = export_tbls
    _ = gen_export_selection

    exp_id = max(ExportSelection.fetch("export_id"))
    got_id = ExportSelection._max_export_id(1)
    assert exp_id == got_id, "Max export id not captured correctly"


@pytest.fixture(scope="session")
def populate_export(export_tbls, gen_export_selection, teardown):
    _, Export = export_tbls
    paper_key = {"paper_id": gen_export_selection["paper_id"]}
    Export.populate_paper(**paper_key)
    key = (Export & paper_key).fetch("export_id", as_dict=True)

    yield (Export.Table & key), (Export.File & key)

    if teardown:
        Export.super_delete(warn=False, safemode=False)


@pytest.fixture(scope="session")
def populate_intersect_export(
    intersect_export_selection, export_tbls, teardown
):
    _, Export = export_tbls
    included_nwb_files = ["null_.nwb"]
    Export.populate_paper(
        **intersect_export_selection,
        included_nwb_files=included_nwb_files,
        n_processes=4,
    )
    key = (Export & intersect_export_selection).fetch("export_id", as_dict=True)

    yield (Export.Table & key), (Export.File & key)

    if teardown:
        Export.super_delete(warn=False, safemode=False)


@pytest.mark.slow
def test_export_populate(populate_export, custom_analysis_file):
    table, file = populate_export

    assert len(file) == 5, "Export files not captured correctly"
    assert len(table) == 39, "Export tables not captured correctly"


@pytest.mark.slow
def test_export_populate_identity(populate_export, dj_conn):
    """The exported tables must be a valid, distinct set of spyglass tables.

    A cascade that reaches the wrong tables can still reach the right *number*
    of them, so check identity rather than count alone.
    """
    table, _ = populate_export
    names = list(table.fetch("table_name"))

    assert len(set(names)) == len(names), "Export captured duplicate tables"

    dj_conn.dependencies.load()
    known = set(dj_conn.dependencies.nodes)
    # External tables are legitimately exported but never appear in the
    # dependency graph: `Dependencies.load` filters `table_name NOT LIKE "~%"`.
    unknown = {
        name
        for name in set(names) - known
        if not name.split(".")[-1].strip("`").startswith("~")
    }
    assert (
        not unknown
    ), f"Export captured tables absent from the graph: {unknown}"


def test_intersect_export_populate(populate_intersect_export, common):
    table, file = populate_intersect_export

    assert len(file) == 0, "Intersection failed to censor files"
    assert (
        len(table & {"table_name": common.Nwbfile.full_table_name}) == 0
    ), "Intersection failed to censor entries"


class _StopAfterCleanup(Exception):
    """Stands in for the restriction graph build that follows cleanup."""


def _make_until_cleanup(monkeypatch, export_id):
    """Run ``Export.make`` up to and including superseded-export cleanup."""
    from spyglass.common.common_usage import Export, ExportSelection

    def _stop(*args, **kwargs):
        raise _StopAfterCleanup

    monkeypatch.setattr(ExportSelection, "get_restr_graph", _stop)
    with pytest.raises(_StopAfterCleanup):
        Export().make({"export_id": export_id})


REEXPORT_PAPER = "reexport_cleanup_test"


def _insert_selection(analysis_id):
    """Insert a selection of the re-export paper and return its export_id."""
    from spyglass.common.common_usage import ExportSelection

    return ExportSelection().insert1_return_pk(
        {
            "paper_id": REEXPORT_PAPER,
            "analysis_id": analysis_id,
            "spyglass_version": "test",
        }
    )


def _insert_export(export_id, n_files=1):
    """Insert the Export rows of a selection and return its File keys."""
    from spyglass.common.common_usage import Export

    Export.insert1(
        {"export_id": export_id, "paper_id": REEXPORT_PAPER},
        allow_direct_insert=True,
    )
    Export.Table.insert1(
        {
            "export_id": export_id,
            "table_id": 0,
            "table_name": "x",
            "restriction": "x",
        },
        allow_direct_insert=True,
    )
    file_keys = [{"export_id": export_id, "file_id": i} for i in range(n_files)]
    Export.File.insert(
        [
            {**key, "file_path": f"/tmp/{key['file_id']}.nwb"}
            for key in file_keys
        ],
        allow_direct_insert=True,
    )
    return file_keys


def _insert_dandi_path(file_key):
    """Record a DANDI upload of one exported file."""
    from spyglass.common.common_dandi import DandiPath

    DandiPath.insert1(
        {
            **file_key,
            "dandiset_id": "000001",
            "filename": "uploaded.nwb",
            "dandi_path": "sub-test/uploaded.nwb",
            "dandi_instance": "dandi",
        }
    )


@pytest.fixture
def superseded_export(export_tbls):
    """An exported selection and a newer selection of the same paper.

    Yields the old export_id, the new export_id, and the old File key.
    """
    ExportSelection, _ = export_tbls
    try:
        old_id = _insert_selection("a1")
        (file_key,) = _insert_export(old_id)
        yield old_id, _insert_selection("a2"), file_key
    finally:
        (ExportSelection & {"paper_id": REEXPORT_PAPER}).super_delete(
            warn=False, safemode=False
        )


def test_reexport_deletes_superseded_parts(superseded_export, monkeypatch):
    """Re-export removes both Table and File parts of a superseded export."""
    from spyglass.common.common_usage import Export

    old_id, new_id, file_key = superseded_export
    _make_until_cleanup(monkeypatch, new_id)

    assert (
        len(Export.Table & {"export_id": old_id}) == 0
    ), "stale Export.Table row leaked after re-export"
    assert (
        len(Export.File & file_key) == 0
    ), "stale Export.File row leaked after re-export"


def test_reexport_keeps_dandi_referenced_files(superseded_export, monkeypatch):
    """A superseded File row with DANDI provenance survives cleanup."""
    from spyglass.common.common_dandi import DandiPath
    from spyglass.common.common_usage import Export

    old_id, new_id, file_key = superseded_export
    _insert_dandi_path(file_key)
    _make_until_cleanup(monkeypatch, new_id)

    assert (
        len(Export.Table & {"export_id": old_id}) == 0
    ), "stale Export.Table row leaked after re-export"
    assert (
        len(Export.File & file_key) == 1
    ), "Export.File row with a DandiPath row was deleted"
    assert len(DandiPath & file_key) == 1, "DandiPath row was deleted"


def test_reexport_deletes_validation_rows(superseded_export, monkeypatch):
    """DANDI validation of a superseded export goes with its File rows."""
    from spyglass.common.common_dandi import (
        DandiValidation,
        DandiValidationSelection,
    )
    from spyglass.common.common_usage import Export

    _, new_id, file_key = superseded_export
    DandiValidationSelection.insert1(file_key)
    DandiValidation.insert1(file_key, allow_direct_insert=True)
    _make_until_cleanup(monkeypatch, new_id)

    assert (
        len(Export.File & file_key) == 0
    ), "validated Export.File row leaked after re-export"
    assert (
        len(DandiValidationSelection & file_key) == 0
    ), "validation selection of a superseded export was kept"
    assert (
        len(DandiValidation & file_key) == 0
    ), "validation of a superseded export was kept"


def test_reexport_cleanup_is_per_export_inside_transaction(
    superseded_export, monkeypatch
):
    """Inside a transaction, one uploaded export does not keep another."""
    from spyglass.common.common_dandi import (
        DandiPath,
        DandiValidationSelection,
    )
    from spyglass.common.common_usage import Export

    # Two superseded exports: the first uploaded one of its two files
    uploaded_id, plain_id, uploaded_key = superseded_export
    other_key = {"export_id": uploaded_id, "file_id": 1}
    Export.File.insert1(
        {**other_key, "file_path": "/tmp/not-uploaded.nwb"},
        allow_direct_insert=True,
    )
    (plain_key,) = _insert_export(plain_id)
    new_id = _insert_selection("a3")
    _insert_dandi_path(uploaded_key)
    DandiValidationSelection.insert([other_key, plain_key])

    # As in populate: an open transaction, and safemode as users have it
    monkeypatch.setitem(dj.config, "safemode", True)
    export = Export()
    with export.connection.transaction:
        export._delete_superseded_exports(
            [uploaded_id, plain_id, new_id], new_id
        )

    assert (
        len(Export.File & {"export_id": uploaded_id}) == 2
    ), "uploaded export lost a File row"
    assert (
        len(DandiValidationSelection & other_key) == 1
    ), "uploaded export lost a validation row"
    assert len(DandiPath & uploaded_key) == 1, "DandiPath row was deleted"
    assert (
        len(Export.File & plain_key) == 0
    ), "another export's upload kept a stale Export.File row"
    assert (
        len(DandiValidationSelection & plain_key) == 0
    ), "another export's upload kept a stale validation row"


def test_invalid_export_id(export_tbls):
    ExportSelection, _ = export_tbls
    ExportSelection.start_export(paper_id=2, analysis_id=1)
    with pytest.raises(RuntimeError):
        ExportSelection.export_id = 99
    ExportSelection.stop_export()


def test_del_export_id(export_tbls):
    ExportSelection, _ = export_tbls
    ExportSelection.start_export(paper_id=2, analysis_id=1)
    del ExportSelection.export_id
    assert ExportSelection.export_id == 0, "Export id not reset correctly"


# ==================== CUSTOM ANALYSISNWBFILE EXPORT TESTS ====================


def test_custom_analysis_copy_to_master(gen_export_selection, common):
    """Test that custom AnalysisNwbfile entries are copied to master table.

    Verifies the copy-to-master approach documented in TASK4_EXPORT.md:
    - Custom entries exist in both custom and master AnalysisNwbfile tables
    - Entry in master table has matching data
    - Export includes the custom file
    """
    custom_table = gen_export_selection["custom_table"]
    custom_file = gen_export_selection["custom_file"]
    custom_dict = {"analysis_file_name": custom_file}
    master_table = common.common_nwbfile.AnalysisNwbfile()

    # Verify custom entry exists
    custom_entry = custom_table & custom_dict
    assert len(custom_entry) == 1, "Custom table entry not found"

    # Verify entry was copied to master table
    master_entry = master_table & custom_dict
    assert len(master_entry) == 1, "Entry not copied to master AnalysisNwbfile"

    # Verify the copied entry has correct data
    custom_data = custom_entry.fetch1()
    master_data = master_entry.fetch1()

    assert custom_data == master_data, "Data mismatch in copied AnalysisNwbfile"


def test_custom_analysis_in_export(gen_export_selection, populate_export):
    """Test that custom AnalysisNwbfile is included in final Export.

    Verifies:
    - Custom file appears in Export.File
    - File path is correct
    """
    custom_table = gen_export_selection["custom_table"]
    custom_file = gen_export_selection["custom_file"]
    _, export_files = populate_export

    # Get all file paths from export
    file_paths = export_files.fetch("file_path")

    # Check that our custom file's path appears in export
    custom_abs_path = custom_table.get_abs_path(custom_file)
    assert any(
        custom_abs_path in fp for fp in file_paths
    ), f"Custom file {custom_abs_path} not in export files"
