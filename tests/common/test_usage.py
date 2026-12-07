from pathlib import Path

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


@pytest.fixture
def log_one_step(export_tbls):
    """Yield `run(table, step)`, which runs `step` under its own export.

    `run` returns the result of `step`, the restrictions it logged for
    `table`, and the rows an export would take from `table` for them. Build a
    query before `run` to keep it out of the log.
    """
    ExportSelection, _ = export_tbls
    paper_key = {"paper_id": "restrict_logging"}

    def run(table, step):
        table._export_cache.clear()  # a reused export_id finds stale entries
        ExportSelection.start_export(**paper_key, analysis_id="one_step")
        try:
            result = step()
        finally:
            ExportSelection.stop_export()
        logged = list(
            (
                ExportSelection * ExportSelection.Table
                & paper_key
                & {"table_name": table.full_table_name}
            ).fetch("restriction")
        )
        exported = table & ExportSelection._condense_restrictions(
            table.full_table_name, logged
        )
        return result, logged, exported

    yield run

    # Delete whatever `teardown` says: other tests read the highest export_id
    (ExportSelection & paper_key).super_delete(warn=False, safemode=False)
    type(ExportSelection)._export_cache.clear()  # shared by all tables


# The two TrodesPosV1 rows share an interval and differ in params
POS_0 = {"interval_list_name": "pos 0 valid times"}
ONE_PARAMS = {"trodes_pos_params_name": "single_led"}
BY_PARAMS = "trodes_pos_params_name DESC"  # a non-key order


def _keys(query):
    return sorted(query.fetch("KEY"), key=str)


def test_export_restrict_true_keeps_existing_restriction(
    custom_analysis_file, log_one_step
):
    """A no-op restriction must not log a whole table after a narrower one.

    Uses a table outside the shared schemas, where a whole-table restriction
    is logged as written.
    """
    from spyglass.utils.dj_helper_fn import is_trivially_true

    _, downstream, file_name = custom_analysis_file
    restricted = downstream & {"analysis_file_name": file_name}

    _, logged, _ = log_one_step(downstream, lambda: restricted & True)

    assert len(logged) == 1, "Expected one log entry for the no-op restriction"
    assert file_name in logged[0], "Log entry lost the carried restriction"
    assert not is_trivially_true(
        logged[0]
    ), "No-op restriction logged the whole table"


@pytest.mark.parametrize(
    "carried, added",
    [(ONE_PARAMS, POS_0), (POS_0, ONE_PARAMS)],
    ids=["narrow_then_wide", "wide_then_narrow"],
)
def test_export_restrict_logs_both_restrictions(
    trodes_pos_v1, log_one_step, carried, added
):
    """A second restriction is logged AND-ed with the one already carried."""
    restricted = trodes_pos_v1 & carried
    expected = _keys(trodes_pos_v1 & ONE_PARAMS)
    assert (
        len(expected) == 1 and len(trodes_pos_v1 & POS_0) == 2
    ), "Fixture rows changed"

    result, logged, exported = log_one_step(
        trodes_pos_v1, lambda: restricted & added
    )

    assert len(logged) == 1, "Expected one log entry for the second restriction"
    assert (
        _keys(exported) == _keys(result) == expected
    ), "Export did not AND the two restrictions"


def test_export_restrict_logs_percent_once(trodes_pos_v1, log_one_step):
    """A `%` in the restriction a table carries is logged doubled once."""
    restricted = trodes_pos_v1 & "trodes_pos_params_name LIKE 'single%'"

    _, logged, _ = log_one_step(trodes_pos_v1, lambda: restricted & POS_0)

    assert len(logged) == 1, "Expected one log entry for the second restriction"
    assert (
        logged[0].count("%") == 2
    ), "`%` in the carried restriction was doubled again"


@pytest.mark.parametrize("empty", ["False", "empty_list", "empty_query"])
def test_export_restrict_empty_selects_and_logs_nothing(
    trodes_pos_v1, common, log_one_step, empty
):
    """Restricting to nothing gives no rows and logs nothing."""
    restricted = trodes_pos_v1 & POS_0
    restriction = {
        "False": False,
        "empty_list": [],
        "empty_query": common.IntervalList & "interval_list_name = 'none'",
    }[empty]

    result, logged, _ = log_one_step(
        trodes_pos_v1, lambda: restricted & restriction
    )

    assert len(result) == 0, "Empty restriction returned rows during export"
    assert logged == [], "Empty restriction was logged"


def test_export_fetch_of_table_restricted_to_nothing_logs_nothing(
    trodes_pos_v1, log_one_step
):
    """Fetching from a table restricted by an empty list logs nothing."""
    no_rows = trodes_pos_v1 & []

    fetched, logged, _ = log_one_step(
        trodes_pos_v1, lambda: no_rows.fetch("KEY")
    )

    assert fetched == [], "Fetched rows from a table restricted to nothing"
    assert logged == [], "Fetch from a table restricted to nothing was logged"


@pytest.mark.parametrize(
    "kind",
    ["generator", "DataFrame", "generator_in_list", "generator_in_AndList"],
)
def test_export_restrict_by_collection_of_keys(
    trodes_pos_v1, log_one_step, kind
):
    """Keys in a generator or DataFrame select and log the same rows."""
    import datajoint as dj
    import pandas as pd

    keys = (trodes_pos_v1 & ONE_PARAMS).fetch("KEY")
    assert len(keys) == 1, "Fixture rows changed"
    restriction = {
        "generator": (key for key in keys),
        "DataFrame": pd.DataFrame(keys),
        "generator_in_list": [(key for key in keys)],
        "generator_in_AndList": dj.AndList([(key for key in keys)]),
    }[kind]

    result, _, exported = log_one_step(
        trodes_pos_v1, lambda: trodes_pos_v1 & restriction
    )

    assert (
        _keys(result) == keys
    ), "Restriction returned different rows during export"
    assert _keys(exported) == keys, "Export does not match the restricted rows"


def test_export_restrict_by_array_of_keys(trodes_pos_v1, log_one_step):
    """An array of several keys selects and logs the rows with those keys."""
    keys = (trodes_pos_v1 & POS_0).proj().fetch()
    assert len(keys) == 2, "Fixture rows changed"

    result, _, exported = log_one_step(
        trodes_pos_v1, lambda: trodes_pos_v1 & keys
    )

    expected = _keys(trodes_pos_v1 & POS_0)
    assert (
        _keys(result) == expected
    ), "Restriction returned different rows during export"
    assert (
        _keys(exported) == expected
    ), "Export does not match the restricted rows"


def test_export_restrict_minus_generator_logs_remaining_rows(
    trodes_pos_v1, log_one_step
):
    """`table - generator` logs the rows left, not the rows it started from."""
    restricted = trodes_pos_v1 & POS_0
    keys = (restricted & ONE_PARAMS).fetch("KEY")
    assert len(keys) == 1 and len(restricted) == 2, "Fixture rows changed"

    result, _, exported = log_one_step(
        trodes_pos_v1, lambda: restricted - (key for key in keys)
    )

    assert len(result) == 1, "Restriction returned different rows during export"
    assert _keys(exported) == _keys(
        result
    ), "Export does not match the remaining rows"


def test_export_restrict_after_rename_matches_datajoint(
    trodes_pos_v1, log_one_step
):
    """Restricting a renamed projection returns and logs DataJoint's rows.

    The carried restriction names an attribute the projection renamed, so
    it cannot be applied to the renamed query.
    """
    renamed = (trodes_pos_v1 & ONE_PARAMS).proj(params="trodes_pos_params_name")
    expected = _keys(renamed & POS_0)
    assert len(expected) == 1, "Fixture rows changed"

    result, _, exported = log_one_step(trodes_pos_v1, lambda: renamed & POS_0)

    assert (
        _keys(result) == expected
    ), "Restriction returned different rows during export"
    assert _keys(exported) == _keys(
        trodes_pos_v1 & ONE_PARAMS
    ), "Export does not match the restricted rows"


@pytest.mark.parametrize(
    "limits",
    [
        {"limit": 1},
        {"limit": 1, "order_by": "KEY DESC"},
        {"limit": 1, "offset": 1},
        {"offset": 1},
    ],
    ids=["limit", "order_by", "offset", "offset_only"],
)
def test_export_fetch_with_limit_logs_fetched_rows(
    trodes_pos_v1, log_one_step, limits
):
    """A fetch with a row limit exports the rows it returned, not all rows."""
    restricted = trodes_pos_v1 & POS_0
    assert len(restricted) == 2, "Fixture rows changed"

    fetched, _, exported = log_one_step(
        trodes_pos_v1, lambda: restricted.fetch("KEY", **limits)
    )

    assert len(fetched) == 1, "Limit did not apply to the fetch"
    assert _keys(exported) == fetched, "Export does not match the fetched rows"


@pytest.mark.parametrize(
    "limited",
    ["fetch", "fetch_then_key", "top", "top_of_whole_table", "top_then_query"],
)
def test_export_limit_without_key_order_logs_all_candidates(
    trodes_pos_v1, common, log_one_step, limited
):
    """A limit ordered by a non-key attribute exports every row it chose from.

    Rows that tie in such an order can come back differently from a second
    query, so the log cannot read the limited rows again.
    """
    import datajoint as dj

    restricted = trodes_pos_v1 & POS_0
    top = dj.Top(limit=1, order_by=BY_PARAMS)
    top_row, top_of_all = restricted & top, trodes_pos_v1 & top
    intervals = common.IntervalList & POS_0
    step = {
        "fetch": lambda: restricted.fetch("KEY", limit=1, order_by=BY_PARAMS),
        "fetch_then_key": lambda: restricted.fetch(
            "KEY", limit=1, order_by=[BY_PARAMS, "KEY"]
        ),
        "top": lambda: top_row.fetch("KEY"),
        "top_of_whole_table": lambda: top_of_all.fetch("KEY"),
        "top_then_query": lambda: (top_of_all & intervals).fetch("KEY"),
    }[limited]
    assert len(trodes_pos_v1) == 2, "Fixture rows changed"

    fetched, _, exported = log_one_step(trodes_pos_v1, step)

    assert len(fetched) == 1, "Limit did not apply to the fetch"
    assert _keys(exported) == _keys(
        restricted
    ), "Export left out rows the limit chose from"


@pytest.mark.parametrize(
    "limited",
    ["fetch", "fetch_of_query", "fetch_of_query_with_top", "top_then_query"],
)
def test_export_limit_without_key_order_keeps_restriction(
    trodes_pos_v1, common, log_one_step, limited
):
    """A limit ordered by a non-key attribute exports no row outside the
    restriction it chose from."""
    import datajoint as dj

    restricted = trodes_pos_v1 & ONE_PARAMS
    top_row = restricted & dj.Top(limit=1, order_by=BY_PARAMS)
    intervals = common.IntervalList & POS_0
    by_query = restricted & intervals
    top_two = by_query & dj.Top(limit=2)
    step = {
        "fetch": lambda: restricted.fetch("KEY", limit=1, order_by=BY_PARAMS),
        "fetch_of_query": lambda: by_query.fetch(
            "KEY", limit=1, order_by=BY_PARAMS
        ),
        "fetch_of_query_with_top": lambda: top_two.fetch(
            "KEY", limit=1, order_by=BY_PARAMS
        ),
        "top_then_query": lambda: (top_row & intervals).fetch("KEY"),
    }[limited]
    assert len(restricted) == 1 < len(trodes_pos_v1), "Fixture rows changed"

    fetched, _, exported = log_one_step(trodes_pos_v1, step)

    assert fetched == _keys(restricted), "Limit changed the fetched row"
    assert _keys(exported) == _keys(
        restricted
    ), "Export holds rows outside the restriction"


def test_export_fetch_limit_on_table_with_top_logs_fetched_row(
    trodes_pos_v1, log_one_step
):
    """A fetch limit on a table that carries a `dj.Top` logs the row fetched."""
    import datajoint as dj

    top_two = (trodes_pos_v1 & POS_0) & dj.Top(limit=2)

    fetched, _, exported = log_one_step(
        trodes_pos_v1, lambda: top_two.fetch("KEY", limit=1, offset=1)
    )

    assert (
        fetched == _keys(trodes_pos_v1 & POS_0)[1:]
    ), "Fetch limit did not apply after the Top"
    assert _keys(exported) == fetched, "Export does not match the fetched row"


def test_export_stacked_whole_table_restrictions_log_keys(
    trodes_pos_v1, log_one_step
):
    """Two always-true restrictions on a shared table are logged as keys."""
    whole_table = trodes_pos_v1 & "True"

    _, logged, exported = log_one_step(
        trodes_pos_v1, lambda: whole_table & "TRUE"
    )

    assert logged and all(
        "trodes_pos_params_name" in r for r in logged
    ), "Whole-table restriction was not logged as keys"
    assert _keys(exported) == _keys(
        trodes_pos_v1
    ), "Export does not hold every row"


@pytest.mark.parametrize("limited", ["fetch", "top"])
def test_export_limit_past_last_row_logs_nothing(
    trodes_pos_v1, log_one_step, limited
):
    """A row limit that starts past the last row gives no rows and no log."""
    import datajoint as dj

    restricted = trodes_pos_v1 & POS_0
    past_end = restricted & dj.Top(limit=1, offset=5)
    step = {
        "fetch": lambda: restricted.fetch("KEY", limit=1, offset=5),
        "top": lambda: past_end.fetch("KEY"),
    }[limited]

    fetched, logged, _ = log_one_step(trodes_pos_v1, step)

    assert fetched == [], "Limit past the last row returned rows"
    assert logged == [], "Limit past the last row was logged"


def test_export_limited_fetch_does_not_warn_of_whole_table(
    trodes_pos_v1, log_one_step, caplog
):
    """A limited fetch of a whole table does not warn of a whole-table log."""
    fetched, _, exported = log_one_step(
        trodes_pos_v1, lambda: trodes_pos_v1.fetch("KEY", limit=1)
    )

    assert _keys(exported) == fetched, "Export does not match the fetched rows"
    assert (
        "Unrestricted fetch" not in caplog.text
    ), "Limited fetch warned of a whole-table fetch"


@pytest.mark.parametrize("limited", ["fetch", "top", "top_without_limit"])
def test_export_limit_keeping_whole_table_warns(
    trodes_pos_v1, log_one_step, caplog, limited
):
    """A row limit that cuts no rows of a whole table warns as no limit does."""
    import datajoint as dj

    n_rows = len(trodes_pos_v1)
    top_all = trodes_pos_v1 & dj.Top(limit=n_rows)
    top_none = trodes_pos_v1 & dj.Top(limit=None)
    step = {
        "fetch": lambda: trodes_pos_v1.fetch("KEY", limit=n_rows + 1),
        "top": lambda: top_all.fetch("KEY"),
        "top_without_limit": lambda: top_none.fetch("KEY"),
    }[limited]

    with caplog.at_level("WARNING", logger="spyglass"):
        _, _, exported = log_one_step(trodes_pos_v1, step)

    assert _keys(exported) == _keys(
        trodes_pos_v1
    ), "Export does not hold every row"
    assert (
        "Unrestricted fetch" in caplog.text
    ), "Whole-table fetch with a limit did not warn"


def test_export_restrict_by_query_logs_only_restricted_table(
    trodes_pos_v1, common, log_one_step
):
    """Restricting by a query does not fetch or log the query's own table."""
    intervals = common.IntervalList & POS_0
    expected = _keys(trodes_pos_v1 & intervals)
    assert len(expected) == 2, "Fixture rows changed"

    result, logged, _ = log_one_step(
        common.IntervalList, lambda: trodes_pos_v1 & intervals
    )

    assert (
        _keys(result) == expected
    ), "Restriction returned different rows during export"
    assert logged == [], "The table of the restricting query was logged"


@pytest.mark.parametrize("step", ["fetch", "restrict", "restrict_other_row"])
def test_export_table_with_top_logs_selected_rows(
    trodes_pos_v1, log_one_step, step
):
    """A table that carries a `dj.Top` exports only the rows the Top keeps."""
    import datajoint as dj

    restricted = trodes_pos_v1 & POS_0
    top_row = restricted & dj.Top(limit=1)
    kept = _keys(top_row)
    assert (
        kept == _keys(restricted & ONE_PARAMS) and len(restricted) == 2
    ), "Fixture rows changed"

    both_rows = "trodes_pos_params_name LIKE 'single%'"
    other_row = "trodes_pos_params_name != 'single_led'"
    run_step, expected = {
        "fetch": (lambda: top_row.fetch("KEY"), kept),
        "restrict": (lambda: (top_row & both_rows).fetch("KEY"), kept),
        "restrict_other_row": (lambda: (top_row & other_row).fetch("KEY"), []),
    }[step]
    result, _, exported = log_one_step(trodes_pos_v1, run_step)

    assert (
        result == expected
    ), "Table with a Top returned different rows during export"
    assert (
        _keys(exported) == expected
    ), "Export does not match the rows the Top keeps"


@pytest.mark.parametrize(
    "case", ["key_order", "other_order", "other_order_whole_table", "on_a_top"]
)
def test_export_restrict_by_top_logs_as_a_carried_top(
    trodes_pos_v1, log_one_step, case
):
    """Restricting by a `dj.Top` during an export logs as a carried Top does.

    A Top in key order logs the rows it keeps. Any other order logs every
    row the Top chose from.
    """
    import datajoint as dj

    restricted = trodes_pos_v1 & POS_0
    by_params = dj.Top(limit=1, order_by=BY_PARAMS)
    top_two = restricted & dj.Top(limit=2)
    assert len(trodes_pos_v1) == len(restricted) == 2, "Fixture rows changed"

    step, exports_all = {
        "key_order": (lambda: restricted & dj.Top(limit=1), False),
        "other_order": (lambda: restricted & by_params, True),
        "other_order_whole_table": (lambda: trodes_pos_v1 & by_params, True),
        "on_a_top": (lambda: top_two & dj.Top(limit=1, offset=1), False),
    }[case]
    result, _, exported = log_one_step(trodes_pos_v1, step)

    assert len(result) == 1, "Top did not apply during export"
    expected = _keys(restricted) if exports_all else _keys(result)
    assert _keys(exported) == expected, "Export does not match the Top"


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
