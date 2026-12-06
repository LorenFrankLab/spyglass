"""Tests for ``_Merge.fetch_nwb`` across multiple merge source types.

Uses a hermetic two-source merge table with two rows per source, all on one
NWB file. The contract:

- A restriction selects the same rows whether it names master columns, source
  attributes, or both, and whatever its form (dict, list, string, query).
- Each returned file is paired with its own ``merge_id``.
- ``multi_source=False`` (default) raises on a restriction spanning >1 source.
"""

import logging
import sys
from inspect import isfunction

import datajoint as dj
import pandas as pd
import pytest
from datajoint.errors import DataJointError

pytestmark = [pytest.mark.slow, pytest.mark.integration]


@pytest.fixture(scope="module")
def two_source_merge(dj_conn, mini_dict):
    """A hermetic ``_Merge`` table with two Nwbfile-backed sources.

    ``LeafA`` holds rows 0 and 1 (``tag`` "x" and "y"), ``LeafB`` rows 0 and
    1. Every row has ``block`` 0 in its primary key and points at the sample
    raw NWB file, so neither a shared key attribute nor the file tells rows
    apart. ``Consumer`` holds the merge id of ``a0``, and ``Downstream`` the
    key of ``LeafA`` row 1, each as secondary attributes. Yields the classes, the file name, and the merge ids as
    ``a0``, ``a1``, ``b0`` and ``b1``.
    """
    from spyglass.common import Nwbfile
    from spyglass.utils import SpyglassMixin, _Merge

    nwb_file_name = mini_dict["nwb_file_name"]

    class LeafA(SpyglassMixin, dj.Manual):
        definition = """
        block: int
        leaf_a_id: int
        ---
        -> Nwbfile
        tag: varchar(8)
        """
        _nwb_table = Nwbfile

    class LeafB(SpyglassMixin, dj.Manual):
        definition = """
        block: int
        leaf_b_id: int
        ---
        -> Nwbfile
        """
        _nwb_table = Nwbfile

    class TwoSourceMerge(_Merge, SpyglassMixin):
        definition = """
        merge_id: uuid
        ---
        source: varchar(32)
        """

        class LeafA(SpyglassMixin, dj.Part):  # noqa: F811
            definition = """
            -> master
            ---
            -> LeafA
            """

        class LeafB(SpyglassMixin, dj.Part):  # noqa: F811
            definition = """
            -> master
            ---
            -> LeafB
            """

    class Consumer(SpyglassMixin, dj.Manual):
        definition = """
        consumer_id: int
        ---
        -> TwoSourceMerge
        """

    class Downstream(SpyglassMixin, dj.Manual):
        definition = """
        downstream_id: int
        ---
        -> LeafA
        """

    context = {
        "Downstream": Downstream,
        "Nwbfile": Nwbfile,
        "LeafA": LeafA,
        "LeafB": LeafB,
        "TwoSourceMerge": TwoSourceMerge,
        "Consumer": Consumer,
    }
    schema = dj.Schema(
        "test_merge_boundary", context=context, connection=dj_conn
    )
    for table in (LeafA, LeafB, TwoSourceMerge, Consumer, Downstream):
        schema(table)

    # ``source_class_dict`` looks up parents on the module, so expose them.
    _mod = sys.modules[__name__]
    _mod.LeafA = LeafA
    _mod.LeafB = LeafB

    rows_a = [
        {"block": 0, "leaf_a_id": i, "nwb_file_name": nwb_file_name}
        for i in range(2)
    ]
    rows_b = [
        {"block": 0, "leaf_b_id": i, "nwb_file_name": nwb_file_name}
        for i in range(2)
    ]
    LeafA().insert([{**row, "tag": "xy"[row["leaf_a_id"]]} for row in rows_a])
    LeafB().insert(rows_b)
    TwoSourceMerge().insert(rows_a, part_name="LeafA")
    TwoSourceMerge().insert(rows_b, part_name="LeafB")

    merge_ids = {
        f"{letter}{i}": (part & {f"leaf_{letter}_id": i}).fetch1("merge_id")
        for letter, part in (
            ("a", TwoSourceMerge.LeafA),
            ("b", TwoSourceMerge.LeafB),
        )
        for i in range(2)
    }

    Consumer().insert1({"consumer_id": 0, "merge_id": merge_ids["a0"]})
    Downstream().insert1({"downstream_id": 0, "block": 0, "leaf_a_id": 1})

    yield {
        "Merge": TwoSourceMerge,
        "LeafA": LeafA,
        "Consumer": Consumer,
        "Downstream": Downstream,
        "Nwbfile": Nwbfile,
        "nwb_file_name": nwb_file_name,
        **merge_ids,
    }

    prev = dj.logger.level
    dj.logger.setLevel("ERROR")
    schema.drop(force=True)
    dj.logger.setLevel(prev)
    del _mod.LeafA, _mod.LeafB


def _row_name(file: dict) -> str:
    """Name a fetched row like its merge id in the fixture: a0, a1, b0, b1."""
    if "leaf_a_id" in file:
        return f"a{file['leaf_a_id']}"
    return f"b{file['leaf_b_id']}"


def _fetched(t: dict, table, restriction=None, **kwargs) -> list:
    """Sorted names of the rows ``fetch_nwb`` returns.

    Also checks that each file is paired with the merge id of its own row.
    """
    files, merge_ids = table.fetch_nwb(
        restriction, return_merge_ids=True, **kwargs
    )
    names = [_row_name(file) for file in files]
    assert merge_ids == [t[name] for name in names]
    return sorted(names)


# Each case: the fetch_nwb argument, or a function that builds it from the
# fixture, then the rows wanted
ARGUMENT_SELECTIONS = {
    "nothing": (None, ["a0", "a1", "b0", "b1"]),
    "empty list of keys": ([], []),
    "source, string": ('source = "LeafA"', ["a0", "a1"]),
    "parent key, dict": ({"leaf_a_id": 0}, ["a0"]),
    "parent key, string": ("leaf_a_id = 0", ["a0"]),
    "parent key, string, no row": ("leaf_a_id = 999999", []),
    "parent key, string with IN": ("leaf_a_id IN (0)", ["a0"]),
    "parent keys of two sources in one dict": (
        {"leaf_a_id": 0, "leaf_b_id": 0},
        [],
    ),
    "shared key attribute, no row": ({"block": 1}, []),
    "shared parent secondary, string, no row": (
        'nwb_file_name = "absent.nwb"',
        [],
    ),
    "string with LIKE": ('tag LIKE "x%"', ["a0"]),
    "string with REGEXP": ('tag REGEXP "^x"', ["a0"]),
    "parent secondary of one source, dict": ({"tag": "x"}, ["a0"]),
    "parent secondary of one source, string": ('tag = "x"', ["a0"]),
    "parent secondary of both sources, dict": (
        lambda t: {"nwb_file_name": t["nwb_file_name"]},
        ["a0", "a1", "b0", "b1"],
    ),
    "parent secondary of both sources, string": (
        lambda t: f'nwb_file_name = "{t["nwb_file_name"]}"',
        ["a0", "a1", "b0", "b1"],
    ),
    "merge id and parent key": (
        lambda t: {"merge_id": t["a0"], "leaf_a_id": 0},
        ["a0"],
    ),
    "merge id of one source, source of the other": (
        lambda t: {"merge_id": t["a0"], "source": "LeafB"},
        [],
    ),
    "source and shared parent secondary": (
        lambda t: {"source": "LeafA", "nwb_file_name": t["nwb_file_name"]},
        ["a0", "a1"],
    ),
    "OR of one key per source": (
        [{"leaf_a_id": 0}, {"leaf_b_id": 1}],
        ["a0", "b1"],
    ),
    "OR of a merge id and a parent key": (
        lambda t: [{"merge_id": t["a0"]}, {"leaf_b_id": 1}],
        ["a0", "b1"],
    ),
    "AND that matches": (
        dj.AndList([{"leaf_a_id": 0}, {"tag": "x"}]),
        ["a0"],
    ),
    "AND that matches no row": (
        dj.AndList([{"leaf_a_id": 0}, 'tag = "y"']),
        [],
    ),
    "NOT a parent key": (dj.Not({"leaf_a_id": 0}), ["a1", "b0", "b1"]),
    "NOT a source": (dj.Not({"source": "LeafA"}), ["b0", "b1"]),
    "NOT a merge id": (
        lambda t: dj.Not({"merge_id": t["a0"]}),
        ["a1", "b0", "b1"],
    ),
    "NOT an AND": (
        dj.Not(dj.AndList([{"leaf_a_id": 0}, {"tag": "x"}])),
        ["a1", "b0", "b1"],
    ),
    "fetched rows of a source table": (
        lambda t: (t["LeafA"] & {"leaf_a_id": 0}).fetch(),
        ["a0"],
    ),
    "dataframe of keys": (pd.DataFrame([{"leaf_a_id": 0}]), ["a0"]),
    "NOT a dict with two keys": (
        dj.Not({"leaf_a_id": 0, "tag": "y"}),
        ["a0", "a1", "b0", "b1"],
    ),
    "dataframe with the keys in its index": (
        lambda t: (t["LeafA"] & {"leaf_a_id": 0}).proj().fetch(format="frame"),
        ["a0"],
    ),
    "table with the merge id as a secondary attribute": (
        lambda t: t["Consumer"],
        ["a0"],
    ),
    "source table restricted by a downstream table": (
        lambda t: t["LeafA"] & t["Downstream"],
        ["a1"],
    ),
    "NOT a source table": (
        lambda t: dj.Not(t["LeafA"] & {"leaf_a_id": 0}),
        ["a1", "b0", "b1"],
    ),
    "upstream table": (
        lambda t: t["Nwbfile"] & {"nwb_file_name": t["nwb_file_name"]},
        ["a0", "a1", "b0", "b1"],
    ),
    "source table": (lambda t: t["LeafA"] & {"leaf_a_id": 0}, ["a0"]),
    "source table with no rows": (
        lambda t: t["LeafA"] & {"leaf_a_id": 999999},
        [],
    ),
    "projected merge table": (
        lambda t: (t["Merge"] & {"merge_id": t["a0"]}).proj(),
        ["a0"],
    ),
}


@pytest.mark.parametrize("case", ARGUMENT_SELECTIONS)
def test_fetch_nwb_argument_selects_rows(two_source_merge, case):
    """A restriction selects its own rows, each paired with its merge id."""
    t = two_source_merge
    restriction, expected = ARGUMENT_SELECTIONS[case]
    if isfunction(restriction):
        restriction = restriction(t)
    fetched = _fetched(t, t["Merge"](), restriction, multi_source=True)
    assert fetched == expected


# Each case: how the table is restricted, the fetch_nwb argument, rows wanted
TABLE_SELECTIONS = {
    "merge ids of two sources": (
        lambda t: t["Merge"] & [{"merge_id": t["a0"]}, {"merge_id": t["b0"]}],
        None,
        ["a0", "b0"],
    ),
    "source by &": (
        lambda t: t["Merge"] & {"source": "LeafA"},
        None,
        ["a0", "a1"],
    ),
    "source by -": (
        lambda t: t["Merge"] - {"source": "LeafA"},
        None,
        ["b0", "b1"],
    ),
    "merge id, and a parent key of another row": (
        lambda t: t["Merge"] & {"merge_id": t["a0"]},
        {"leaf_a_id": 1},
        [],
    ),
    "merge id, and its own source": (
        lambda t: t["Merge"] & {"merge_id": t["a0"]},
        {"source": "LeafA"},
        ["a0"],
    ),
    "merge id, and a parent key of the other source": (
        lambda t: t["Merge"] & {"merge_id": t["a0"]},
        {"leaf_b_id": 1},
        [],
    ),
}


@pytest.mark.parametrize("case", TABLE_SELECTIONS)
def test_fetch_nwb_applies_table_restriction(two_source_merge, case):
    """The table's own restriction applies together with the argument."""
    t = two_source_merge
    table, restriction, expected = TABLE_SELECTIONS[case]
    fetched = _fetched(t, table(t), restriction, multi_source=True)
    assert fetched == expected


def test_fetch_nwb_applies_top(two_source_merge):
    """A ``dj.Top`` on the table limits the files, as it limits the rows."""
    t = two_source_merge
    table = t["Merge"] & {"source": "LeafA"} & dj.Top(1, "merge_id")
    _, merge_ids = table.fetch_nwb(return_merge_ids=True)
    assert merge_ids == [min(t["a0"], t["a1"])]


@pytest.mark.parametrize("restriction", [dj.Top(1, "merge_id"), 5])
def test_fetch_nwb_unreadable_restriction_raises(two_source_merge, restriction):
    """A restriction type the routing cannot read raises, not matches all."""
    with pytest.raises(TypeError, match="Unsupported restriction type"):
        two_source_merge["Merge"]().fetch_nwb(restriction, multi_source=True)


def test_fetch_nwb_source_without_class_raises(two_source_merge, monkeypatch):
    """Rows of a source whose table class is not importable raise."""
    t = two_source_merge
    monkeypatch.delattr(sys.modules[__name__], "LeafB")
    with pytest.raises(ValueError, match="No source class found for LeafB"):
        t["Merge"]().fetch_nwb(multi_source=True)
    # Also for an attribute held by the table whose class is missing
    with pytest.raises(ValueError, match="No source class found for LeafB"):
        t["Merge"]().fetch_nwb(
            {"nwb_file_name": t["nwb_file_name"]}, multi_source=True
        )
    assert _fetched(t, t["Merge"](), {"leaf_a_id": 0}) == ["a0"]


def test_fetch_nwb_table_keyed_by_other_attributes_raises(two_source_merge):
    """A table is read as its primary keys, so a key no source has raises."""
    t = two_source_merge
    with pytest.raises(ValueError, match=r"\['downstream_id'\]"):
        t["Merge"]().fetch_nwb(t["Downstream"], multi_source=True)


def test_fetch_nwb_multi_source_raises_without_opt_in(two_source_merge):
    """A restriction spanning multiple sources requires explicit opt-in."""
    t = two_source_merge
    restriction = [{"merge_id": t["a0"]}, {"merge_id": t["b0"]}]
    with pytest.raises(ValueError, match="spans 2 sources"):
        (t["Merge"] & restriction).fetch_nwb()


def test_fetch_nwb_single_source_needs_no_opt_in(two_source_merge):
    """A restriction that resolves to one source works by default."""
    t = two_source_merge
    assert _fetched(t, t["Merge"](), {"leaf_a_id": 0}) == ["a0"]
    assert _fetched(t, t["Merge"] & {"merge_id": t["b1"]}) == ["b1"]


@pytest.mark.parametrize(
    "restriction",
    [
        {"not_a_real_column": 0},
        {"leaf_a_id": 0, "not_a_real_column": 0},
        [{"leaf_a_id": 0}, {"not_a_real_column": 0}],
        dj.Not({"not_a_real_column": 0}),
    ],
)
def test_fetch_nwb_unknown_dict_key_raises(two_source_merge, restriction):
    """A dict key no source has raises and is named in the error.

    A typo must not read as an empty result.
    """
    with pytest.raises(ValueError, match=r"\['not_a_real_column'\]"):
        two_source_merge["Merge"]().fetch_nwb(restriction, multi_source=True)


def test_fetch_nwb_unknown_string_column_raises(two_source_merge):
    """A string that names no known attribute goes to the database as is."""
    with pytest.raises(DataJointError):
        two_source_merge["Merge"]().fetch_nwb("not_a_real_column = 0")


def _warnings(caplog) -> list:
    return [
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    ]


def test_fetch_nwb_warns_of_source_that_lacks_attribute(
    two_source_merge, caplog
):
    """A source with candidate rows that lacks a named attribute is named."""
    t = two_source_merge
    with caplog.at_level(logging.WARNING, logger="spyglass"):
        assert _fetched(t, t["Merge"](), {"tag": "x"}) == ["a0"]
    assert any(
        "source LeafB" in message and "['tag']" in message
        for message in _warnings(caplog)
    )


@pytest.mark.parametrize(
    "table, restriction",
    [
        (lambda t: t["Merge"] & {"merge_id": t["a0"]}, {"tag": "x"}),
        (lambda t: t["Merge"](), lambda t: {"merge_id": t["a0"], "tag": "x"}),
        (lambda t: t["Merge"](), {"source": "LeafA", "tag": "x"}),
        (
            lambda t: t["Merge"](),
            lambda t: {"nwb_file_name": t["nwb_file_name"]},
        ),
        (lambda t: t["Merge"](), lambda t: {"merge_id": t["b0"]}),
    ],
    ids=["table merge id", "merge id", "source", "shared attribute", "none"],
)
def test_fetch_nwb_no_warning_without_a_skipped_source(
    two_source_merge, caplog, table, restriction
):
    """No warning when every source with candidate rows has the attributes.

    This covers a restriction with no source attribute, which must also not
    report that it had no effect on the master.
    """
    t = two_source_merge
    if isfunction(restriction):
        restriction = restriction(t)
    with caplog.at_level(logging.WARNING, logger="spyglass"):
        table(t).fetch_nwb(restriction, multi_source=True)
    assert _warnings(caplog) == []


def test_close_nwb_does_not_repeat_the_warning(two_source_merge, caplog):
    """``close_nwb`` resolves the fetch's rows without warning again."""
    t = two_source_merge
    with caplog.at_level(logging.WARNING, logger="spyglass"):
        t["Merge"]().close_nwb({"tag": "x"})
    assert _warnings(caplog) == []


def test_fetch_nwb_export_logs_only_fetched_rows(two_source_merge):
    """During an export, a fetch logs the rows it returned, no others.

    This holds for the merge master and for the source table, also when the
    whole source table is part of the restriction.
    """
    from spyglass.common.common_usage import ExportSelection

    t = two_source_merge
    paper = {"paper_id": "merge_boundary"}
    restrictions = {
        "dict": {"leaf_a_id": 0},
        "source table and dict": dj.AndList([t["LeafA"], {"leaf_a_id": 0}]),
    }
    no_match = {"analysis_id": "no match"}

    try:
        # Every export is logged before any is deleted: a deleted export's
        # id is given to the next one, which then looks logged already.
        for analysis_id, restriction in restrictions.items():
            ExportSelection().start_export(**paper, analysis_id=analysis_id)
            try:
                t["Merge"]().fetch_nwb(restriction)
            finally:
                ExportSelection().stop_export()

        ExportSelection().start_export(**paper, **no_match)
        try:
            assert t["Merge"]().fetch_nwb("leaf_a_id = 999999") == []
        finally:
            ExportSelection().stop_export()
        assert not (
            ExportSelection.Table
            & (ExportSelection & paper & no_match)
            & {"table_name": t["Merge"].full_table_name}
        ), "a fetch of no rows logged the merge master"

        for analysis_id in restrictions:
            export = ExportSelection & paper & {"analysis_id": analysis_id}
            for table, attr, expected in (
                (t["Merge"], "merge_id", t["a0"]),
                (t["LeafA"], "leaf_a_id", 0),
            ):
                logged = (
                    ExportSelection.Table
                    & export
                    & {"table_name": table.full_table_name}
                ).fetch("restriction")
                assert len(
                    logged
                ), f"{analysis_id}: {table.__name__} not logged"
                assert list((table & list(logged)).fetch(attr)) == [expected]
    finally:
        (ExportSelection & paper).super_delete(warn=False, safemode=False)
