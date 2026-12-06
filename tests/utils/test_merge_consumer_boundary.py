"""Tests for ``_Merge.fetch_nwb`` across multiple merge source types.

Uses a hermetic two-source merge table with two rows per source, all on one
NWB file. The contract:

- A restriction selects the same rows whether it names master columns, source
  attributes, or both, and whatever its form (dict, list, string, query).
- Each returned file is paired with its own ``merge_id``.
- ``multi_source=False`` (default) raises on a restriction spanning >1 source.
"""

from __future__ import annotations

import sys

import datajoint as dj
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.integration]


@pytest.fixture(scope="module")
def two_source_merge(dj_conn, mini_dict):
    """A hermetic ``_Merge`` table with two Nwbfile-backed sources.

    ``LeafA`` holds rows 0 and 1 (``tag`` "x" and "y"), ``LeafB`` rows 0 and
    1. Every row points at the sample raw NWB file, so a lookup by file alone
    cannot tell them apart. Yields the classes, the file name, and the merge
    ids as ``a0``, ``a1``, ``b0`` and ``b1``.
    """
    from spyglass.common import Nwbfile
    from spyglass.utils import SpyglassMixin, _Merge

    nwb_file_name = mini_dict["nwb_file_name"]

    class LeafA(SpyglassMixin, dj.Manual):
        definition = """
        leaf_a_id: int
        ---
        -> Nwbfile
        tag: varchar(8)
        """
        _nwb_table = Nwbfile

    class LeafB(SpyglassMixin, dj.Manual):
        definition = """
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

    context = {
        "Nwbfile": Nwbfile,
        "LeafA": LeafA,
        "LeafB": LeafB,
        "TwoSourceMerge": TwoSourceMerge,
    }
    # Schema name must not contain the master's table_name:
    # ``_merge_restrict_parents`` excludes parents by substring match.
    schema = dj.Schema(
        "test_merge_boundary", context=context, connection=dj_conn
    )
    for table in (LeafA, LeafB, TwoSourceMerge):
        schema(table)

    # ``source_class_dict`` looks up parents on the module, so expose them.
    _mod = sys.modules[__name__]
    _mod.LeafA = LeafA
    _mod.LeafB = LeafB

    rows_a = [
        {"leaf_a_id": i, "nwb_file_name": nwb_file_name} for i in range(2)
    ]
    rows_b = [
        {"leaf_b_id": i, "nwb_file_name": nwb_file_name} for i in range(2)
    ]
    LeafA().insert([{**row, "tag": "xy"[row["leaf_a_id"]]} for row in rows_a])
    LeafB().insert(rows_b)
    TwoSourceMerge().insert(rows_a, part_name="LeafA")
    TwoSourceMerge().insert(rows_b, part_name="LeafB")

    merge_ids = {
        f"a{i}": (TwoSourceMerge.LeafA & {"leaf_a_id": i}).fetch1("merge_id")
        for i in range(2)
    }
    merge_ids.update(
        {
            f"b{i}": (TwoSourceMerge.LeafB & {"leaf_b_id": i}).fetch1(
                "merge_id"
            )
            for i in range(2)
        }
    )

    yield {
        "Merge": TwoSourceMerge,
        "LeafA": LeafA,
        "nwb_file_name": nwb_file_name,
        **merge_ids,
    }

    prev = dj.logger.level
    dj.logger.setLevel("ERROR")
    schema.drop(force=True)
    dj.logger.setLevel(prev)
    for attr in ("LeafA", "LeafB"):
        if hasattr(_mod, attr):
            delattr(_mod, attr)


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


# Each case: (how the table is restricted, the fetch_nwb argument, rows wanted)
SELECTIONS = {
    "merge ids of two sources": (
        lambda t: t["Merge"] & [{"merge_id": t["a0"]}, {"merge_id": t["b0"]}],
        lambda t: None,
        ["a0", "b0"],
    ),
    "source by &": (
        lambda t: t["Merge"] & {"source": "LeafA"},
        lambda t: None,
        ["a0", "a1"],
    ),
    "source by -": (
        lambda t: t["Merge"] - {"source": "LeafA"},
        lambda t: None,
        ["b0", "b1"],
    ),
    "source by string": (
        lambda t: t["Merge"](),
        lambda t: 'source = "LeafA"',
        ["a0", "a1"],
    ),
    "everything": (
        lambda t: t["Merge"](),
        lambda t: None,
        ["a0", "a1", "b0", "b1"],
    ),
    "empty list of keys": (
        lambda t: t["Merge"](),
        lambda t: [],
        [],
    ),
    "table with no rows as the restriction": (
        lambda t: t["Merge"](),
        lambda t: t["LeafA"] & {"leaf_a_id": 999999},
        [],
    ),
    "parent key, dict": (
        lambda t: t["Merge"](),
        lambda t: {"leaf_a_id": 0},
        ["a0"],
    ),
    "parent key, string": (
        lambda t: t["Merge"](),
        lambda t: "leaf_a_id = 0",
        ["a0"],
    ),
    "parent key, string, no row": (
        lambda t: t["Merge"](),
        lambda t: "leaf_a_id = 999999",
        [],
    ),
    "parent secondary of one source, dict": (
        lambda t: t["Merge"](),
        lambda t: {"tag": "x"},
        ["a0"],
    ),
    "parent secondary of one source, string": (
        lambda t: t["Merge"](),
        lambda t: 'tag = "x"',
        ["a0"],
    ),
    "parent secondary of both sources, dict": (
        lambda t: t["Merge"](),
        lambda t: {"nwb_file_name": t["nwb_file_name"]},
        ["a0", "a1", "b0", "b1"],
    ),
    "parent secondary of both sources, string": (
        lambda t: t["Merge"](),
        lambda t: f'nwb_file_name = "{t["nwb_file_name"]}"',
        ["a0", "a1", "b0", "b1"],
    ),
    "merge id and parent key": (
        lambda t: t["Merge"](),
        lambda t: {"merge_id": t["a0"], "leaf_a_id": 0},
        ["a0"],
    ),
    "merge id of one source, source of the other": (
        lambda t: t["Merge"](),
        lambda t: {"merge_id": t["a0"], "source": "LeafB"},
        [],
    ),
    "source and shared parent secondary": (
        lambda t: t["Merge"](),
        lambda t: {"source": "LeafA", "nwb_file_name": t["nwb_file_name"]},
        ["a0", "a1"],
    ),
    "OR of one key per source": (
        lambda t: t["Merge"](),
        lambda t: [{"leaf_a_id": 0}, {"leaf_b_id": 1}],
        ["a0", "b1"],
    ),
    "OR of a merge id and a parent key": (
        lambda t: t["Merge"](),
        lambda t: [{"merge_id": t["a0"]}, {"leaf_b_id": 1}],
        ["a0", "b1"],
    ),
    "AND that matches": (
        lambda t: t["Merge"](),
        lambda t: dj.AndList([{"leaf_a_id": 0}, {"tag": "x"}]),
        ["a0"],
    ),
    "AND that matches no row": (
        lambda t: t["Merge"](),
        lambda t: dj.AndList([{"leaf_a_id": 0}, 'tag = "y"']),
        [],
    ),
    "NOT a parent key": (
        lambda t: t["Merge"](),
        lambda t: dj.Not({"leaf_a_id": 0}),
        ["a1", "b0", "b1"],
    ),
    "source table as the restriction": (
        lambda t: t["Merge"](),
        lambda t: t["LeafA"] & {"leaf_a_id": 0},
        ["a0"],
    ),
    "projected merge table as the restriction": (
        lambda t: t["Merge"](),
        lambda t: (t["Merge"] & {"merge_id": t["a0"]}).proj(),
        ["a0"],
    ),
    "table restriction and a parent key that disagree": (
        lambda t: t["Merge"] & {"merge_id": t["a0"]},
        lambda t: {"leaf_a_id": 1},
        [],
    ),
    "table restriction and its own source": (
        lambda t: t["Merge"] & {"merge_id": t["a0"]},
        lambda t: {"source": "LeafA"},
        ["a0"],
    ),
}


@pytest.mark.parametrize("case", SELECTIONS)
def test_fetch_nwb_selects_rows(two_source_merge, case):
    """A restriction selects its own rows, each paired with its merge id."""
    table, restriction, expected = SELECTIONS[case]
    fetched = _fetched(
        two_source_merge,
        table(two_source_merge),
        restriction(two_source_merge),
        multi_source=True,
    )
    assert fetched == expected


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
        "not_a_real_column = 0",
        {"leaf_a_id": 0, "not_a_real_column": 0},
        [{"leaf_a_id": 0}, {"not_a_real_column": 0}],
    ],
)
def test_fetch_nwb_unknown_attribute_raises(two_source_merge, restriction):
    """An attribute no source has raises and is named in the error.

    A typo must not read as an empty result.
    """
    with pytest.raises(ValueError, match=r"\['not_a_real_column'\]"):
        two_source_merge["Merge"]().fetch_nwb(restriction, multi_source=True)


def test_fetch_nwb_export_logs_only_fetched_rows(two_source_merge):
    """During an export, a fetch logs the merge rows it returned, no others."""
    from spyglass.common.common_usage import ExportSelection

    t = two_source_merge
    paper = {"paper_id": "merge_boundary", "analysis_id": "fetch_nwb"}

    ExportSelection().start_export(**paper)
    try:
        t["Merge"]().fetch_nwb({"leaf_a_id": 0})
    finally:
        ExportSelection().stop_export()

    try:
        logged = (
            ExportSelection.Table
            & (ExportSelection & paper)
            & {"table_name": t["Merge"].full_table_name}
        ).fetch("restriction")
        assert len(logged), "the merge master was not logged"
        selected = (t["Merge"] & list(logged)).fetch("merge_id")
        assert list(selected) == [t["a0"]]
    finally:
        (ExportSelection & paper).super_delete(warn=False, safemode=False)
