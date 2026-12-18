"""Compare Merge table calls against the same call on a plain table.

The tests in ``test_merge.py`` check the calls named in review. This file
checks the product of restrictions, attribute lists and output options, so a
call nobody named is still compared. The reference for each call is the
master joined to the part holding the named part columns, restricted to the
merge_ids the restriction selects, or the master alone when no part column is
named.

Two differences are expected and allowed rather than asserted away; see
``ALLOWED``.

Known limitation: results are compared by value, so two empty results compare
equal whatever columns they carry. The columns of an empty result are what
item 26 was about, and they are checked directly by
``test_fetch_no_attrs_no_match_is_empty_frame`` and the other heading tests in
``test_merge.py``, which read them through ``format="frame"``. Widening this
matrix to compare dtypes would surface the merged query carrying every part's
columns where the reference carries one part's, which is expected, so it would
need its own allow-list rather than finding anything.
"""

import datajoint as dj
import numpy as np
import pytest

from spyglass.utils.dj_merge_tables import (
    RESERVED_PRIMARY_KEY,
    RESERVED_SECONDARY_KEY,
)

MASTER_COLUMNS = {RESERVED_PRIMARY_KEY, RESERVED_SECONDARY_KEY}

RESTRICTIONS = {
    "none": True,
    "part_col": {"a_id": 1},
    "part_col_no_match": {"b_id": 99},
    "source_a": {RESERVED_SECONDARY_KEY: "SourceA"},
    "not_source_a": dj.Not({RESERVED_SECONDARY_KEY: "SourceA"}),
}

ATTRS = {
    "none": (),
    "merge_id": (RESERVED_PRIMARY_KEY,),
    "source": (RESERVED_SECONDARY_KEY,),
    "a_id": ("a_id",),
    "b_id": ("b_id",),
    "key": ("KEY",),
    "key_and_part": ("KEY", "a_id"),
    "master_and_part": (RESERVED_SECONDARY_KEY, "a_id"),
}

OPTIONS = {
    "plain": {},
    "as_dict": {"as_dict": True},
    "ordered": {"order_by": RESERVED_PRIMARY_KEY},
}

# Documented differences. Keyed by (attrs, options); value says why.
ALLOWED = {
    # DataJoint returns KEY as tuples without as_dict; Merge returns dicts.
    ("key", "plain"): "KEY shape without as_dict",
    ("key", "ordered"): "KEY shape without as_dict",
    ("key_and_part", "plain"): "KEY shape without as_dict",
    ("key_and_part", "ordered"): "KEY shape without as_dict",
}


def _normalize(value):
    """A comparable, order-insensitive form of a fetch result."""
    if isinstance(value, np.ndarray):
        return sorted(repr(v) for v in value.tolist())
    if isinstance(value, list) and value and isinstance(value[0], np.ndarray):
        return [_normalize(v) for v in value]
    if isinstance(value, list):
        return sorted(
            repr(sorted(v.items())) if isinstance(v, dict) else repr(v)
            for v in value
        )
    return repr(value)


def _run(query, attrs, options):
    """Fetch, or the exception type and a flag that it raised."""
    try:
        return _normalize(query.fetch(*attrs, **options)), None
    except Exception as err:  # noqa: BLE001 - both sides compared the same way
        return None, type(err).__name__


def _reference(M, parts, restriction, attrs):
    """The plain table this call should agree with, or None if there is none.

    None means no single part holds every named part column, so no plain
    table can answer the call.
    """
    wanted = set(attrs) - MASTER_COLUMNS - {"KEY"}
    selected = [
        {RESERVED_PRIMARY_KEY: mid}
        for mid in (M & restriction).fetch(RESERVED_PRIMARY_KEY)
    ] or "FALSE"
    if not wanted:
        return M.__class__() & selected
    holders = [p for p in parts if wanted <= set(p.heading.names)]
    if len(holders) != 1:
        return None
    return (M.__class__() * holders[0]) & selected


@pytest.mark.parametrize("restr_name", sorted(RESTRICTIONS))
@pytest.mark.parametrize("attrs_name", sorted(ATTRS))
@pytest.mark.parametrize("opts_name", sorted(OPTIONS))
def test_matches_plain_table(merge_repro, restr_name, attrs_name, opts_name):
    """A Merge call returns what the same call on a plain table returns."""
    M = merge_repro["MergeRepro"]()
    restriction = RESTRICTIONS[restr_name]
    attrs = ATTRS[attrs_name]
    options = OPTIONS[opts_name]

    if (attrs_name, opts_name) in ALLOWED:
        pytest.skip(ALLOWED[(attrs_name, opts_name)])

    parts = M.parts(as_objects=True)
    reference = _reference(M, parts, restriction, attrs)
    if reference is None:
        pytest.skip("no plain table holds every named column")

    got, got_err = _run(M & restriction, attrs, options)
    want, want_err = _run(reference, attrs, options)

    if want_err or got_err:
        assert got_err and want_err, (
            f"One side raised and the other did not: merge={got_err or got!r}"
            f" plain={want_err or want!r}"
        )
        return
    assert got == want, f"merge={got!r} plain={want!r}"
