"""Tests for the parameter-row guard and the Spyglass base-order check."""

from types import SimpleNamespace

import datajoint as dj
import pytest

SCHEMA_NAME = "test_immutable_mixins"


@pytest.fixture(scope="module")
def guards():
    """Return the module under test, imported after the test config loads."""
    from spyglass.utils.mixins import immutable

    return immutable


@pytest.fixture(scope="module")
def tables(dj_conn, teardown, guards):
    """Declare a guarded parameter table."""
    from spyglass.utils import SpyglassMixin

    class GuardParams(SpyglassMixin, guards.ImmutableParamsLookup, dj.Lookup):
        definition = """
        params_name: varchar(32)
        ---
        threshold: float
        """
        contents = [("default", 1.0)]

    context = dict(GuardParams=GuardParams)
    schema = dj.Schema(context=context)
    for table in context.values():
        schema(table)
    schema.activate(SCHEMA_NAME, connection=dj_conn)

    yield SimpleNamespace(params=GuardParams)

    if teardown:
        schema.drop(force=True)


def _threshold(tables, name):
    return (tables.params & {"params_name": name}).fetch1("threshold")


def test_params_update1_rejected(tables, guards):
    with pytest.raises(guards.ImmutableRowError, match="allow_mutation"):
        tables.params().update1({"params_name": "default", "threshold": 2.0})
    assert _threshold(tables, "default") == 1.0


def test_params_insert_and_flagged_update1(tables):
    tables.params().insert1({"params_name": "editable", "threshold": 3.0})
    assert _threshold(tables, "editable") == 3.0

    tables.params().update1(
        {"params_name": "editable", "threshold": 4.0},
        allow_mutation=True,
    )
    assert _threshold(tables, "editable") == 4.0


@pytest.mark.parametrize(
    "call",
    [
        lambda table: table.insert([("default", 5.0)], replace=True),
        lambda table: table.insert([("default", 5.0)], True),
        lambda table: table.insert1(("default", 5.0), replace=True),
    ],
    ids=["keyword", "positional", "insert1"],
)
def test_params_insert_replace_rejected(tables, guards, call):
    with pytest.raises(guards.ImmutableRowError, match="replace=True"):
        call(tables.params())
    assert _threshold(tables, "default") == 1.0


@pytest.mark.parametrize("late", ["mixin", "guard"])
def test_spyglass_class_after_tier_rejected(guards, SpyglassMixin, late):
    """A Spyglass class listed after the tier would never run; it is refused."""
    if late == "mixin":
        bases, name = (dj.Manual, SpyglassMixin), "SpyglassMixin"
    else:
        bases = (SpyglassMixin, dj.Lookup, guards.ImmutableParamsLookup)
        name = "ImmutableParamsLookup"
    with pytest.raises(TypeError, match=f"lists {name} after"):
        type("TierFirst", bases, {})
