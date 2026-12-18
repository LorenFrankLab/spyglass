"""Tests for ``SpyglassParams`` and the Spyglass base-order check."""

import datajoint as dj
import pytest


@pytest.fixture(scope="module")
def params(schema_test):
    """Declare a ``SpyglassParams`` table with a ``ParamsMixin`` part."""
    from spyglass.utils import SpyglassMixinPart, SpyglassParams
    from spyglass.utils.mixins import ParamsMixin

    class ParamsTable(SpyglassParams, dj.Lookup):
        definition = """
        params_name: varchar(32)
        ---
        threshold: float
        """
        contents = [("default", 1.0)]

        class Rule(ParamsMixin, SpyglassMixinPart):
            definition = """
            -> master
            rule: varchar(32)
            ---
            value: float
            """

    schema_test(ParamsTable)
    return ParamsTable


def _threshold(params, name):
    return (params & {"params_name": name}).fetch1("threshold")


def test_params_update1_rejected(params):
    with pytest.raises(ValueError, match="allow_mutation"):
        params().update1({"params_name": "default", "threshold": 2.0})
    assert _threshold(params, "default") == 1.0


def test_params_part_update1_rejected(params):
    """``ParamsMixin`` before ``SpyglassMixinPart`` guards a part table."""
    row = {"params_name": "default", "rule": "min", "value": 1.0}
    params.Rule().insert1(row, skip_duplicates=True)

    with pytest.raises(ValueError, match="allow_mutation"):
        params.Rule().update1({**row, "value": 2.0})
    assert (params.Rule & row).fetch1("value") == 1.0


def test_params_insert_and_flagged_update1(params):
    params().insert1({"params_name": "editable", "threshold": 3.0})
    assert _threshold(params, "editable") == 3.0

    params().update1(
        {"params_name": "editable", "threshold": 4.0},
        allow_mutation=True,
    )
    assert _threshold(params, "editable") == 4.0


@pytest.mark.parametrize(
    "call",
    [
        lambda table: table.insert([("default", 5.0)], replace=True),
        lambda table: table.insert([("default", 5.0)], True),
        lambda table: table.insert1(("default", 5.0), replace=True),
    ],
    ids=["keyword", "positional", "insert1"],
)
def test_params_insert_replace_rejected(params, call):
    with pytest.raises(ValueError, match="replace=True"):
        call(params())
    assert _threshold(params, "default") == 1.0


@pytest.mark.parametrize("params_mixin_last", [False, True])
def test_spyglass_class_after_tier_rejected(SpyglassMixin, params_mixin_last):
    """A Spyglass class listed after the tier would never run; it is refused."""
    from spyglass.utils.mixins import ParamsMixin

    bases = (
        (SpyglassMixin, dj.Lookup, ParamsMixin)
        if params_mixin_last
        else (dj.Manual, SpyglassMixin)
    )
    with pytest.raises(TypeError, match=f"lists {bases[-1].__name__} after"):
        type("TierFirst", bases, {})
