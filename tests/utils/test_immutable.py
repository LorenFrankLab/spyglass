"""Tests for the row guards in ``spyglass.utils.mixins.immutable``."""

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
    """Declare a guarded parameter table and a factory-built master/part."""
    from spyglass.utils import SpyglassMixin, SpyglassMixinPart

    class GuardParams(SpyglassMixin, guards.ImmutableParamsLookup, dj.Lookup):
        definition = """
        params_name: varchar(32)
        ---
        threshold: float
        """
        contents = [("default", 1.0)]

    class GuardGroup(SpyglassMixin, guards.FactoryOnlyMaster, dj.Manual):
        _factory_create_call = "GuardGroup.create_group()"

        definition = """
        group_name: varchar(32)
        ---
        note = "": varchar(64)
        """

        class Member(guards.FactoryOnlyMaster, SpyglassMixinPart):
            _factory_create_call = "GuardGroup.create_group()"

            definition = """
            -> master
            member_id: int
            """

        @classmethod
        def create_group(cls, group_name, member_ids):
            with cls.connection.transaction:
                cls.insert1(
                    {"group_name": group_name}, allow_direct_insert=True
                )
                cls.Member.insert(
                    [
                        {"group_name": group_name, "member_id": member_id}
                        for member_id in member_ids
                    ],
                    allow_direct_insert=True,
                )

    class GuardComputed(SpyglassMixin, guards.FactoryOnlyMaster, dj.Computed):
        definition = """
        -> GuardParams
        """

        def make(self, key):
            self.insert1(key, allow_direct_insert=True)

    context = dict(
        GuardParams=GuardParams,
        GuardGroup=GuardGroup,
        GuardComputed=GuardComputed,
    )
    schema = dj.Schema(context=context)
    for table in context.values():
        schema(table)
    schema.activate(SCHEMA_NAME, connection=dj_conn)

    yield SimpleNamespace(
        params=GuardParams, group=GuardGroup, computed=GuardComputed
    )

    if teardown:
        schema.drop(force=True)


def _threshold(tables, name):
    return (tables.params & {"params_name": name}).fetch1("threshold")


def test_params_update1_rejected(tables, guards):
    with pytest.raises(guards.ImmutableRowError, match="allow_param_mutation"):
        tables.params().update1({"params_name": "default", "threshold": 2.0})
    assert _threshold(tables, "default") == 1.0


def test_params_insert_and_flagged_update1(tables):
    tables.params().insert1({"params_name": "editable", "threshold": 3.0})
    assert _threshold(tables, "editable") == 3.0

    tables.params().update1(
        {"params_name": "editable", "threshold": 4.0},
        allow_param_mutation=True,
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


@pytest.mark.parametrize(
    "call",
    [
        lambda group: group().insert1({"group_name": "direct"}),
        lambda group: group().insert([{"group_name": "direct"}]),
        lambda group: group.Member().insert1(
            {"group_name": "direct", "member_id": 0}
        ),
    ],
    ids=["insert1", "insert", "part"],
)
def test_factory_master_direct_insert_rejected(tables, guards, call):
    with pytest.raises(
        guards.UnsupportedDirectInsertError, match=r"GuardGroup\.create_group"
    ):
        call(tables.group)
    assert not tables.group & {"group_name": "direct"}


def test_factory_master_allow_direct_insert(tables):
    tables.group().insert1({"group_name": "bypass"}, allow_direct_insert=True)
    assert tables.group & {"group_name": "bypass"}

    tables.group.create_group("built", [0, 1])
    assert len(tables.group.Member & {"group_name": "built"}) == 2


def test_computed_master_allow_direct_insert(tables, guards):
    """The flag also reaches DataJoint, which needs it outside ``make``."""
    key = {"params_name": "default"}

    with pytest.raises(guards.UnsupportedDirectInsertError):
        tables.computed().insert1(key)
    assert not tables.computed & key

    tables.computed().insert1(key, allow_direct_insert=True)
    assert tables.computed & key

    (tables.computed & key).delete_quick()
    tables.computed.populate(key)
    assert tables.computed & key


def test_factory_master_update1(tables, guards):
    tables.group.create_group("edited", [0])
    row = {"group_name": "edited", "note": "changed"}
    note = tables.group & {"group_name": "edited"}

    with pytest.raises(guards.ImmutableRowError, match="allow_master_mutation"):
        tables.group().update1(row)
    assert note.fetch1("note") == ""

    tables.group().update1(row, allow_master_mutation=True)
    assert note.fetch1("note") == "changed"


@pytest.mark.parametrize(
    "guard_name, tier",
    [("ImmutableParamsLookup", dj.Lookup), ("FactoryOnlyMaster", dj.Manual)],
)
def test_guard_after_tier_rejected(guards, SpyglassMixin, guard_name, tier):
    """A guard listed after the tier would never run; the class is refused."""
    bases = (SpyglassMixin, tier, getattr(guards, guard_name))
    with pytest.raises(TypeError, match=f"{guard_name} after"):
        type("TierFirst", bases, {})
