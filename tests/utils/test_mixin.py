from unittest.mock import patch

import datajoint as dj
import pytest
from datajoint.condition import AndList

from tests.conftest import TEARDOWN, VERBOSE


@pytest.fixture(scope="module")
def Mixin():
    from spyglass.utils import SpyglassMixin

    class Mixin(SpyglassMixin, dj.Lookup):
        definition = """
        id : int
        """
        contents = [(0,), (1,)]

    yield Mixin


@pytest.mark.skipif(
    not VERBOSE or not TEARDOWN,
    reason="Error only on verbose or new declare.",
)
def test_bad_prefix(caplog, dj_conn, Mixin):
    schema_bad = dj.Schema("bad_prefix", {}, connection=dj_conn)
    schema_bad(Mixin)
    assert "Schema prefix not in SHARED_MODULES" in caplog.text


def test_nwb_table_missing(schema_test, Mixin):
    schema_test(Mixin)
    with pytest.raises(NotImplementedError):
        Mixin().fetch_nwb()


def test_fetch_nwb_holds_on_first_open(mini_insert, common):
    """A first fetch holds the file it opens, and close_nwb releases it.

    The hold must be taken where the file is opened: acquiring beforehand is a
    no-op on a cache miss, which is the usual case in a batch job. Asserting
    the resolved path is *in* the cache also pins that the hold key and the
    cache key are the same string.
    """
    import spyglass.utils.nwb_helper_fn as helper

    cache = helper.__dict__["__open_nwb_files"]
    restricted = common.Raw & common.Raw.fetch("KEY")[0]
    paths = restricted._nwb_paths()
    assert paths, "no NWB path resolved for this restriction"

    # Drop just these files, so the fetch below is a genuine first open. The
    # cache is process-wide and other entries may be held by session setup.
    for path in paths:
        if path in cache:
            cache[path].io.close()
            del cache[path]

    restricted.fetch_nwb()
    assert all(p in cache for p in paths), "fetch did not cache the path"
    assert all(cache._cache[p][2] for p in paths), "first fetch took no hold"

    restricted.close_nwb()
    assert not any(cache._cache[p][2] for p in paths), "hold not released"


def test_auto_increment(schema_test, Mixin):
    schema_test(Mixin)
    ret = Mixin()._auto_increment(key={}, pk="id")
    assert ret["id"] == 2, "Auto increment not working."


def test_good_file_like(common):
    common.Session().file_like("min")
    assert len(common.Session()) > 0, "file_like not working."


def test_null_file_like(schema_test, Mixin):
    schema_test(Mixin)
    ret = Mixin().file_like(None)
    assert len(ret) == len(Mixin()), "Null file_like not working."


def test_bad_file_like(schema_test, Mixin):
    schema_test(Mixin)
    assert (
        Mixin().file_like("BadName") is None
    ), "Expected None for missing field."


def test_insert_fail(common, mini_dict):
    this_key = dict(mini_dict, interval_list_name="BadName")
    result = common.PositionSource().find_insert_fail(this_key)
    assert "MISSING" in result, "Expected MISSING parent in result."


def test_exp_summary(Nwbfile):
    fields = Nwbfile._get_exp_summary().heading.names
    expected = ["nwb_file_name", "lab_member_name"]
    assert fields == expected, "Exp summary fields not as expected."


def test_exp_summary_no_link(schema_test, Mixin):
    schema_test(Mixin)
    assert Mixin()._get_exp_summary() is None, "Exp summary not None."


def test_exp_summary_auto_link(common):
    lab_member = common.LabMember()
    summary_names = lab_member._get_exp_summary().heading.names
    join_names = (lab_member * common.Session.Experimenter).heading.names
    assert summary_names == join_names, "Auto link not working."


def test_cautious_del_dry_run(Nwbfile, frequent_imports):
    _ = frequent_imports  # part of cascade, need import
    ret = Nwbfile.cautious_delete(dry_run=True)[1].full_table_name
    assert (
        ret == "`common_nwbfile`.`~external_raw`"
    ), "Dry run delete not working."


def test_empty_cautious_del(schema_test, Mixin):
    schema_test(Mixin)
    mixin = Mixin()
    mixin.cautious_delete(safemode=False)
    assert len(mixin) == 0, "Table should be empty after delete."
    mixin.cautious_delete(safemode=False)  # Should not raise on empty table


def test_super_delete(schema_test, Mixin, common):
    schema_test(Mixin)
    Mixin().insert1((0,), skip_duplicates=True)
    Mixin().super_delete(safemode=False)
    assert len(Mixin()) == 0, "Super delete not working."

    logged_dels = common.common_usage.CautiousDelete & 'restriction LIKE "Sup%"'
    assert len(logged_dels) > 0, "Super delete not logged."


def test_compare_versions(common):
    # Does nothing in test_mode
    compare_func = common.Nwbfile().compare_versions
    compare_func("0.1.0", "0.1.1")


@pytest.fixture
def custom_table():
    """Custom table on user prefix for testing load_shared_schemas."""
    db, table = dj.config["database.user"] + "_test", "custom"
    dj.conn().query(f"CREATE DATABASE IF NOT EXISTS {db};")
    dj.conn().query(f"USE {db};")
    dj.conn().query(
        f"CREATE TABLE IF NOT EXISTS {table} ( "
        + "`merge_id` binary(16) NOT NULL COMMENT ':uuid:', "
        + "`unit_id` int NOT NULL, "
        + "PRIMARY KEY (`merge_id`), "
        + "CONSTRAINT `unit_annotation_ibfk_1` FOREIGN KEY (`merge_id`)  "
        + "REFERENCES `spikesorting_merge`.`spike_sorting_output` (`merge_id`) "
        + "ON DELETE RESTRICT ON UPDATE CASCADE);"
    )
    yield f"`{db}`.`{table}`"


def test_load_shared_schemas(common, custom_table):
    # from spyglass.common import Nwbfile

    common.Nwbfile().load_shared_schemas(additional_prefixes=["test"])
    nodes = common.Nwbfile().connection.dependencies.nodes
    assert custom_table in nodes, "Custom table not loaded."


def test_null_table_storage(schema_test, Mixin):
    schema_test(Mixin)
    assert (
        Mixin().get_table_storage_usage() == 0
    ), "Table w/o any files not zero."


@pytest.fixture
def MixinChild(Mixin):
    from spyglass.utils import SpyglassMixin

    class MixinChild(SpyglassMixin, dj.Lookup):
        definition = """
        -> Mixin
        ---
        child_attr : int
        """
        contents = [(0, 10)]

    yield MixinChild


def test_mixin_del_orphans(dj_conn, Mixin, MixinChild):
    schema_orph = dj.Schema("test_orphprefix", {}, connection=dj_conn)
    schema_orph(Mixin)
    schema_orph(MixinChild)

    dry = Mixin().delete_orphans(dry_run=True).fetch1("id")
    assert dry == 1, "Dry run delete orphans not working."

    Mixin().delete_orphans(dry_run=False, safemode=False)
    post_del = Mixin().fetch1("id")
    assert post_del == 0, "Delete orphans not working."


def test_mixin_del_orphans_shared_secondary(schema_test, SpyglassMixin):
    """A secondary attribute in both parent and child does not raise.

    The child is matched on the other shared attributes.
    """

    class SharedParent(SpyglassMixin, dj.Lookup):
        definition = """
        id : int
        ---
        label : int
        """
        contents = [(0, 5), (1, 5)]

    class SharedChild(SpyglassMixin, dj.Lookup):
        definition = """
        -> SharedParent
        ---
        label : int
        """
        contents = [(0, 7)]

    schema_test(SharedParent)
    schema_test(SharedChild)
    orphans = SharedParent().delete_orphans(dry_run=True)
    assert orphans.fetch("id").tolist() == [1], "Wrong orphans."


def test_mixin_del_orphans_secondary_foreign_key(schema_test, SpyglassMixin):
    """A foreign key below the --- line is matched on the parent key."""

    class SecondaryParent(SpyglassMixin, dj.Lookup):
        definition = """
        id : int
        ---
        label : int
        """
        contents = [(0, 5), (1, 5), (2, 5)]

    class SecondaryChild(SpyglassMixin, dj.Lookup):
        definition = """
        child_id : int
        ---
        -> SecondaryParent
        label : int
        """
        contents = [(10, 0, 7), (11, 2, 5)]

    schema_test(SecondaryParent)
    schema_test(SecondaryChild)
    orphans = SecondaryParent().delete_orphans(dry_run=True)
    assert orphans.fetch("id").tolist() == [1], "Wrong orphans."


def test_mixin_del_orphans_renamed_foreign_key(schema_test, SpyglassMixin):
    """A renamed foreign key is matched on the other shared attributes.

    The child references only (0, "x"). Row (0, "y") shares group_id with it,
    so it is not an orphan although no child references it.
    """

    class RenamedParent(SpyglassMixin, dj.Lookup):
        definition = """
        group_id : int
        name : varchar(8)
        """
        contents = [(0, "x"), (0, "y"), (1, "z")]

    class RenamedChild(SpyglassMixin, dj.Lookup):
        definition = """
        -> RenamedParent.proj(other_name="name")
        """
        contents = [(0, "x")]

    schema_test(RenamedParent)
    schema_test(RenamedChild)
    orphans = RenamedParent().delete_orphans(dry_run=True)
    assert orphans.fetch(as_dict=True) == [
        {"group_id": 1, "name": "z"}
    ], "Wrong orphans."


def test_test_mode_property_uses_settings(schema_test, Mixin):
    """Test that _test_mode property uses spyglass.settings.config.

    Verifies fix for issue #1528 where string "false" was incorrectly
    evaluated as True. The property should now use spyglass.settings.config.test_mode
    which properly converts strings to booleans via str_to_bool().
    """
    schema_test(Mixin)

    # The _test_mode property should return a boolean
    test_mode_value = Mixin()._test_mode
    assert isinstance(
        test_mode_value, bool
    ), "_test_mode should return a boolean value"

    # In test environment, test_mode should be True
    # (set by load_config fixture in conftest.py)
    assert (
        test_mode_value is True
    ), "_test_mode should be True in test environment"


@pytest.mark.parametrize(
    "restriction, expect_warn",
    [
        ("id > 0", False),
        ({"id": 0}, False),
        (True, False),
        (False, False),
        ([], False),
        ({"fake_field": 123}, True),
        ({}, True),
        (AndList(), True),
    ],
    ids=[
        "valid_string",
        "valid_dict",
        "bool_True",
        "bool_False",
        "empty_list",
        "dict_no_shared_attrs",
        "empty_dict",
        "empty_AndList",
    ],
)
def test_restrict_no_op_warns(schema_test, Mixin, restriction, expect_warn):
    """BaseMixin.restrict warns when a restriction has no effect.

    DataJoint signals a no-op by returning the *same object* from restrict().
    _warn_msg routes to debug in test_mode, so we patch it directly rather
    than relying on log capture.
    """
    from spyglass.utils.mixins.base import BaseMixin

    schema_test(Mixin)
    with patch.object(BaseMixin, "_warn_msg") as mock_warn:
        Mixin() & restriction

    if expect_warn:
        assert mock_warn.called, f"Expected no-op warning for {restriction!r}"
    else:
        mock_warn.assert_not_called()
