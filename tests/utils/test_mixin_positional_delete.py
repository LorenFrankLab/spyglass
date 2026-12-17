"""Delete methods refuse positional arguments.

DataJoint's ``delete`` takes no restriction. A positional argument here was
read as a flag such as ``force_permission``, which skipped the permission
check and deleted the whole table.
"""

import datajoint as dj
import pytest

SCHEMA_NAME = "test_positional_delete"


@pytest.fixture(scope="module")
def del_schema(dj_conn, teardown):
    """Declare a plain table and a one-source merge table."""
    from spyglass.utils import SpyglassMixin
    from spyglass.utils.dj_merge_tables import _Merge

    class DelTable(SpyglassMixin, dj.Manual):
        definition = """
        id: int
        """

    class DelParent(SpyglassMixin, dj.Manual):
        definition = """
        parent_id: int
        """

    class DelMerge(_Merge, SpyglassMixin):
        definition = """
        merge_id: uuid
        ---
        source: varchar(32)
        """

        class DelParent(SpyglassMixin, dj.Part):
            definition = """
            -> master
            ---
            -> DelParent
            """

    context = dict(DelTable=DelTable, DelParent=DelParent, DelMerge=DelMerge)
    schema = dj.Schema(context=context)
    for table in context.values():
        schema(table)
    schema.activate(SCHEMA_NAME, connection=dj_conn)

    table = DelTable()
    table.insert([{"id": i} for i in (1, 2, 3)])
    parent = DelParent()
    parent.insert([{"parent_id": i} for i in (1, 2, 3)])
    DelMerge.insert(parent.fetch("KEY"))

    yield context

    if teardown:
        schema.drop(force=True)


@pytest.mark.parametrize(
    "table_name, method",
    [
        ("DelTable", "delete"),
        ("DelTable", "cautious_delete"),
        ("DelTable", "super_delete"),
        ("DelMerge", "delete"),
        ("DelMerge", "super_delete"),
    ],
)
@pytest.mark.parametrize("arg", [{"id": 1}, True], ids=["dict", "bool"])
def test_delete_refuses_positional(del_schema, table_name, method, arg):
    """A positional argument raises before anything is deleted."""
    table = del_schema[table_name]()
    before = len(table)

    with pytest.raises(TypeError, match=r"\(Table & key\)\.delete\(\)"):
        getattr(table, method)(arg, safemode=False)

    assert len(table) == before, "Rows deleted despite the TypeError"


@pytest.mark.parametrize(
    "module",
    [
        "spyglass.spikesorting.v0.spikesorting_recompute",
        "spyglass.spikesorting.v1.recompute",
    ],
)
def test_recompute_delete_refuses_before_attempt_files(dj_conn, module):
    """Recompute deletes raise before collecting attempt files."""
    from importlib import import_module

    from spyglass.utils.mixins.base import BaseMixin

    class Table:
        _reject_delete_args = BaseMixin._reject_delete_args

        def __iter__(self):
            raise AssertionError("Attempt files collected before the check")

    delete = import_module(module).RecordingRecompute.__dict__["delete"]
    with pytest.raises(TypeError, match="positional"):
        delete(Table(), {"id": 1}, safemode=False)
