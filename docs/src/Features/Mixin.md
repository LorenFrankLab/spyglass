# Spyglass Mixin

The Spyglass Mixin provides a way to centralize all Spyglass-specific
functionalities that have been added to DataJoint tables. This includes...

- Fetching NWB files
- Long-distance restrictions.
- Permission checks on delete
- Export logging. See [export doc](./Export.md) for more information.
- Miscellaneous helper functions

To add this functionality to your own tables, simply inherit from the mixin:

```python
import datajoint as dj

from spyglass.utils import SpyglassMixin

schema = dj.schema("my_schema")


@schema
class MyOldTable(dj.Manual):
    pass


@schema
class MyNewTable(SpyglassMixin, dj.Manual):
    pass
```

**NOTE**: The mixin must be the first class inherited from in order to override
default DataJoint functions.

## Fetching NWB Files

Many tables in Spyglass inheris from central tables that store records of NWB
files. Rather than adding a helper function to each table, the mixin provides a
single function to access these files from any table.

```python
from spyglass.example import AnyTable

(AnyTable & my_restriction).fetch_nwb()
```

This function will look at the table definition to determine if the raw file
should be fetched from `Nwbfile` or an analysis file should be fetched from
`AnalysisNwbfile`. If neither is foreign-key-referenced, the function will refer
to a `_nwb_table` attribute.

**Custom Analysis File Tables**: Spyglass supports individualized
`AnalysisNwbfile` tables to address transaction lock contention in multi-team
environments. The `fetch_nwb()` method automatically detects whether your table
references the common `AnalysisNwbfile` table or a custom team-specific table
and fetches from the appropriate location. See
[Custom Analysis Tables](../ForDevelopers/Management.md#custom-analysis-tables)
for details on using custom analysis file tables.

### Migration from standalone `fetch_nwb` / `get_nwb_table` helpers

Older Spyglass code used two standalone functions from
`spyglass.utils.dj_helper_fn` that required passing the NWB table and attribute
explicitly. Both were removed in 0.6.0. `get_nwb_table` is gone entirely —
importing it raises an `ImportError`. `fetch_nwb` is kept as a stub that raises
`NotImplementedError` when called, since it is a commonly imported name and a
runtime message is clearer than an import failure. Use the `fetch_nwb()` method
below instead.

#### `fetch_nwb` (helper function)

```python
# Before
from spyglass.utils.dj_helper_fn import fetch_nwb
from spyglass.common import Nwbfile

results = fetch_nwb(
    MyTable & my_key,
    (Nwbfile, "nwb_file_abs_path"),
)

# After
results = (MyTable & my_key).fetch_nwb()
```

#### `get_nwb_table`

```python
# Before
from spyglass.utils.dj_helper_fn import get_nwb_table
from spyglass.common import Nwbfile

nwb_files, path_fn = get_nwb_table(
    MyTable & my_key,
    Nwbfile,
    "nwb_file_abs_path",
)
file_path = path_fn(nwb_files[0])

# After — fetch_nwb handles file resolution internally
results = (MyTable & my_key).fetch_nwb()
```

The method inspects the table's foreign-key references to determine whether to
resolve paths from `Nwbfile` or `AnalysisNwbfile` automatically, so the
`nwb_master` tuple is no longer needed. The return value is a list of dicts,
each containing the fetched row fields plus the loaded NWB object.

**NOTE:** Both functions are always called together in practice —
`get_nwb_table` provides the file list and path resolver that `fetch_nwb` then
uses. The `fetch_nwb()` method replaces both in a single call.

## Long-Distance Restrictions

In complicated pipelines like Spyglass, there are often tables that 'bury' their
foreign keys as secondary keys. This is done to avoid having to pass a long list
of foreign keys through the pipeline, potentially hitting SQL limits (see also
[Merge Tables](./Merge.md)). This burrying makes it difficult to restrict a
given table by familiar attributes.

Spyglass provides a function, `restrict_by`, to handle this. The function takes
your restriction and checks parents/children until the restriction can be
applied. Spyglass introduces `<<` as a shorthand for `restrict_by` an upstream
key and `>>` as a shorthand for `restrict_by` a downstream key.

```python
from spyglass.example import AnyTable

AnyTable() << 'upstream_attribute="value"'
AnyTable() >> 'downstream_attribute="value"'

# Equivalent to
AnyTable().restrict_by('downstream_attribute="value"', direction="down")
AnyTable().restrict_by('upstream_attribute="value"', direction="up")
```

Some caveats to this function:

1. 'Peripheral' tables, like `IntervalList` and `AnalysisNwbfile` make it hard
    to determine the correct parent/child relationship and have been removed
    from this search by default.
2. This function will raise an error if it attempts to check a table that has
    not been imported into the current namespace. It is best used for exploring
    and debugging, not for production code.
3. It's hard to determine the attributes in a mixed dictionary/string
    restriction. If you are having trouble, try using a pure string
    restriction.
4. The most direct path to your restriction may not be the path your data took,
    especially when using Merge Tables. When the result is empty see the
    warning about the path used. Then, ban tables from the search to force a
    different path.

```python
my_table = MyTable()  # must be instanced
my_table.ban_search_table(UnwantedTable1)
my_table.ban_search_table([UnwantedTable2, UnwantedTable3])
my_table.unban_search_table(UnwantedTable3)
my_table.see_banned_tables()

my_table << my_restriction
my_table << upstream_restriction >> downstream_restriction
```

When providing a restriction of the parent, use 'up' direction. When providing a
restriction of the child, use 'down' direction.

For a more concrete example, imagine that we want to know which entries in the
`BurstPair` table have a `1` in the `session_id`. The DataJoint-native way to
approach this is to manually figure out the path from `Session` -> `Raw` ... ->
`BurstPair` by looking at the diagram, or using various graph-structure methods:
`parents`, `children`, `ancestors`, and `descendants`. We then use the `*` join
operator for each link in the chain. Because there are some clashing secondary
keys, we would need to drop them with `proj()`.

```python
from spyglass.common import Raw, Session
from spyglass.spikesorting.v1 import (
    BurstPair,
    BurstPairSelection,
    CurationV1,
    MetricCuration,
    MetricCurationSelection,
    SpikeSorting,
    SpikeSortingRecording,
    SpikeSortingRecordingSelection,
    SpikeSortingSelection,
)

join = (
    (
        (
            (Session * Raw).proj()
            * SpikeSortingRecordingSelection
            * SpikeSortingRecording
        ).proj()
        * SpikeSortingSelection
        * SpikeSorting
    ).proj()
    * CurationV1
    * MetricCurationSelection
).proj() * (
    MetricCuration * BurstPairSelection * BurstPair
) * Session & "session_id LIKE '%1%'"  # Last join adds back secondary keys
```

- **Pros:**
    - Reliable - will not break if new tables are added elsewhere
    - Fast - deterministic computational process, no guess-and-check
    - All primary keys present, so it's easier to fetch other attributes
- **Cons:**
    - Effortful - for long pipelines, takes time to find the path and then add
        relevant parentheses and `proj`
    - Inconvenient for one-off queries

Instead, we can use the long-distance operator, or the equivalent `restrict_by`
method to restrict the current table. By default, `verbose` and `return_graph`
are false. When turned on, these display the search process and return the
`RestrGraph` object, respectively. The graph object can be used to look at the
path or check the same restriction at midpoints.

```python
from spyglass.spikesorting.v1 import BurstPair

burst_tbl = BurstPair()
by_operator = burst_tbl << "session_id LIKE '%1%'"
restr_graph = burst_tbl.restrict_by(
    "session_id LIKE '%1%'", direction="up", verbose=True, return_graph=True
)
restr_graph.path  # see the list of tables in the path
restr_graph.all_ft  # see each table as restricted by session_restr
```

- **Pros:**
    - Easy to write
    - Easier to read - the result is a restriction on the current table, not
        including any additional primary keys.
- **Cons:**
    - Slow - ~10x processing time to run restriction compatibility checks
    - Unreliable - may not traverse multi-directional paths (i.e., parent -> child
        -> other-parent)
    - False negatives - may show no results if the discovered path does not follow
        the data provenance

## Delete Permission Checks

By default, DataJoint is unable to set delete permissions on a per-table basis.
If a user is able to delete entries in a given table, she can delete entries in
any table in the schema.

The mixin relies on the `Session.Experimenter` and `LabTeams` tables to ...

1. Check the session and experimenter associated with the attempted deletion.
2. Check the lab teams associated with the session experimenter and the user.

If the user shares a lab team with the session experimenter, the deletion is
permitted.

This is not secure system and is not a replacement for database backups (see
[database management](../ForDevelopers/Management.md)). A user could readily
curcumvent the default permission checks by adding themselves to the relevant
team or removing the mixin from the class declaration. However, it provides a
reasonable level of security for the average user.

Because parts of this process rely on caching, this process will be faster if
you assign the instanced table to a variable.

```python
# Slower
YourTable().delete()
YourTable().delete()

# Faster
nwbfile = YourTable()
nwbfile.delete()
nwbfile.delete()
```

<details><summary>Deprecated delete feature</summary>

Previous versions of Spyglass also deleted masters of parts with foreign key
references. This functionality has been migrated to DataJoint in version 0.14.2
via the `force_masters` delete argument. This argument is `True` by default in
Spyglass tables.

</details>

## Populate Calls

The mixin also overrides the default `populate` function to provide additional
functionality for non-daemon process pools and disabling transaction protection.

### Non-Daemon Process Pools

To allow the `make` function to spawn a new process pool, the mixin overrides
the default `populate` function for tables with `_parallel_make` set to `True`.
See [issue #1000](https://github.com/LorenFrankLab/spyglass/issues/1000) and
[PR #1001](https://github.com/LorenFrankLab/spyglass/pull/1001) for more
information.

## Miscellaneous Helper functions

`file_like` allows you to restrict a table using a substring of a file name.
This is equivalent to the following:

```python
MyTable().file_like("eg")
MyTable() & ('nwb_file_name LIKE "%eg%" OR analysis_file_name LIKE "%eg%"')
```

`find_insert_fail` is a helper function to find the cause of an `IntegrityError`
when inserting into a table. This checks parent tables for required keys.

```python
my_key = {"key": "value"}
MyTable().insert1(my_key)  # Raises IntegrityError
MyTable().find_insert_fail(my_key)  # Shows the parent(s) missing the key
```

## Populate Calls

The mixin also overrides the default `populate` function to provide additional
functionality for non-daemon process pools and disabling transaction protection.

### Non-Daemon Process Pools

To allow the `make` function to spawn a new process pool, the mixin overrides
the default `populate` function for tables with `_parallel_make` set to `True`.
See [issue #1000](https://github.com/LorenFrankLab/spyglass/issues/1000) and
[PR #1001](https://github.com/LorenFrankLab/spyglass/pull/1001) for more
information.

### Disable Transaction Protection

By default, DataJoint wraps the `populate` function in a transaction to ensure
data integrity (see
[Transactions](https://docs.datajoint.io/python/definition/05-Transactions.html)).

This can cause issues when populating large tables if another user attempts to
declare/modify a table while the transaction is open (see
[issue #1030](https://github.com/LorenFrankLab/spyglass/issues/1030) and
[DataJoint issue #1170](https://github.com/datajoint/datajoint-python/issues/1170)).

**NOTE:** Setting `_use_transaction = False` on a table class is deprecated. The
recommended replacement is the tri-part make pattern (`make_fetch`,
`make_compute`, `make_insert`), which keeps the database insert inside a
transaction while allowing long computations to run without holding a lock. See
[Populate and Long-Running Computations](./Populate.md) for a migration guide.

## Immutable Parameter Rows

`ImmutableParamsLookup` protects a parameter `Lookup` table from in-place edits.
Downstream rows refer to a parameter row by name, so new content under the same
name silently changes what those rows mean. `update1` and
`insert(..., replace=True)` raise `ImmutableRowError`. To change parameters,
insert a new named row.

```python
import datajoint as dj

from spyglass.utils import SpyglassMixin
from spyglass.utils.mixins.immutable import ImmutableParamsLookup

schema = dj.schema("my_schema")


@schema
class MyParams(SpyglassMixin, ImmutableParamsLookup, dj.Lookup):
    definition = """
    params_name: varchar(32)
    ---
    params: blob
    """
```

The mixin goes after `SpyglassMixin` and before `dj.Lookup`. On a part table,
put it before `SpyglassMixinPart`, which already ends in `dj.Part`. A class that
lists the mixin after its DataJoint tier raises `TypeError` when it is defined,
because the guard would never run.

For a maintenance edit of a row that nothing references yet, pass
`allow_param_mutation=True` to `update1`. `insert(replace=True)` has no escape
hatch.

## Factory-Only Masters

`FactoryOnlyMaster` is for a master whose rows must be inserted together with
their parts by a factory classmethod. A direct insert could leave a master
without its parts, and an in-place edit changes what existing parts and
downstream rows reference. Direct `insert` and `insert1` raise
`UnsupportedDirectInsertError`, and `update1` raises `ImmutableRowError`. Set
`_factory_create_call` to name the factory in these messages.

```python
from spyglass.utils import SpyglassMixin, SpyglassMixinPart
from spyglass.utils.mixins.immutable import FactoryOnlyMaster


@schema
class MyGroup(SpyglassMixin, FactoryOnlyMaster, dj.Manual):
    _factory_create_call = "MyGroup.create_group()"

    definition = """
    group_name: varchar(32)
    """

    class Member(SpyglassMixinPart):
        definition = """
        -> master
        -> MyMember
        """

    @classmethod
    def create_group(cls, group_name, member_keys):
        with cls.connection.transaction:
            cls.insert1({"group_name": group_name}, allow_direct_insert=True)
            cls.Member.insert(
                [{"group_name": group_name, **key} for key in member_keys]
            )
```

As with `ImmutableParamsLookup`, the mixin goes after `SpyglassMixin` and before
`dj.Manual`, and the wrong order raises `TypeError`. To also block direct
inserts into a part, add it to the part, before `SpyglassMixinPart`.

The factory passes `allow_direct_insert=True` to reach the table. Pass it
yourself, or `allow_master_mutation=True` to `update1`, only for a deliberate
maintenance or test bypass.
