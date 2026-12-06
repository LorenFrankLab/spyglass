# Merge Tables

## Why

A pipeline may diverge when we want to process the same data in different ways.
Merge Tables allow us to join divergent pipelines together, and unify downstream
processing steps. For a more in depth discussion, please refer to
[this notebook](https://github.com/ttngu207/db-programming-with-datajoint/blob/master/notebooks/pipelines_merging_design_master_part.ipynb)
and related discussions
[here](https://github.com/datajoint/datajoint-python/issues/151) and
[here](https://github.com/LorenFrankLab/spyglass/issues/469).

## Version Support Policy

Pipelines are periodically rewritten as new major versions — for example,
`SpikeSortingV0` and `SpikeSortingV1` today, with `PositionV2` and
`SpikeSortingV2` anticipated. Merge Tables (e.g., `PositionOutput`,
`SpikeSortingOutput`) are what let the old and new versions coexist and be
queried interchangeably while users migrate.

When a new version `VX` is released, the previous version `VX-1` is supported as
follows:

- **Installation**: `VX-1` is no longer supported for installation once `VX` is
    released.
- **Data access**: Data generated with `VX-1` will always remain accessible. Use
    it with caution after 12 months, as it will no longer reflect ongoing
    improvements to the pipeline.
- **Bug fixes**: After 12 months, the Spyglass team no longer issues bug fixes
    for `VX-1`. Affected users are welcome to submit a pull request.
- **Insert tools**: After 12 months, the tools used to insert new `VX-1` entries
    are removed. Fetch methods are retained so that existing data remains
    accessible.

## What

A Merge Table is fundamentally a master table with one part for each divergent
pipeline. By convention...

1. The master table has one primary key, `merge_id`, a
    [UUID](https://en.wikipedia.org/wiki/Universally_unique_identifier), and
    one secondary attribute, `source`, which gives the part table name. Both
    are managed with the custom `insert` function of this class.

2. Each part table has inherits the final table in its respective pipeline, and
    shares the same name as this table.

```python
from spyglass.utils.dj_merge_tables import _Merge


@schema
class MergeOutput(_Merge):
    definition = """
    merge_id: uuid
    ---
    source: varchar(32)
    """

    class One(dj.Part):
        definition = """
        -> master
        ---
        -> One
        """

    class Two(dj.Part):
        definition = """
        -> master
        ---
        -> Two
        """
```

![Merge diagram](../images/merge_diagram.png)

By convention, Merge Tables have been named with the pipeline name plus `Output`
(e.g., `LFPOutput`, `PositionOutput`). Using the underscore alias for this class
allows us to circumvent a DataJoint protection that interprets the class as a
table itself.

## How

### Merging

The Merge class in Spyglass's utils is a subclass of DataJoint's
[Manual Table](https://datajoint.com/docs/core/design/tables/tiers/#data-entry-lookup-and-manual)
and adds functions to make the awkwardness of part tables more manageable. These
functions are described in the [API section](../api/utils/dj_merge_tables.md),
under `utils.dj_merge_tables`.

### Restricting

In short: restrict Merge Tables with arguments, not the `&` operator.

- Normally: `Table & "field='value'"`
- Instead: `MergeTable.merge_view(restriction="field='value'"`).

_Caution_. The `&` operator may look like it's working when using `dict`, but
this is because invalid keys will be ignored. `Master & {'part_field':'value'}`
is equivalent to `Master` alone
([source](https://docs.datajoint.org/python/queries/06-Restriction.html#restriction-by-a-mapping)).

When provided as arguments, methods like `merge_get_part` and `merge_get_parent`
will override the permissive treatment of mappings described above to only
return relevant tables.

`fetch_nwb` follows the same rule. Pass attributes of the source tables as the
argument. The table's own restriction still applies.

```python
# Selects the file of this sorting
SpikeSortingOutput().fetch_nwb({"sorting_id": sorting_id})

# Do not do this: the `&` drops `sorting_id`, so every row is selected
(SpikeSortingOutput & {"sorting_id": sorting_id}).fetch_nwb()
```

Only attributes in a source table's own definition can be used. For example,
`CurationV1` has `sorting_id` but not `nwb_file_name`, which belongs to a table
upstream of it. A source that lacks a named attribute matches none of its rows,
and a warning names that source. For upstream attributes, first find the merge
ids, for example with `SpikeSortingOutput().get_restricted_merge_ids(key)`.

A restriction that selects rows from more than one source raises an error. Pass
`multi_source=True` to fetch from all of them. With `return_merge_ids=True`,
`fetch_nwb` also returns the `merge_id` of each file. A dict key that no source
has raises an error. A string is one clause: write an OR across sources as a
list of dicts.

### Building Downstream

A downstream analysis will ideally be able to use all diverget pipelines
interchangeably. If there are parameters that may be required for downstream
processing, they should be included in the final table of the pipeline. In the
example above, both `One` and `Two` might have a secondary key `params`. A
downstream Computed table could do the following:

```python
def make(self, key):
    try:
        params = MergeTable.merge_get_parent(restriction=key).fetch("params")
    except DataJointError:
        params = default_params
    processed_data = self.processing_func(key, params)
```

Note that the `try/except` above catches a possible error in the event `params`
is not present in the parent.

## Example

For example usage, see our Merge Table notebook.
