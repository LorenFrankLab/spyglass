# Populate and Long-Running Computations

## Why

DataJoint wraps each `populate` call in a database transaction. This protects
data integrity, but it also holds a table lock for the entire duration of the
computation. For analyses that take seconds, this is fine. For analyses that
take minutes or hours (spike sorting, LFP filtering, decoding), the open
transaction blocks other users from modifying related tables — even for
unrelated sessions.

The old workaround was to set `_use_transaction = False` on the table class.
This bypassed the transaction wrapper entirely, which removed the lock but also
removed the data-integrity guarantees. It is now deprecated.

## What: tri-part make

The replacement is the **tri-part make** pattern: split the monolithic `make`
method into three methods with explicit responsibilities.

| Method                   | Responsibility                   | DB access  |
| ------------------------ | -------------------------------- | ---------- |
| `make_fetch(key)`        | Read inputs from upstream tables | Read only  |
| `make_compute(key, ...)` | Run the computation              | None       |
| `make_insert(key, ...)`  | Write results to the database    | Write only |

Spyglass's `populate` calls these three methods in sequence. `make_fetch` and
`make_compute` run outside the transaction; `make_insert` runs inside one. The
long computation no longer holds a lock, but the database write is still atomic.

A table uses the tri-part pattern as soon as it defines these three methods
instead of overriding `make`. No class attribute switches it on.

**`make_fetch` runs twice.** DataJoint calls it once before the transaction and
again inside it, then compares a hash of the two results to detect upstream
changes during the computation. So the transaction still covers one full read
plus the insert — which is why each key logs its `make_fetch` messages twice.
That read is short next to the computation the split moves out, but it is not
free: keep `make_fetch` cheap, deterministic, and free of side effects.

## How

```python
import datajoint as dj
from spyglass.utils import SpyglassMixin

schema = dj.schema("my_schema")


@schema
class MyHeavyTable(SpyglassMixin, dj.Computed):
    definition = """
    -> UpstreamTable
    ---
    result: float
    """

    # Only needed if make_compute spawns its own child processes. See below.
    _parallel_make = True

    def make_fetch(self, key):
        """Read inputs. No database writes allowed here."""
        data = (UpstreamTable & key).fetch1("raw_data")
        params = (ParameterTable & key).fetch1("params")
        return [data, params]

    def make_compute(self, key, data, params):
        """Run the computation. No database access allowed here."""
        result = heavy_analysis(data, params)  # can take minutes
        return [{"result": result}]

    def make_insert(self, key, insert_dict):
        """Write results. Runs inside a transaction."""
        self.insert1(dict(key, **insert_dict))
```

**Rules:**

1. `make_fetch` must only read — no inserts, updates, or deletes.
2. `make_fetch` must be deterministic: the same key always returns the same
    data.
3. `make_compute` must not access the database at all.
4. `make_insert` is the only method that writes to the database.
5. Each method returns a list or tuple; the next method receives those values as
    positional arguments after `key`.
6. `make_compute` must not return `None`. DataJoint tests the result against
    `None` to decide whether to compute, so a `None` return computes a second
    time — inside the transaction — and then skips `make_insert`. Return `[]`
    when there is nothing to pass along.

### Named results (optional)

A method can return a `NamedTuple` in place of a list. DataJoint still unpacks
it by position, so the field order must match the next method's parameters after
`key`. The return site names each value, and the annotation states what the
method returns:

```python
from typing import NamedTuple


class MyTableFetched(NamedTuple):
    data: np.ndarray
    params: dict


class MyTableComputed(NamedTuple):
    result: dict


class MyTable(SpyglassMixin, dj.Computed):
    def make_fetch(self, key) -> MyTableFetched:
        return MyTableFetched(
            data=(UpstreamTable & key).fetch1("raw_data"),
            params=(ParameterTable & key).fetch1("params"),
        )

    def make_compute(self, key, data, params) -> MyTableComputed:
        return MyTableComputed(result=heavy_analysis(data, params))

    def make_insert(self, key, result):
        self.insert1(dict(key, **result))
```

## Files written in `make_compute`

A file `make_compute` writes is on disk before `make_insert` registers it. If
the populate then fails (the second `make_fetch` differs, or `make_insert`
raises), the file is left behind with no row. To remove it, define
`_staged_outputs`, which maps a `make_compute` result to what it wrote:

```python
from spyglass.utils.mixins.populate import StagedOutputs


class MyTable(SpyglassMixin, dj.Computed):
    def _staged_outputs(self, computed):
        analysis_file_name, results_path = computed
        return StagedOutputs(
            analysis_file_names=(analysis_file_name,),  # AnalysisNwbfile names
            paths=(results_path,),  # other files or folders
        )
```

With a [named result](#named-results-optional), read the fields by name:
`computed.analysis_file_name`.

Only list outputs unique to this attempt: they are deleted if the populate does
not succeed. Outputs are kept once `make_insert` returns, so a failed commit
after it, or a killed process, can still leave a file behind.

## Several jobs populating the same key

A tri-part `make_compute` runs outside the transaction, so two jobs that
populate the same key at once both compute it, and the second insert is refused.
`populate(reserve_jobs=True)` already prevents this: a job skips a key another
job reserved. For a slow table that is also populated without `reserve_jobs`,
set `_populate_key_lock = True`:

```python
class MyHeavyTable(SpyglassMixin, dj.Computed):
    _populate_key_lock = True
```

Each job then takes a MySQL named lock on the table and key before computing. A
job that finds the lock taken:

- without `reserve_jobs`, logs that it is waiting, then skips the key once the
    other job has populated it;
- with `reserve_jobs=True`, logs that it is skipping the key and moves to the
    next one. The other job may still be computing that key when `populate`
    returns, and if that job fails the key stays unpopulated until the next
    `populate`.

The lock is best effort. On a database error, or when a waiting job has waited 8
hours, the populate goes ahead without it. The session holds the lock, so a
dropped session releases it.

`populate_key_lock(table, key)` takes the same lock in other code that must not
run alongside a populate of that key in another session. It yields `True` only
when the lock was taken, so check the value.

## `_parallel_make`

`_parallel_make = True` is unrelated to the tri-part split. It only takes effect
when `populate(processes=N)` is called with `N > 1`, where it swaps DataJoint's
daemonic worker pool for a non-daemonic one. Set it when the computation spawns
child processes of its own — a daemonic process cannot, so without the flag
those populates fail. Leave it off otherwise. The flag is independent of the
make pattern; a `dj.Manual` table sets it in `spikesorting/v1/recording.py`.

For a detailed walkthrough with a real Spyglass table, see
[Custom Pipelines — Make Method](../ForDevelopers/CustomPipelines.md#make-method).

## Migration from `_use_transaction = False`

If your table currently sets `_use_transaction = False`, Spyglass emits a
deprecation warning once per table per Python process and falls back to the old
no-transaction behavior. Migrate by removing the attribute and splitting your
`make` into three methods.

#### Before

```python
@schema
class MyHeavyTable(SpyglassMixin, dj.Computed):
    definition = """
    -> UpstreamTable
    ---
    result: float
    """

    _use_transaction = False  # deprecated — remove this

    def make(self, key):
        # step 1: fetch
        data = (UpstreamTable & key).fetch1("raw_data")
        params = (ParameterTable & key).fetch1("params")

        # step 2: compute (long-running, holds no lock under old pattern)
        result = heavy_analysis(data, params)

        # step 3: insert
        self.insert1(dict(key, result=result))
```

#### After

```python
@schema
class MyHeavyTable(SpyglassMixin, dj.Computed):
    definition = """
    -> UpstreamTable
    ---
    result: float
    """

    # Splitting `make` is what replaces `_use_transaction = False`. Add
    # `_parallel_make = True` only if make_compute spawns child processes.

    def make_fetch(self, key):
        data = (UpstreamTable & key).fetch1("raw_data")
        params = (ParameterTable & key).fetch1("params")
        return [data, params]

    def make_compute(self, key, data, params):
        result = heavy_analysis(data, params)
        return [{"result": result}]

    def make_insert(self, key, insert_dict):
        self.insert1(dict(key, **insert_dict))
```

**NOTE:** The deprecation warning is triggered by the `_use_transaction = False`
class attribute — not by calling `populate` with `use_transaction=False` as a
keyword argument. The keyword argument is still a supported way to override
transaction behavior at call time. The warning is logged once per table per
Python process; the logged identifier in `ActivityLog` takes the form
`no_transact:<full_table_name>` (truncated to 64 characters).
