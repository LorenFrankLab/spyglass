"""Checks shared by the tables of the LFP v2 pipeline."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from uuid import UUID

import datajoint as dj
import numpy as np
import pandas as pd

from spyglass.common.common_ephys import Electrode
from spyglass.common.common_interval import Interval, IntervalList
from spyglass.common.common_session import Session
from spyglass.lfp.lfp_electrode import LFPElectrodeGroup
from spyglass.lfp.v2.sources import series_electrode_ids

# Interval lists named in a message.
_MAX_NAMES = 20


@contextmanager
def naming_row(table_name: str, key: Mapping) -> Iterator[None]:
    """Start the message of any ``ValueError`` raised inside with the row.

    Parameters
    ----------
    table_name : str
        Name of the table the row belongs to.
    key : mapping
        Primary key of the row.
    """
    try:
        yield
    except ValueError as err:
        raise ValueError(f"{table_name} row {dict(key)}: {err}") from err


class FixedRowsMixin:
    """Rules for a parameter table whose stored rows never change.

    The table has one primary key attribute, the name. It must set
    ``_default_rows``, a list of tuples in column order, and ``_check_row``,
    which takes a complete row and returns the values to store or raises
    ``ValueError``.
    """

    _default_rows: list[tuple]
    _check_row: Callable[[dict], dict]

    @classmethod
    def insert_default(cls) -> None:
        """Insert the shipped rows, keeping any that are already stored."""
        (name_column,) = cls.primary_key
        cls().insert(
            [
                row
                for row in cls._default_rows
                if not cls() & {name_column: row[0]}
            ]
        )

    def insert(
        self, rows, *, ignore_extra_fields: bool = False, **kwargs
    ) -> None:
        """Check rows, then insert those that are not stored yet.

        Parameters
        ----------
        rows : iterable
            Rows as dictionaries, numpy records or sequences in column order,
            or a DataFrame.
        ignore_extra_fields : bool, optional
            Drop fields that are not columns instead of raising.
        **kwargs
            Passed to ``datajoint.Table.insert``.

        Raises
        ------
        ValueError
            If a row is incomplete or not valid, or if its name is already used
            for different values.
        """
        super().insert(
            new_parameter_rows(
                self, rows, self._check_row, ignore_extra_fields
            ),
            **kwargs,
        )

    def update1(self, row) -> None:
        """Refuse to change a stored row, which existing results depend on."""
        raise NotImplementedError(
            f"{type(self).__name__} rows cannot be changed. Insert the new "
            f"values under a new name instead of {row}"
        )


def new_parameter_rows(
    table: dj.Table,
    rows: Iterable,
    check_row: Callable[[dict], dict],
    ignore_extra_fields: bool = False,
) -> list[dict]:
    """Check parameter rows and leave out those that are already stored.

    Parameters
    ----------
    table : dj.Table
        Parameter table with one primary key attribute, the name.
    rows : iterable
        Rows as dictionaries, numpy records or sequences in column order, or a
        DataFrame.
    check_row : callable
        Takes a row with every column of ``table`` and returns the values to
        store. Raises ``ValueError`` if they are not valid.
    ignore_extra_fields : bool, optional
        Drop fields that are not columns instead of raising.

    Returns
    -------
    list of dict
        Rows to insert.

    Raises
    ------
    ValueError
        If a row lacks a column, has an unknown one or is not valid, or if its
        name is already used for different values.
    """
    columns = table.heading.names
    (name_column,) = table.primary_key
    if isinstance(rows, pd.DataFrame):
        rows = rows.to_dict("records")

    new_rows = {}
    for row in rows:
        row = _row_to_dict(row, columns)
        missing = [c for c in columns if c not in row]
        unknown = [c for c in row if c not in columns]
        if missing or (unknown and not ignore_extra_fields):
            raise ValueError(
                f"{type(table).__name__} needs the columns {columns}. This row "
                f"lacks {missing} and has unknown {unknown}: {row}"
            )
        name = row[name_column]
        with naming_row(type(table).__name__, {name_column: name}):
            row = check_row({c: row[c] for c in columns})
            same_name = str(name).casefold()
            stored = new_rows.get(same_name) or _fetch_row(table, name)
            if stored is None:
                new_rows[same_name] = row
            elif {**stored, name_column: name} != row:
                raise ValueError(
                    f"this name is already used for {stored}. Insert the new "
                    "values under a new name"
                )
    return list(new_rows.values())


def _row_to_dict(row, columns: list[str]) -> dict:
    """Give a row in any form that ``insert`` accepts as a dictionary."""
    if isinstance(row, Mapping):
        return dict(row)
    if isinstance(row, np.void):
        return {name: row[name] for name in row.dtype.names}
    if len(row) != len(columns):
        raise ValueError(f"Expected {len(columns)} values {columns}, not {row}")
    return dict(zip(columns, row))


def _fetch_row(table: dj.Table | type[dj.Table], name: str) -> dict | None:
    """Fetch the stored row with this name, if there is one."""
    found = (table & {table.primary_key[0]: name}).fetch(as_dict=True)
    return found[0] if found else None


def use_stored_names(table: dj.Table, key: Mapping) -> dict:
    """Spell the names in a key as they are stored.

    MySQL ignores case when it compares names. Python does not, and neither
    does the hash of a key that becomes a ``merge_id``.

    Parameters
    ----------
    table : dj.Table
        Table that the key is for. The row need not exist.
    key : mapping
        Its whole primary key.

    Returns
    -------
    dict
        The key of the row if it is stored. Otherwise each name is spelled as
        in the table it comes from, and left as it is if that has none.
    """
    key = dict(key)
    itself = dj.FreeTable(table.connection, table.full_table_name)
    parents = table.parents(
        primary=True, as_objects=True, foreign_key_info=True
    )
    for source, columns in [
        *((parent, link["attr_map"]) for parent, link in parents),
        (itself, {column: column for column in key}),
    ]:
        stored = (
            source & {theirs: key[ours] for ours, theirs in columns.items()}
        ).fetch("KEY")
        if stored:
            key.update({c: stored[0][theirs] for c, theirs in columns.items()})
    return key


def is_same_name(name: str, other: str) -> bool:
    """Compare names as MySQL does, ignoring case."""
    return name.casefold() == other.casefold()


def check_key_fields(table: dj.Table, key: Mapping) -> dict:
    """Return a key in column order if it has exactly the primary key fields.

    Its names are spelled as they are stored.

    Parameters
    ----------
    table : dj.Table
        Table that the key is for.
    key : mapping

    Returns
    -------
    dict

    Raises
    ------
    ValueError
        If ``key`` has missing or unknown fields.
    """
    if set(key) != set(table.primary_key):
        raise ValueError(
            f"{type(table).__name__} needs exactly {table.primary_key}, not "
            f"{list(key)}"
        )
    return use_stored_names(table, {c: key[c] for c in table.primary_key})


def fetch_params(table: type[dj.Table], name: str) -> dict:
    """Fetch the row of a parameter table with this name.

    Parameters
    ----------
    table : type of dj.Table
        Parameter table with one primary key attribute, the name.
    name : str

    Returns
    -------
    dict

    Raises
    ------
    ValueError
        If there is no such row.
    """
    row = _fetch_row(table, name)
    if row is None:
        names = table().fetch(table.primary_key[0], log_export=False)
        choose = (
            f"Choose one of {list(names)}, or insert"
            if len(names)
            else "Insert"
        )
        raise ValueError(
            f"{table.__name__} has no parameters named '{name}'. {choose} the "
            f"shipped ones with {table.__name__}.insert_default()"
        )
    return row


def check_session(nwb_file_name: str) -> str:
    """Raise if a session does not exist.

    Parameters
    ----------
    nwb_file_name : str
        Name of the session.

    Returns
    -------
    str
        The name as it is stored.

    Raises
    ------
    ValueError
        If ``Session`` has no such row.
    """
    session = Session & {"nwb_file_name": nwb_file_name}
    if not session:
        raise ValueError(
            f"session '{nwb_file_name}' does not exist. Choose an "
            "nwb_file_name from Session, which ends in '_.nwb', or add the "
            "file with insert_sessions"
        )
    return session.fetch1("nwb_file_name")


def fetch_group_electrodes(group_key: Mapping) -> dict[int, bool]:
    """Fetch the electrodes of an LFP electrode group.

    Parameters
    ----------
    group_key : mapping
        ``nwb_file_name`` and ``lfp_electrode_group_name``. May have more
        fields.

    Returns
    -------
    dict of int to bool
        Whether each electrode is marked as bad, in increasing order of
        electrodes.

    Raises
    ------
    ValueError
        If the group does not exist or has no electrodes.
    """
    session_key = {"nwb_file_name": group_key["nwb_file_name"]}
    name = group_key["lfp_electrode_group_name"]
    group = LFPElectrodeGroup & {
        **session_key,
        "lfp_electrode_group_name": name,
    }
    if not group:
        names = (LFPElectrodeGroup & session_key).fetch(
            "lfp_electrode_group_name", log_export=False
        )
        choose = (
            f"which has {list(names)}. Choose one of those, or make"
            if len(names)
            else "which has no LFP electrode groups yet. Make"
        )
        raise ValueError(
            f"the LFP electrode group '{name}' does not exist in this "
            f"session, {choose} it with "
            "LFPElectrodeGroup.create_lfp_electrode_group("
            f"nwb_file_name='{session_key['nwb_file_name']}', "
            f"group_name='{name}', electrode_list=[...]), using electrodes "
            "from describe_lfp_electrodes"
        )
    # Restricted before the join, because an export logs what was joined.
    members = (LFPElectrodeGroup.LFPElectrode & group.fetch1("KEY")) * (
        Electrode & session_key
    )
    electrodes = {
        int(electrode): bad_channel == "True"
        for electrode, bad_channel in zip(
            *members.fetch(
                "electrode_id", "bad_channel", order_by="electrode_id"
            )
        )
    }
    if not electrodes:
        raise ValueError(
            f"the LFP electrode group '{name}' has no electrodes. Delete it "
            "and make it again with "
            "LFPElectrodeGroup.create_lfp_electrode_group"
        )
    return electrodes


def fetch_times(session_key: Mapping, interval_list_name: str) -> Interval:
    """Fetch an interval list that has at least one interval.

    Parameters
    ----------
    session_key : mapping
        ``nwb_file_name`` of the session.
    interval_list_name : str
        Name of the interval list.

    Returns
    -------
    Interval

    Raises
    ------
    ValueError
        If the interval list does not exist or is empty.
    """
    # One restriction, because an export logs each one on its own.
    row = IntervalList & {
        **session_key,
        "interval_list_name": interval_list_name,
    }
    if not row:
        # Names that no pipeline made come first.
        names = (IntervalList & session_key).fetch(
            "interval_list_name",
            order_by="pipeline, interval_list_name",
            log_export=False,
        )
        others = len(names) - _MAX_NAMES
        raise ValueError(
            f"the interval list '{interval_list_name}' does not exist in this "
            f"session. Choose one of {list(names[:_MAX_NAMES])}"
            + (f" or the {others} others in IntervalList" if others > 0 else "")
        )
    times = row.fetch_interval()
    if len(times) == 0:
        raise ValueError(
            f"the interval list '{interval_list_name}' is empty. Choose "
            "another, or give it times"
        )
    return times


def leftover_entry_message(source: str, merge_id: UUID | str) -> str:
    """Say how to delete an entry of ``LFPOutput`` whose LFP was deleted.

    DataJoint leaves such entries when one delete reaches LFPs of two sources.

    Parameters
    ----------
    source : str
        Name of the part table that the entry belonged to.
    merge_id : UUID or str
        Its ``merge_id``.

    Returns
    -------
    str
    """
    return (
        f"the {source} row of this LFP was deleted, but its entry in LFPOutput "
        "was left behind. Delete the entry, and anything still attached to it, "
        f"with (LFPOutput & {{'merge_id': '{merge_id}'}}).super_delete()"
    )


def check_electrode_group(lfp_key: Mapping, lfp_series) -> None:
    """Raise if the electrode group of an LFP changed after it was made.

    Electrodes can be added to a group that is already in use, and its name
    then no longer says which electrodes the stored LFP has.

    Parameters
    ----------
    lfp_key : mapping
        Key of the LFP, with ``nwb_file_name`` and
        ``lfp_electrode_group_name``.
    lfp_series : pynwb.ecephys.ElectricalSeries
        The stored LFP.

    Raises
    ------
    ValueError
        If the group and the stored LFP have different electrodes.
    """
    group_key = {
        k: lfp_key[k] for k in ("nwb_file_name", "lfp_electrode_group_name")
    }
    in_group = (LFPElectrodeGroup.LFPElectrode & group_key).fetch(
        "electrode_id"
    )
    in_group = sorted(int(e) for e in in_group)
    in_lfp = sorted(int(e) for e in series_electrode_ids(lfp_series))
    if in_group != in_lfp:
        raise ValueError(
            f"Electrode group {group_key} changed after its LFP was made: it "
            f"now has electrodes {in_group}, but the LFP has {in_lfp}. Put the "
            "new set in a group with a new name, using "
            "LFPElectrodeGroup.create_lfp_electrode_group, or delete the LFP "
            "and populate it again"
        )
