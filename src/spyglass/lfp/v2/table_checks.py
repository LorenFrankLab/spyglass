"""Checks shared by the tables of the LFP v2 pipeline."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager

import datajoint as dj
import numpy as np
import pandas as pd

from spyglass.lfp.lfp_electrode import LFPElectrodeGroup
from spyglass.lfp.v2.sources import series_electrode_ids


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
            stored = new_rows.get(name) or _fetch_row(table, name)
            if stored is None:
                new_rows[name] = row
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


def _fetch_row(table: dj.Table, name: str) -> dict | None:
    """Fetch the stored row with this name, if there is one."""
    found = (table & {table.primary_key[0]: name}).fetch(as_dict=True)
    return found[0] if found else None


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
