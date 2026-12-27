"""Queries and checks shared by the tables of the LFP v2 pipeline."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from uuid import UUID, uuid4

import datajoint as dj
import numpy as np
import pandas as pd

from spyglass.common.common_ephys import Electrode
from spyglass.common.common_interval import Interval, IntervalList
from spyglass.common.common_nwbfile import AnalysisNwbfile
from spyglass.common.common_session import Session
from spyglass.lfp.lfp_electrode import LFPElectrodeGroup
from spyglass.lfp.v2.filtering import (
    FilterPlan,
    check_filter_edges,
    plan_filter,
)
from spyglass.lfp.v2.plotting import plot_filter_response
from spyglass.lfp.v2.sources import series_electrode_ids

# Interval lists named in a message.
_MAX_NAMES = 20


@contextmanager
def naming_row(table_name: str, key: Mapping) -> Iterator[None]:
    """Start the message of any ``ValueError`` raised inside with the row."""
    try:
        yield
    except ValueError as err:
        raise ValueError(f"{table_name} row {dict(key)}: {err}") from err


class CheckedRowsMixin:
    """Check and compare the rows of a parameter table when inserting them.

    List it before ``SpyglassParams``, which refuses to change stored rows. The
    table has one primary key attribute, the name. It must set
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
            Passed to ``SpyglassParams.insert``.

        Raises
        ------
        ValueError
            If a row is incomplete or not valid, if its name is already used
            for different values, or with ``replace=True``.
        """
        super().insert(self._new_rows(rows, ignore_extra_fields), **kwargs)

    def _new_rows(self, rows, ignore_extra_fields: bool) -> list[dict]:
        """Check rows as ``insert`` does, and leave out the stored ones."""
        columns = self.heading.names
        (name_column,) = self.primary_key
        if isinstance(rows, pd.DataFrame):
            # As DataJoint does: a fetched frame has its key in the index.
            if rows.index.names != [None]:
                rows = rows.reset_index()
            rows = rows.to_records(index=False)

        new_rows = {}
        for row in rows:
            row = _row_to_dict(row, columns)
            missing = [c for c in columns if c not in row]
            unknown = [c for c in row if c not in columns]
            if missing or (unknown and not ignore_extra_fields):
                raise ValueError(
                    f"{type(self).__name__} needs the columns {columns}. This "
                    f"row lacks {missing} and has unknown {unknown}: {row}"
                )
            name = row[name_column]
            with naming_row(type(self).__name__, {name_column: name}):
                row = self._check_row({c: row[c] for c in columns})
                same_name = str(name).casefold()
                stored = new_rows.get(same_name) or _fetch_row(self, name)
                if stored is None:
                    new_rows[same_name] = row
                elif {**stored, name_column: name} != row:
                    raise ValueError(
                        f"this name is already used for {stored}. Insert the "
                        "new values under a new name"
                    )
        return list(new_rows.values())


class FilterParamsMixin(CheckedRowsMixin):
    """Parameter table of a filter and its output rate.

    It must set ``_edge_columns``, the columns of the frequencies in the order
    of ``design_filter``, and ``_usual_rate``, the rate in Hz of the data that
    it is mostly used for. If ``target_sampling_rate`` can be NULL, None keeps
    the rate of the data.
    """

    _edge_columns: tuple[str, ...]
    _usual_rate: float

    @classmethod
    def design(cls, params: Mapping, sampling_rate: float) -> FilterPlan:
        """Design the filter of a row for data at a rate, in Hz."""
        return plan_filter(
            cls._get_edges(params),
            sampling_rate,
            params["target_sampling_rate"],
        )

    def plot_response(self, sampling_rate: float | None = None):
        """Draw what the filter of one row keeps and how far it reaches.

        Parameters
        ----------
        sampling_rate : float, optional
            Rate of the data to filter, in Hz. By default 30 kHz for the raw
            data of ``LFPParams``, and 1 kHz for the LFP of ``LFPBandParams``.

        Returns
        -------
        matplotlib.figure.Figure
            Gain by frequency, and coefficients by time with the edge margin.
        """
        self.ensure_single_entry()
        row = self.fetch1()
        return plot_filter_response(
            self._get_edges(row),
            self._usual_rate if sampling_rate is None else sampling_rate,
            row[self.primary_key[0]],
        )

    @classmethod
    def _get_edges(cls, params: Mapping) -> list[float]:
        """Frequencies of a row, as ``design_filter`` needs them."""
        return [params[column] for column in cls._edge_columns]

    def _check_row(self, row: dict) -> dict:
        """Return the row with its values as floats, or raise."""
        rate_is_optional = self.heading["target_sampling_rate"].nullable
        values = {c: v for c, v in row.items() if c not in self.primary_key}
        has_no_rate = rate_is_optional and row["target_sampling_rate"] is None
        if has_no_rate:
            del values["target_sampling_rate"]
        try:
            values = {column: float(value) for column, value in values.items()}
        except (TypeError, ValueError) as err:
            raise ValueError(
                f"each value must be a number, not {values}"
            ) from err
        check_filter_edges(self._get_edges(values))
        if not has_no_rate and not 0 < values["target_sampling_rate"] < np.inf:
            raise ValueError(
                "target_sampling_rate must be positive, in Hz"
                + (", or None" if rate_is_optional else "")
            )
        if not 0 <= values["min_segment_s"] < np.inf:
            raise ValueError("min_segment_s must be 0 or more seconds")
        return {**row, **values}


def _row_to_dict(row, columns: list[str]) -> dict:
    """Give a row in any form that ``insert`` accepts as a dictionary."""
    if isinstance(row, Mapping):
        return dict(row)
    if isinstance(row, np.void):
        # These hold a missing number as NaN.
        return {
            name: (
                None
                if isinstance(row[name], float) and np.isnan(row[name])
                else row[name]
            )
            for name in row.dtype.names
        }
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
    """
    if set(key) != set(table.primary_key):
        raise ValueError(
            f"{type(table).__name__} needs exactly {table.primary_key}, not "
            f"{list(key)}"
        )
    return use_stored_names(table, {c: key[c] for c in table.primary_key})


def fetch_params(table: type[dj.Table], name: str) -> dict:
    """Fetch the row of a parameter table by name, or raise."""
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
    """Return the name of a session as it is stored, or raise."""
    session = Session & {"nwb_file_name": nwb_file_name}
    if not session:
        raise ValueError(
            f"session '{nwb_file_name}' does not exist. Choose an "
            "nwb_file_name from Session, which ends in '_.nwb', or add the "
            "file with insert_sessions"
        )
    return session.fetch1("nwb_file_name")


def fetch_group_electrodes(group_key: Mapping) -> dict[int, bool]:
    """Fetch the electrodes of an LFP electrode group, or raise if it has none.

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


def insert_valid_times(
    nwb_file_name: str, prefix: str, valid_times: np.ndarray
) -> dict:
    """Store the valid times of a result under a new name.

    Parameters
    ----------
    nwb_file_name : str
        Session of the result.
    prefix : str
        Start of the name, which says what the times are for.
    valid_times : np.ndarray, shape (n_valid, 2)
        In seconds.

    Returns
    -------
    dict
        Primary key of the row in ``IntervalList``.
    """
    # A name made from the key of the result would clash with the interval that
    # stays behind when an earlier result is deleted.
    interval_key = {
        "nwb_file_name": nwb_file_name,
        "interval_list_name": f"{prefix}_{uuid4()}",
    }
    IntervalList.insert1(
        {**interval_key, "valid_times": valid_times, "pipeline": "lfp_v2"}
    )
    return interval_key


def get_analysis_path(analysis_file_name: str) -> str:
    """Look up the path of an analysis file, which may not be on disk."""
    # Without from_schema, each lookup reads the whole file for a checksum.
    return AnalysisNwbfile.get_abs_path(analysis_file_name, from_schema=True)


def fetch_valid_times(row: Mapping) -> np.ndarray:
    """Fetch the valid times that a row of a result table refers to.

    Parameters
    ----------
    row : mapping
        Has ``nwb_file_name`` and ``interval_list_name``. May have more fields.

    Returns
    -------
    np.ndarray, shape (n_valid, 2)
        In seconds.
    """
    interval_key = {k: row[k] for k in ("nwb_file_name", "interval_list_name")}
    return (IntervalList & interval_key).fetch1("valid_times")


def fetch_times(nwb_file_name: str, interval_list_name: str) -> Interval:
    """Fetch an interval list, or raise if it does not exist or is empty."""
    session_key = {"nwb_file_name": nwb_file_name}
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
    """
    return (
        f"the {source} row of this LFP was deleted, but not its entry in "
        "LFPOutput. Delete the entry, and anything still attached to it, with "
        f"(LFPOutput & {{'merge_id': '{merge_id}'}}).super_delete()"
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
            f"Electrode group {group_key} changed after its LFP was made: "
            f"electrodes {in_lfp} then, {in_group} now. Put the new set in a "
            "group with a new name, or delete the LFP and populate it again"
        )
