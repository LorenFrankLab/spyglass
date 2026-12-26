"""Tables that filter and downsample raw data to LFP."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from uuid import UUID, uuid4

import datajoint as dj
import numpy as np
import pandas as pd
import pynwb
from hdmf.backends.hdf5 import H5DataIO

from spyglass.common.common_ephys import Raw
from spyglass.common.common_interval import Interval, IntervalList
from spyglass.common.common_nwbfile import AnalysisNwbfile, Nwbfile
from spyglass.common.common_session import Session  # noqa: F401
from spyglass.lfp.lfp_electrode import LFPElectrodeGroup
from spyglass.lfp.v2.filtering import (
    check_filter_edges,
    describe_filter,
    design_filter,
    edge_margin_samples,
    filter_and_decimate,
    plan_decimation,
)
from spyglass.lfp.v2.plotting import plot_filter_response
from spyglass.lfp.v2.sources import make_source, series_electrode_ids
from spyglass.lfp.v2.table_checks import (
    FixedRowsMixin,
    check_electrode_group,
    check_key_fields,
    check_session,
    fetch_group_electrodes,
    fetch_params,
    fetch_times,
    leftover_entry_message,
    naming_row,
)
from spyglass.lfp.v2.time_segments import (
    bounds_to_times,
    check_raw_valid_times,
    find_segments,
    get_timestamps,
    plan_output,
)
from spyglass.lfp.v2.valid_times import lfp_valid_times
from spyglass.utils import SpyglassMixin
from spyglass.utils.nwb_helper_fn import get_electrode_indices

schema = dj.schema("lfp_v2")


@schema
class LFPParams(FixedRowsMixin, SpyglassMixin, dj.Lookup):
    """Lowpass filter and output rate of an LFP.

    The filter is described by its frequencies. Its coefficients are designed
    for the true rate of each recording. A stored row does not change: insert
    new values under a new name.
    """

    definition = """
    lfp_params_name: varchar(64)  # name of this set of values
    ---
    pass_hz: double               # frequencies up to this one are kept, in Hz
    stop_hz: double               # frequencies from this one on are removed, in Hz
    target_sampling_rate: double  # requested output rate, in Hz
    min_segment_s: double         # shorter stretches are left out of the valid times, in s
    """

    # The wider transition of the first row gives a shorter filter, which loses
    # less data at gaps. The second has the frequencies of v1's LFP 0-400 Hz.
    _default_rows = [
        ("lowpass_400_1khz", 400.0, 500.0, 1000.0, 1.0),
        ("v1_400_425_1khz", 400.0, 425.0, 1000.0, 1.0),
    ]

    @staticmethod
    def _check_row(row: dict) -> dict:
        """Return the row with its values as floats, or raise."""
        name = row.pop("lfp_params_name")
        try:
            values = {column: float(value) for column, value in row.items()}
        except (TypeError, ValueError) as err:
            raise ValueError(f"each value must be a number, not {row}") from err
        check_filter_edges((values["pass_hz"], values["stop_hz"]))
        if not 0 < values["target_sampling_rate"] < np.inf:
            raise ValueError("target_sampling_rate must be positive, in Hz")
        if not 0 <= values["min_segment_s"] < np.inf:
            raise ValueError("min_segment_s must be 0 or more seconds")
        return {"lfp_params_name": name, **values}

    def plot_response(self, sampling_rate: float = 30_000.0):
        """Draw what the filter of one row keeps and how far it reaches.

        Parameters
        ----------
        sampling_rate : float, optional
            Rate of the raw data, in Hz.

        Returns
        -------
        matplotlib.figure.Figure
            Gain by frequency, and coefficients by time with the edge margin.
        """
        self.ensure_single_entry()
        row = self.fetch1()
        return plot_filter_response(
            (row["pass_hz"], row["stop_hz"]),
            sampling_rate,
            row["lfp_params_name"],
        )


@schema
class LFPSelection(SpyglassMixin, dj.Manual):
    """Which electrodes and times to make an LFP from, and how."""

    definition = """
    -> LFPElectrodeGroup                                                  # the electrodes to filter
    -> IntervalList.proj(target_interval_list_name='interval_list_name')  # the times to keep
    -> LFPParams                                                          # the filter and output rate
    """

    @classmethod
    def insert_selection(cls, key: Mapping) -> dict:
        """Check a selection and insert it, unless it is already stored.

        Parameters
        ----------
        key : mapping
            ``nwb_file_name``, ``lfp_electrode_group_name``,
            ``target_interval_list_name`` and ``lfp_params_name``.

        Returns
        -------
        dict
            Primary key of the row, to restrict ``LFPV2.populate``.

        Raises
        ------
        ValueError
            If ``key`` has missing or unknown fields, if its parts do not exist
            or do not fit together, or if an LFP was made and its electrode
            group or its times changed since. What only shows in the raw file,
            such as NaN, is found by ``LFPV2.populate``.
        """
        key = check_key_fields(cls(), key)
        with naming_row(cls.__name__, key):
            *_, requested_times = _fetch_inputs(key)
            if made := LFPV2 & key:
                made.check_electrodes()
                made.check_times(requested_times)
        cls().insert1(key, skip_duplicates=True)
        return key


def _fetch_inputs(key: dict) -> list:
    """Fetch what is needed to make an LFP, and check that it fits together.

    Parameters
    ----------
    key : dict
        Primary key of ``LFPSelection``. The row need not exist.

    Returns
    -------
    params : dict
        Row of ``LFPParams``.
    raw_path : str
        Path of the raw NWB file.
    raw_object_id : str
        Object id of the raw series in that file.
    electrode_ids : list of int
        Electrodes of the group, in increasing order.
    raw_valid_times : np.ndarray, shape (n_raw_intervals, 2)
        Valid times stored for the raw series, in seconds.
    requested_times : np.ndarray, shape (n_intervals, 2)
        Target times that lie inside the raw valid times, in seconds.

    Raises
    ------
    ValueError
        If something is missing, if the target has no valid raw data, or if
        ``LFPOutput`` still has the entry of a deleted LFP with this key.
    """
    check_session(key["nwb_file_name"])
    session_key = {"nwb_file_name": key["nwb_file_name"]}
    check_no_leftover_entry(key)

    params = fetch_params(LFPParams, key["lfp_params_name"])
    electrode_ids = list(fetch_group_electrodes(key))
    raw = fetch_raw(key["nwb_file_name"])
    target = fetch_times(session_key, key["target_interval_list_name"])
    return [
        params,
        Nwbfile.get_abs_path(key["nwb_file_name"]),
        raw.object_id,
        electrode_ids,
        raw.valid_times,
        limit_to_raw(target, raw),
    ]


@dataclass(frozen=True)
class RawSeries:
    """What the database says about the raw data of a session.

    Parameters
    ----------
    object_id : str
        Object id of the raw series in the NWB file.
    interval_list_name : str
        Name of its valid times.
    valid_times : np.ndarray, shape (n_intervals, 2)
        In seconds.
    """

    object_id: str
    interval_list_name: str
    valid_times: np.ndarray


def fetch_raw(nwb_file_name: str) -> RawSeries:
    """Look up the raw data of a session.

    Parameters
    ----------
    nwb_file_name : str
        Name of the session.

    Returns
    -------
    RawSeries

    Raises
    ------
    ValueError
        If the session has no raw data, or no valid times for them.
    """
    session_key = {"nwb_file_name": nwb_file_name}
    raw = Raw & session_key
    if not raw:
        raise ValueError(
            "the session has no raw data in Raw. Insert a file that has some, "
            "with insert_sessions"
        )
    object_id, name = raw.fetch1("raw_object_id", "interval_list_name")
    return RawSeries(object_id, name, fetch_times(session_key, name).times)


def limit_to_raw(target: Interval, raw: RawSeries) -> np.ndarray:
    """Return the part of the target times that has valid raw data.

    Parameters
    ----------
    target : Interval
        Requested times.
    raw : RawSeries

    Returns
    -------
    np.ndarray, shape (n_intervals, 2)
        In seconds.

    Raises
    ------
    ValueError
        If there is none.
    """
    requested = target.intersect(raw.valid_times)
    if not len(requested):
        raise ValueError(
            f"the target interval ({target.times.min()} to "
            f"{target.times.max()} s) has no valid raw data. The valid times "
            f"'{raw.interval_list_name}' run from {raw.valid_times.min()} to "
            f"{raw.valid_times.max()} s. Choose another interval. If the file "
            "stores a starting_time that these valid times ignore, correct "
            "them in IntervalList first"
        )
    return requested.times


def check_no_leftover_entry(key: dict) -> None:
    """Raise if ``LFPOutput`` has an entry for this key without its part.

    It would block the registration, after the LFP was computed.

    Parameters
    ----------
    key : dict
        Primary key of ``LFPSelection``.

    Raises
    ------
    ValueError
        If there is such an entry. The message has the command to delete it.
    """
    from spyglass.lfp.lfp_merge import LFPOutput  # imports this module

    # As the merge table makes it from the key of the LFP.
    merge_id = UUID(dj.hash.key_hash({**key, "source": "LFPV2"}))
    entry = {"merge_id": merge_id}
    if LFPOutput & entry and not LFPOutput.LFPV2 & entry:
        raise ValueError(leftover_entry_message("LFPV2", merge_id))


@schema
class LFPV2(SpyglassMixin, dj.Computed):
    """LFP in microvolts, filtered without crossing time gaps.

    Steps
    -----
    1. Split the raw data at time gaps and measure its true rate.
    2. Design the lowpass filter for that rate.
    3. Choose the samples to keep, and find which of them are valid.
    4. Filter each segment and store the kept samples as float32.
    5. Register the result in ``IntervalList`` and ``LFPOutput``.
    """

    definition = """
    -> LFPSelection
    ---
    -> AnalysisNwbfile         # the file with the LFP
    -> IntervalList            # valid times: samples away from gaps and recording ends
    lfp_object_id: varchar(40)  # object ID of the LFP in the file
    lfp_sampling_rate: double  # true rate, not rounded, in Hz
    segment_times: longblob    # first and last sample time of each stored stretch without gaps, shape (n, 2), in s
    requested_times: longblob  # target times with valid raw data when the LFP was made, to notice later edits of the interval, shape (n, 2), in s
    """

    def make_fetch(self, key: dict) -> list:
        """Fetch paths, ids and parameters. See ``_fetch_inputs``.

        ``LFPSelection.insert_selection`` makes the same checks, but a plain
        insert skips them.
        """
        with naming_row("LFPSelection", key):
            return _fetch_inputs(key)

    def make_compute(
        self,
        key: dict,
        params: dict,
        raw_path: str,
        raw_object_id: str,
        electrode_ids: list[int],
        raw_valid_times: np.ndarray,
        requested_times: np.ndarray,
    ) -> list:
        """Filter the raw data and write the LFP to an analysis file.

        Parameters
        ----------
        key : dict
            Primary key of ``LFPSelection``.
        params, raw_path, raw_object_id, electrode_ids, raw_valid_times, \
requested_times
            From ``_fetch_inputs``.

        Returns
        -------
        analysis_file_name : str
        lfp_object_id : str
        lfp_sampling_rate : float
        valid_times : np.ndarray, shape (n_valid, 2)
        segment_times : np.ndarray, shape (n_pieces, 2)
        requested_times : np.ndarray, shape (n_intervals, 2)
        """
        with (
            naming_row("LFPSelection", key),
            pynwb.NWBHDF5IO(raw_path, "r", load_namespaces=True) as raw_io,
        ):
            raw = raw_io.read().objects[raw_object_id]
            source = make_source(raw, electrode_ids)

            # 1. Split the raw data at time gaps and measure its true rate.
            timestamps = get_timestamps(raw)
            check_raw_valid_times(timestamps, raw_valid_times)
            segments = find_segments(timestamps)

            # 2. Design the lowpass filter for that rate.
            edges_hz = (params["pass_hz"], params["stop_hz"])
            decimation, lfp_rate = plan_decimation(
                segments.sampling_rate, params["target_sampling_rate"], edges_hz
            )
            coefficients = design_filter(edges_hz, segments.sampling_rate)

            # 3. Choose the samples to keep, and find which are valid.
            grid = plan_output(
                timestamps, segments, requested_times, decimation
            )
            lfp_times = grid.read_timestamps(timestamps)
            valid_times = lfp_valid_times(
                grid,
                timestamps,
                edge_margin_samples(coefficients),
                params["min_segment_s"],
            )

            # 4. Filter each segment and store the kept samples.
            with AnalysisNwbfile().build(key["nwb_file_name"]) as builder:
                series = add_empty_series(
                    builder,
                    "lfp",
                    electrode_ids,
                    lfp_times,
                    filtering=describe_filter(
                        edges_hz,
                        len(coefficients),
                        segments.sampling_rate,
                        decimation,
                    ),
                    description=(
                        "LFP in microvolts, made by spyglass "
                        f"{self._spyglass_version} (LFPV2) with parameters "
                        f"'{params['lfp_params_name']}'"
                    ),
                )
                filter_and_decimate(
                    source, coefficients, grid, out=series.data.dataset
                )

        return [
            builder.analysis_file_name,
            series.object_id,
            lfp_rate,
            valid_times,
            bounds_to_times(lfp_times, grid.output_bounds),
            requested_times,
        ]

    def make_insert(
        self,
        key: dict,
        analysis_file_name: str,
        lfp_object_id: str,
        lfp_sampling_rate: float,
        valid_times: np.ndarray,
        segment_times: np.ndarray,
        requested_times: np.ndarray,
    ) -> None:
        """Insert the valid times, the row and its entry in ``LFPOutput``.

        Parameters
        ----------
        key : dict
            Primary key of ``LFPSelection``.
        analysis_file_name, lfp_object_id, lfp_sampling_rate, valid_times, \
segment_times, requested_times
            From ``make_compute``.
        """
        from spyglass.lfp.lfp_merge import LFPOutput  # imports this module

        # A name made from the key would clash with the interval that stays
        # behind when an earlier LFP is deleted.
        interval_key = {
            "nwb_file_name": key["nwb_file_name"],
            "interval_list_name": f"lfp_v2_{uuid4()}",
        }
        IntervalList.insert1(
            {**interval_key, "valid_times": valid_times, "pipeline": "lfp_v2"}
        )
        self.insert1(
            {
                **key,
                **interval_key,
                "analysis_file_name": analysis_file_name,
                "lfp_object_id": lfp_object_id,
                "lfp_sampling_rate": lfp_sampling_rate,
                "segment_times": segment_times,
                "requested_times": requested_times,
            }
        )
        # LFPV1 rows on the same group and interval also match this key.
        LFPOutput.insert1(key, part_name="LFPV2")

    def fetch1_dataframe(self) -> pd.DataFrame:
        """Fetch the LFP of one row in microvolts.

        Returns
        -------
        pd.DataFrame, shape (n_time, n_electrodes)
            One column for each electrode id, indexed by time in seconds.
            ``attrs["unit"]`` is "uV". ``attrs["valid_times"]`` lists the start
            and stop, in seconds, of each stretch away from gaps and recording
            ends. Samples outside them are included.
        """
        self.ensure_single_entry()
        try:
            row = self.fetch_nwb()[0]
            series = row["lfp"]
            lfp = pd.DataFrame(
                series.data[:],
                index=pd.Index(series.timestamps[:], name="time"),
                columns=pd.Index(
                    series_electrode_ids(series), name="electrode_id"
                ),
            )
        finally:
            self.close_nwb()
        valid_times = (
            IntervalList
            & {k: row[k] for k in ("nwb_file_name", "interval_list_name")}
        ).fetch1("valid_times")
        lfp.attrs["unit"] = "uV"
        # A list, because pandas cannot compare arrays in attrs when it joins
        # frames.
        lfp.attrs["valid_times"] = valid_times.tolist()
        return lfp

    def check_electrodes(self) -> None:
        """Raise if the electrode group changed after any of these LFPs.

        Raises
        ------
        ValueError
            If a group and the LFP made from it have different electrodes.
        """
        try:
            for row in self.fetch_nwb(log_export=False):
                check_electrode_group(row, row["lfp"])
        finally:
            self.close_nwb()

    def check_times(self, requested_times: np.ndarray) -> None:
        """Raise if the times to keep changed after this LFP was made.

        Parameters
        ----------
        requested_times : np.ndarray, shape (n_intervals, 2)
            Times that an LFP with this key would be made for now, in seconds,
            from ``limit_to_raw``.

        Raises
        ------
        ValueError
            If the LFP of this one row was made for other times.
        """
        key, made_for = self.fetch1("KEY", "requested_times", log_export=False)
        if not np.array_equal(made_for, requested_times):
            raise ValueError(
                f"the target interval '{key['target_interval_list_name']}', or "
                "the valid times of the raw data, changed after this LFP was "
                f"made. It was made for {describe_times(made_for)}, but now "
                f"{describe_times(requested_times)} would be used. Give the "
                "new times to an interval with a new name, or delete the LFP "
                f"with (LFPV2 & {key}).delete() and make it again"
            )


def describe_times(times: np.ndarray) -> str:
    """Number and range of intervals, shape (n, 2), in seconds."""
    n = len(times)
    return (
        f"{n} interval{'s' if n > 1 else ''} from {times.min()} to "
        f"{times.max()} s"
    )


def add_empty_series(
    builder,
    name: str,
    electrode_ids: list[int],
    timestamps: np.ndarray,
    filtering: str,
    description: str,
) -> pynwb.ecephys.ElectricalSeries:
    """Add a series in microvolts to an analysis file, to be filled in chunks.

    Parameters
    ----------
    builder : AnalysisFileBuilder
        Builder of the file.
    name : str
        Name of the series.
    electrode_ids : list of int
        Electrode of each column.
    timestamps : np.ndarray, shape (n_time,)
        Sample times in seconds.
    filtering, description : str
        Text stored with the series.

    Returns
    -------
    pynwb.ecephys.ElectricalSeries
        Series in an ``LFP`` container. Write microvolts of shape
        (n_time, n_electrodes) into its ``data.dataset``.
    """
    io, nwbfile = builder.open_nwb
    series = pynwb.ecephys.ElectricalSeries(
        name=name,
        data=H5DataIO(
            shape=(len(timestamps), len(electrode_ids)), dtype=np.float32
        ),
        electrodes=nwbfile.create_electrode_table_region(
            region=get_electrode_indices(nwbfile, electrode_ids),
            description="electrode of each column",
        ),
        timestamps=timestamps,
        conversion=1e-6,
        filtering=filtering,
        description=description,
    )
    nwbfile.create_processing_module(
        name="ecephys", description="Filtered LFP"
    ).add(pynwb.ecephys.LFP(electrical_series=series))
    io.write(nwbfile)
    return series
