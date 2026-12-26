"""Tables that filter an LFP from any source to a frequency band."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from operator import index
from uuid import uuid4

import datajoint as dj
import numpy as np
import pandas as pd

from spyglass.common.common_interval import Interval, IntervalList
from spyglass.common.common_nwbfile import AnalysisNwbfile
from spyglass.lfp.lfp_electrode import LFPElectrodeGroup
from spyglass.lfp.v2.analytic import (
    analytic_signal,
    signal_phase,
    signal_power,
)
from spyglass.lfp.v2.artifacts import ArtifactTimes, band_artifact_bounds
from spyglass.lfp.v2.filtering import (
    check_filter_edges,
    describe_filter,
    design_filter,
    edge_margin_samples,
    filter_and_decimate,
    plan_decimation,
)
from spyglass.lfp.v2.lfp import add_empty_series, describe_times
from spyglass.lfp.v2.lfp_artifact import LFPArtifactDetection
from spyglass.lfp.v2.plotting import plot_band_window, plot_filter_response
from spyglass.lfp.v2.sources import make_band_source, series_electrode_ids
from spyglass.lfp.v2.stored_lfp import StoredLFP, fetch_stored_lfp
from spyglass.lfp.v2.table_checks import (
    FixedRowsMixin,
    check_key_fields,
    check_session,
    fetch_group_electrodes,
    fetch_params,
    fetch_times,
    is_same_name,
    naming_row,
    use_stored_names,
)
from spyglass.lfp.v2.time_segments import (
    bounds_to_times,
    mask_to_bounds,
    plan_output,
    times_to_bounds,
    widen_bounds,
)
from spyglass.lfp.v2.valid_times import band_valid_times, samples_in_intervals
from spyglass.utils import SpyglassMixin

schema = dj.schema("lfp_v2")

_EDGE_COLUMNS = ("low_stop_hz", "low_pass_hz", "high_pass_hz", "high_stop_hz")


@schema
class LFPBandElectrodeGroup(SpyglassMixin, dj.Manual):
    """Electrodes of a band and the reference subtracted from each.

    The same electrodes with other references are another group.
    """

    definition = """
    -> LFPElectrodeGroup                       # the electrodes of the LFP
    lfp_band_electrode_group_name: varchar(64)  # name of this set of electrodes and references
    """

    class Electrode(SpyglassMixin, dj.Part):
        """Electrodes to filter."""

        definition = """
        -> master
        -> LFPElectrodeGroup.LFPElectrode
        ---
        reference_electrode_id=NULL: int  # electrode of the LFP to subtract, NULL for none
        """

    @classmethod
    def create_group(
        cls,
        nwb_file_name: str,
        lfp_electrode_group_name: str,
        lfp_band_electrode_group_name: str,
        electrodes: Sequence[int],
        references: Mapping[int, int] | None = None,
    ) -> dict:
        """Check a group and insert it, unless it is already stored.

        Parameters
        ----------
        nwb_file_name : str
            Session of the electrodes.
        lfp_electrode_group_name : str
            Electrode group that the LFP was made from.
        lfp_band_electrode_group_name : str
            Name of the new group.
        electrodes : sequence of int
            Electrodes to filter.
        references : mapping of int to int, optional
            Electrode to subtract from each of ``electrodes``. Those left out
            are not referenced. A reference is only filtered itself if it is
            also in ``electrodes``.

        Returns
        -------
        dict
            Primary key of the group.

        Raises
        ------
        ValueError
            If the session or the LFP electrode group does not exist, if an
            electrode or reference is not in that group, if a reference is
            marked as bad or subtracted from itself, or if the name is too long
            or already used for other electrodes or references.
        """
        key = {
            "nwb_file_name": nwb_file_name,
            "lfp_electrode_group_name": lfp_electrode_group_name,
            "lfp_band_electrode_group_name": lfp_band_electrode_group_name,
        }
        key = use_stored_names(cls(), key)
        with naming_row(cls.__name__, key):
            check_session(nwb_file_name)
            check_group_name(lfp_band_electrode_group_name)
            wanted = pair_references(electrodes, references)
            bad = check_band_electrodes(key, wanted)
            if cls() & key:
                stored = cls.fetch_references(key)
                check_same_references(stored, wanted)
                return key
        if bad:
            cls()._warn_msg(
                f"Electrodes {bad} are marked as bad in Electrode, but are "
                f"part of the band electrode group {key}"
            )

        members = LFPElectrodeGroup.LFPElectrode & {
            k: key[k] for k in ("nwb_file_name", "lfp_electrode_group_name")
        }
        rows = [
            {**key, **member, "reference_electrode_id": wanted[electrode]}
            for member in members.fetch("KEY")
            if (electrode := member["electrode_id"]) in wanted
        ]
        with cls._safe_context():
            cls().insert1(key)
            cls.Electrode().insert(rows)
        return key

    @classmethod
    def fetch_references(cls, key: Mapping) -> dict[int, int | None]:
        """Fetch the electrodes of a group and the reference of each.

        Parameters
        ----------
        key : mapping
            Primary key of the group. May have more fields.

        Returns
        -------
        dict of int to int or None
            Reference of each electrode, or None if it has none, in increasing
            order of electrodes. Empty if the group does not exist.
        """
        rows = (cls.Electrode & {k: key[k] for k in cls.primary_key}).fetch(
            "electrode_id",
            "reference_electrode_id",
            as_dict=True,
            order_by="electrode_id",
        )
        return {r["electrode_id"]: r["reference_electrode_id"] for r in rows}


def pair_references(
    electrodes: Sequence[int], references: Mapping[int, int] | None
) -> dict[int, int | None]:
    """Give every band electrode its reference, or None.

    Parameters
    ----------
    electrodes : sequence of int
        Electrodes to filter.
    references : mapping of int to int, optional
        Electrode to subtract from each of ``electrodes``.

    Returns
    -------
    dict of int to int or None
        Reference of each electrode, in increasing order of electrodes.

    Raises
    ------
    ValueError
        If there are no electrodes, if either argument is not as described, or
        if ``references`` names an electrode that is not in ``electrodes``.
    """
    try:
        electrodes = sorted({index(e) for e in electrodes})
    except TypeError as err:
        raise ValueError(
            "electrodes must be a list of electrode numbers, such as "
            f"[12, 13], not {electrodes!r}"
        ) from err
    if not electrodes:
        raise ValueError(
            "no electrodes were given. List at least one electrode of the LFP "
            "electrode group"
        )
    try:
        references = {
            index(e): None if r is None else index(r)
            for e, r in ({} if references is None else references).items()
        }
    except (AttributeError, TypeError) as err:
        raise ValueError(
            "references must be a dictionary of electrode to reference, such "
            f"as {{12: 40, 13: 40}}, not {references!r}"
        ) from err
    if unused := sorted(set(references) - set(electrodes)):
        raise ValueError(
            f"references has electrodes {unused}, which are not in electrodes "
            f"{electrodes}. Add them to electrodes or leave them out of "
            "references"
        )
    return {e: references.get(e) for e in electrodes}


def check_group_name(name: str) -> None:
    """Raise if a name does not fit in ``LFPBandElectrodeGroup``."""
    if len(name) > 64:
        raise ValueError(
            f"the band electrode group name '{name}' has {len(name)} "
            "characters. Choose a name of at most 64"
        )


def check_band_electrodes(
    lfp_group_key: Mapping, references: Mapping[int, int | None]
) -> list[int]:
    """Check electrodes and references against the electrode group of an LFP.

    Parameters
    ----------
    lfp_group_key : mapping
        ``nwb_file_name`` and ``lfp_electrode_group_name``. May have more
        fields.
    references : mapping of int to int or None
        Reference of each band electrode, or None if it has none.

    Returns
    -------
    list of int
        Band electrodes that are marked as bad, which is allowed.

    Raises
    ------
    ValueError
        If the group does not exist or has no electrodes, if an electrode or
        its reference is not in it, or if a reference is marked as bad or
        subtracted from itself.
    """
    is_bad = fetch_group_electrodes(lfp_group_key)
    for check in BAND_ELECTRODE_CHECKS:
        check(references, is_bad)
    return [e for e in references if is_bad[e]]


def _check_in_group(
    references: Mapping[int, int | None], is_bad: Mapping[int, bool]
) -> None:
    """Raise if an electrode or a reference is not in the LFP."""
    used = {*references, *references.values()} - {None}
    if missing := sorted(used - set(is_bad)):
        raise ValueError(
            f"electrodes {missing} are not in the LFP electrode group, which "
            f"has {sorted(is_bad)}. Choose from those, or make an LFP from a "
            "group that has them, using "
            "LFPElectrodeGroup.create_lfp_electrode_group"
        )


def _check_no_own_reference(
    references: Mapping[int, int | None], is_bad: Mapping[int, bool]
) -> None:
    """Raise if an electrode is subtracted from itself."""
    if own := [e for e, r in references.items() if e == r]:
        raise ValueError(
            f"electrodes {own} are their own reference, which leaves no "
            "signal. Leave them out of references, or out of electrodes"
        )


def _check_good_references(
    references: Mapping[int, int | None], is_bad: Mapping[int, bool]
) -> None:
    """Raise if a reference is marked as bad."""
    if bad := sorted({r for r in references.values() if is_bad.get(r)}):
        raise ValueError(
            f"reference electrodes {bad} are marked as bad in Electrode. "
            "Choose other references"
        )


# Each takes the reference of every band electrode, and whether each electrode
# of the LFP is marked as bad.
BAND_ELECTRODE_CHECKS = (
    _check_in_group,
    _check_no_own_reference,
    _check_good_references,
)


def check_same_references(
    stored: Mapping[int, int | None], wanted: Mapping[int, int | None]
) -> None:
    """Raise if a stored band electrode group differs from the one wanted.

    Parameters
    ----------
    stored, wanted : mapping of int to int or None
        Reference of each electrode.

    Raises
    ------
    ValueError
        If they have other electrodes or references.
    """
    if stored != wanted:
        raise ValueError(
            "this name is already used for the electrodes and references "
            f"{stored}, not {wanted}. Insert the new set under a new name"
        )


@schema
class LFPBandParams(FixedRowsMixin, SpyglassMixin, dj.Lookup):
    """Bandpass filter and output rate of a band.

    The filter is described by its frequencies. Its coefficients are designed
    for the true rate of each LFP. A stored row does not change: insert new
    values under a new name.
    """

    definition = """
    lfp_band_params_name: varchar(64)  # name of this set of values
    ---
    low_stop_hz: double                # frequencies up to this one are removed, in Hz
    low_pass_hz: double                # frequencies from this one on are kept, in Hz
    high_pass_hz: double               # frequencies up to this one are kept, in Hz
    high_stop_hz: double               # frequencies from this one on are removed, in Hz
    target_sampling_rate=NULL: double  # requested output rate in Hz, NULL to keep the rate of the LFP
    min_segment_s: double              # shorter stretches are left out of the valid times, in s
    """

    _default_rows = [
        ("theta_5_11", 4.0, 5.0, 11.0, 12.0, None, 1.0),
        ("ripple_150_250", 140.0, 150.0, 250.0, 260.0, None, 1.0),
    ]

    @staticmethod
    def _check_row(row: dict) -> dict:
        """Return the row with its values as floats, or raise."""
        name = row.pop("lfp_band_params_name")
        try:
            values = {
                column: (
                    None
                    if value is None and column == "target_sampling_rate"
                    else float(value)
                )
                for column, value in row.items()
            }
        except (TypeError, ValueError) as err:
            raise ValueError(f"each value must be a number, not {row}") from err
        check_filter_edges(band_edges(values))
        rate = values["target_sampling_rate"]
        if rate is not None and not 0 < rate < np.inf:
            raise ValueError(
                "target_sampling_rate must be positive, in Hz, or None"
            )
        if not 0 <= values["min_segment_s"] < np.inf:
            raise ValueError("min_segment_s must be 0 or more seconds")
        return {"lfp_band_params_name": name, **values}

    def plot_response(self, sampling_rate: float = 1000.0):
        """Draw what the filter of one row keeps and how far it reaches.

        Parameters
        ----------
        sampling_rate : float, optional
            Rate of the LFP, in Hz.

        Returns
        -------
        matplotlib.figure.Figure
            Gain by frequency, and coefficients by time with the edge margin.
        """
        self.ensure_single_entry()
        row = self.fetch1()
        return plot_filter_response(
            band_edges(row), sampling_rate, row["lfp_band_params_name"]
        )


def band_edges(params: Mapping) -> list[float]:
    """Frequencies of a row of ``LFPBandParams``, as ``design_filter`` needs."""
    return [params[column] for column in _EDGE_COLUMNS]


@schema
class LFPBandSelection(SpyglassMixin, dj.Manual):
    """Which LFP, electrodes and times to make a band from, and how."""

    definition = """
    -> LFPArtifactDetection                                               # the LFP and its artifacts
    -> LFPBandElectrodeGroup                                              # the electrodes and their references
    -> LFPBandParams                                                      # the filter and output rate
    -> IntervalList.proj(target_interval_list_name='interval_list_name')  # the times to keep
    """

    @classmethod
    def insert_selection(cls, key: Mapping) -> dict:
        """Check a selection and insert it, unless it is already stored.

        Parameters
        ----------
        key : mapping
            ``nwb_file_name``, ``lfp_merge_id``, ``lfp_artifact_params_name``,
            ``lfp_electrode_group_name``, ``lfp_band_electrode_group_name``,
            ``lfp_band_params_name`` and ``target_interval_list_name``.

        Returns
        -------
        dict
            Primary key of the row, to restrict ``LFPBandV2.populate``.

        Raises
        ------
        ValueError
            If ``key`` has missing or unknown fields, if its parts do not exist
            or do not fit together, or if the band was made and its target
            interval changed since.
        """
        key = check_key_fields(cls(), key)
        with naming_row(cls.__name__, key):
            _, stored_lfp, *_, target_times = _fetch_inputs(key)
            if made := LFPBandV2 & key:
                made.check_times(target_times, stored_lfp.valid_times)
        cls().insert1(key, skip_duplicates=True)
        return key


def _fetch_inputs(key: dict) -> list:
    """Fetch what is needed to make a band, and check that it fits together.

    Parameters
    ----------
    key : dict
        Primary key of ``LFPBandSelection``. The row need not exist.

    Returns
    -------
    params : dict
        Row of ``LFPBandParams``.
    stored_lfp : StoredLFP
        Where the LFP is, and its valid times.
    references : dict of int to int or None
        Reference of each band electrode, in increasing order of electrodes.
    artifacts : ArtifactTimes
        Artifacts of the LFP, with those of single electrodes only for the
        references.
    target_times : np.ndarray, shape (n_targets, 2)
        Requested times in seconds.

    Raises
    ------
    ValueError
        If something is missing or does not fit together, or if the target has
        no valid LFP.
    """
    params = fetch_params(LFPBandParams, key["lfp_band_params_name"])
    stored_lfp = fetch_stored_lfp(key["nwb_file_name"], key["lfp_merge_id"])
    if not is_same_name(
        key["lfp_electrode_group_name"], stored_lfp.lfp_electrode_group_name
    ):
        raise ValueError(
            "the LFP was made from the electrode group "
            f"'{stored_lfp.lfp_electrode_group_name}', not from this one. Make "
            "a band electrode group for it with "
            "LFPBandElectrodeGroup.create_group"
        )
    references = LFPBandElectrodeGroup.fetch_references(key)
    if not references:
        raise ValueError(
            "the band electrode group does not exist in this session or has "
            "no electrodes. Make it with LFPBandElectrodeGroup.create_group"
        )
    check_band_electrodes(key, references)

    artifacts = fetch_artifact_times(key, references.values())
    target = fetch_times(
        {"nwb_file_name": key["nwb_file_name"]},
        key["target_interval_list_name"],
    )
    check_target_has_lfp(target, stored_lfp.valid_times)
    return [params, stored_lfp, references, artifacts, target.times]


def fetch_artifact_times(
    key: Mapping, reference_ids: Iterable[int | None]
) -> ArtifactTimes:
    """Fetch the artifacts that are removed from bands with these references.

    Parameters
    ----------
    key : mapping
        Primary key of ``LFPArtifactDetection``. May have more fields.
    reference_ids : iterable of int or None
        References of the band. None is ignored.

    Returns
    -------
    ArtifactTimes
        Artifacts of the LFP, with those of single electrodes only for the
        references.

    Raises
    ------
    ValueError
        If the LFP was not searched for artifacts.
    """
    detection = LFPArtifactDetection & {
        k: key[k] for k in LFPArtifactDetection.primary_key
    }
    if not detection:
        raise ValueError(
            "the LFP was not searched for artifacts with these parameters. "
            "Run LFPArtifactSelection.insert_selection and "
            "LFPArtifactDetection.populate, with the parameters 'none' to keep "
            "artifacts"
        )
    reference_ids = set(reference_ids)
    by_electrode = (LFPArtifactDetection.Electrode & detection.proj()).fetch(
        "electrode_id", "artifact_times", order_by="electrode_id"
    )
    return ArtifactTimes(
        group=detection.fetch1("artifact_times"),
        by_electrode={
            int(electrode): times
            for electrode, times in zip(*by_electrode)
            if electrode in reference_ids
        },
    )


def check_target_has_lfp(target: Interval, lfp_valid_times: np.ndarray) -> None:
    """Raise if none of the target times are valid times of the LFP.

    Parameters
    ----------
    target : Interval
        Requested times.
    lfp_valid_times : np.ndarray, shape (n_valid, 2)
        In seconds.

    Raises
    ------
    ValueError
        If they do not overlap.
    """
    if not len(target.intersect(lfp_valid_times)):
        raise ValueError(
            f"the target interval ({target.times.min()} to "
            f"{target.times.max()} s) has no valid LFP, whose valid times run "
            f"from {lfp_valid_times.min()} to {lfp_valid_times.max()} s. "
            "Choose another interval or LFP"
        )


@schema
class LFPBandV2(SpyglassMixin, dj.Computed):
    """LFP filtered to a frequency band, in microvolts.

    The file holds the target interval and some of the LFP on each side of it,
    so that phase is right up to the edges of the target. It also holds samples
    that are not valid: near gaps, and during artifacts, where a straight line
    was filtered instead of the data. Read it with ``fetch1_dataframe``, which
    leaves out the first and marks the second as NaN.

    An artifact that is only on a few signal electrodes is not removed. See
    ``LFPArtifactDetection.Electrode`` for the artifacts of each electrode.

    The target times are stored with the band, so it stays the same if someone
    edits the interval in ``IntervalList``.

    Steps
    -----
    1. Design the bandpass filter for the true rate of the LFP.
    2. Subtract the references and draw a straight line across each artifact,
       including those that are only on a reference.
    3. Find the valid times, away from artifacts, gaps and ends of the LFP.
    4. Filter each segment and store the target with a margin on each side.
    """

    definition = """
    -> LFPBandSelection
    ---
    -> AnalysisNwbfile              # the file with the band
    -> IntervalList                 # valid times: target samples away from artifacts, gaps and ends of the LFP
    lfp_band_object_id: varchar(40)  # object ID of the band in the file
    lfp_band_sampling_rate: double  # true rate, not rounded, in Hz
    edge_margin_s: double           # time beside an artifact, gap or end that is not valid, in s
    segment_times: longblob         # first and last sample time of each stored stretch without gaps, shape (n, 2), in s
    target_times: longblob          # target interval when the band was made, shape (n, 2), in s
    """

    def make_fetch(self, key: dict) -> list:
        """Fetch paths, ids and parameters. See ``_fetch_inputs``.

        ``LFPBandSelection.insert_selection`` makes the same checks, but a
        plain insert skips them.
        """
        with naming_row("LFPBandSelection", key):
            return _fetch_inputs(key)

    def make_compute(
        self,
        key: dict,
        params: dict,
        stored_lfp: StoredLFP,
        references: dict[int, int | None],
        artifacts: ArtifactTimes,
        target_times: np.ndarray,
    ) -> list:
        """Filter the LFP and write the band to an analysis file.

        Parameters
        ----------
        key : dict
            Primary key of ``LFPBandSelection``.
        params, stored_lfp, references, artifacts, target_times
            From ``_fetch_inputs``.

        Returns
        -------
        analysis_file_name : str
        lfp_band_object_id : str
        lfp_band_sampling_rate : float
        edge_margin_s : float
        valid_times : np.ndarray, shape (n_valid, 2)
        segment_times : np.ndarray, shape (n_pieces, 2)
        target_times : np.ndarray, shape (n_targets, 2)
        """
        with (
            naming_row("LFPBandSelection", key),
            stored_lfp.open() as (lfp, timestamps, segments),
        ):
            # 1. Design the bandpass filter for the true rate of the LFP.
            edges_hz = band_edges(params)
            decimation, band_rate = plan_decimation(
                segments.sampling_rate, params["target_sampling_rate"], edges_hz
            )
            coefficients = design_filter(edges_hz, segments.sampling_rate)
            margin = edge_margin_samples(coefficients)

            # 2. Subtract the references, then bridge the artifacts.
            artifact_bounds = band_artifact_bounds(
                artifacts, artifacts.by_electrode, timestamps, segments
            )
            source = make_band_source(
                lfp, references, artifact_bounds, segments
            )

            # 3. Find the valid times.
            valid_times = band_valid_times(
                timestamps,
                segments,
                target_times,
                stored_lfp.valid_times,
                artifact_bounds,
                margin,
                params["min_segment_s"],
            )

            # 4. Filter each segment and store the target with its margins.
            # Whole output samples, or the first target sample lacks a phase.
            stored_margin = _margin_in_output(margin, decimation) * decimation
            target_bounds = mask_to_bounds(
                samples_in_intervals(timestamps, target_times), segments.bounds
            )
            stored_bounds = widen_bounds(
                target_bounds, stored_margin, segments.bounds
            )
            grid = plan_output(
                timestamps,
                segments,
                bounds_to_times(timestamps, stored_bounds),
                decimation,
            )
            band_times = grid.read_timestamps(timestamps)
            share_parents = (
                [stored_lfp.analysis_file_name]
                if stored_lfp.analysis_file_name
                else None
            )
            with AnalysisNwbfile().build(
                key["nwb_file_name"], share_parents=share_parents
            ) as builder:
                series = add_empty_series(
                    builder,
                    "lfp_band",
                    list(references),
                    band_times,
                    filtering=describe_filter(
                        edges_hz,
                        len(coefficients),
                        segments.sampling_rate,
                        decimation,
                    ),
                    description=(
                        "LFP band in microvolts, made by spyglass "
                        f"{self._spyglass_version} (LFPBandV2) with parameters "
                        f"'{params['lfp_band_params_name']}'. Reference of "
                        f"each electrode: {references}. During artifacts "
                        f"(parameters '{key['lfp_artifact_params_name']}') a "
                        "straight line was filtered instead of the LFP, so "
                        "these samples are not data. The valid times in "
                        "LFPBandV2 leave them out"
                    ),
                )
                filter_and_decimate(
                    source, coefficients, grid, out=series.data.dataset
                )

        return [
            builder.analysis_file_name,
            series.object_id,
            band_rate,
            margin / segments.sampling_rate,
            valid_times,
            bounds_to_times(band_times, grid.output_bounds),
            target_times,
        ]

    def make_insert(
        self,
        key: dict,
        analysis_file_name: str,
        lfp_band_object_id: str,
        lfp_band_sampling_rate: float,
        edge_margin_s: float,
        valid_times: np.ndarray,
        segment_times: np.ndarray,
        target_times: np.ndarray,
    ) -> None:
        """Insert the valid times and the row.

        Parameters
        ----------
        key : dict
            Primary key of ``LFPBandSelection``.
        analysis_file_name, lfp_band_object_id, lfp_band_sampling_rate, \
edge_margin_s, valid_times, segment_times, target_times
            From ``make_compute``.
        """
        # A name made from the key would clash with the interval that stays
        # behind when an earlier band is deleted.
        interval_key = {
            "nwb_file_name": key["nwb_file_name"],
            "interval_list_name": f"lfp_v2_band_{uuid4()}",
        }
        IntervalList.insert1(
            {**interval_key, "valid_times": valid_times, "pipeline": "lfp_v2"}
        )
        self.insert1(
            {
                **key,
                **interval_key,
                "analysis_file_name": analysis_file_name,
                "lfp_band_object_id": lfp_band_object_id,
                "lfp_band_sampling_rate": lfp_band_sampling_rate,
                "edge_margin_s": edge_margin_s,
                "segment_times": segment_times,
                "target_times": target_times,
            }
        )

    def fetch1_dataframe(self, include_invalid: bool = False) -> pd.DataFrame:
        """Fetch the band of one row in microvolts, in the target interval.

        Parameters
        ----------
        include_invalid : bool, optional
            Return the stored values also outside the valid times. During
            artifacts they are not data. By default they are NaN.

        Returns
        -------
        pd.DataFrame, shape (n_time, n_electrodes)
            One column for each electrode id, indexed by time in seconds.
            ``attrs["unit"]`` is "uV". ``attrs["valid_times"]`` lists the start
            and stop, in seconds, of each valid stretch.
        """
        self.ensure_single_entry()
        return self._fetch_frame(
            lambda band, *_: band, "uV", include_invalid=include_invalid
        )

    def compute_analytic_signal(
        self, electrode_list: Sequence[int] | None = None
    ) -> pd.DataFrame:
        """Compute the analytic signal of one row, in the target interval.

        Parameters
        ----------
        electrode_list : sequence of int, optional
            Electrodes to return, in this order. By default all.

        Returns
        -------
        pd.DataFrame of complex, shape (n_time, n_electrodes)
            As from ``fetch1_dataframe``, with NaN outside the valid times. The
            real part is the band and the magnitude its amplitude, in uV.
        """
        self.ensure_single_entry()
        return self._fetch_frame(analytic_signal, "uV", electrode_list)

    def compute_signal_phase(
        self, electrode_list: Sequence[int] | None = None
    ) -> pd.DataFrame:
        """Compute the phase of one row, in the target interval.

        Parameters
        ----------
        electrode_list : sequence of int, optional
            Electrodes to return, in this order. By default all.

        Returns
        -------
        pd.DataFrame, shape (n_time, n_electrodes)
            Phase from 0 to 2 pi, where 0 is the lowest point of the wave. NaN
            outside the valid times. ``attrs["unit"]`` is "rad".
        """
        self.ensure_single_entry()
        return self._fetch_frame(
            lambda *args: signal_phase(analytic_signal(*args)),
            "rad",
            electrode_list,
        )

    def compute_signal_power(
        self, electrode_list: Sequence[int] | None = None
    ) -> pd.DataFrame:
        """Compute the power of one row, in the target interval.

        Parameters
        ----------
        electrode_list : sequence of int, optional
            Electrodes to return, in this order. By default all.

        Returns
        -------
        pd.DataFrame, shape (n_time, n_electrodes)
            Squared amplitude. NaN outside the valid times. ``attrs["unit"]``
            is "uV^2".
        """
        self.ensure_single_entry()
        return self._fetch_frame(
            lambda *args: signal_power(analytic_signal(*args)),
            "uV^2",
            electrode_list,
        )

    def check_times(
        self, target_times: np.ndarray, lfp_valid_times: np.ndarray
    ) -> None:
        """Raise if the target interval changed after this band was made.

        Changes where the LFP is not valid make no difference.

        Parameters
        ----------
        target_times : np.ndarray, shape (n_targets, 2)
            Target interval as it is now, in seconds.
        lfp_valid_times : np.ndarray, shape (n_valid, 2)
            Valid times of the LFP, in seconds.

        Raises
        ------
        ValueError
            If the band of this one row was made for other times.
        """
        key, made_for = self.fetch1("KEY", "target_times", log_export=False)
        old, new = (
            Interval(times).intersect(lfp_valid_times).times
            for times in (made_for, target_times)
        )
        if not np.array_equal(old, new):
            raise ValueError(
                f"the target interval '{key['target_interval_list_name']}' "
                "changed after this band was made. It was made for "
                f"{describe_times(old)}, but now {describe_times(new)} would "
                "be used. Give the new times to an interval with a new name, "
                f"or delete the band with (LFPBandV2 & {key}).delete() and "
                "make it again"
            )

    def plot_example(
        self,
        electrode: int | None = None,
        start: float | None = None,
        duration_s: float | None = None,
    ):
        """Draw a short stretch of one row under the LFP it was made from.

        Parameters
        ----------
        electrode : int, optional
            Electrode of the band. By default the first.
        start : float, optional
            Time of the first sample, in seconds. By default the first removed
            artifact beside valid times is in the middle, or its edge if it is
            too long to show valid times as well. Without one the plot starts
            with the valid times.
        duration_s : float, optional
            By default 2 s, or four edge margins if that is longer.

        Returns
        -------
        matplotlib.figure.Figure
            The LFP minus its reference above, and the band below. Artifacts
            that were removed are shaded, and so are the other times that are
            not valid. Artifacts of this electrode that were left in the valid
            times, because too few others had them, have their own color.

        Raises
        ------
        ValueError
            If the electrode is not in the band, or there are no samples in the
            chosen time.
        """
        self.ensure_single_entry()
        row = self.fetch1()
        references = LFPBandElectrodeGroup.fetch_references(row)
        if electrode is None:
            electrode = next(iter(references))
        if electrode not in references:
            raise ValueError(
                f"Electrode {electrode} is not in this band, which has "
                f"{list(references)}"
            )
        reference = references[electrode]
        used_as_reference = set(references.values()) - {None}
        found = fetch_artifact_times(row, {electrode, *used_as_reference})
        artifact_times = np.vstack(
            [found.group, *(found.by_electrode[e] for e in used_as_reference)]
        )
        valid_times = _fetch_valid_times(row)

        if duration_s is None:
            duration_s = max(2.0, 4 * row["edge_margin_s"])
        if start is None:
            start = _choose_start(
                artifact_times, valid_times, row["edge_margin_s"], duration_s
            )
        window = np.array([[start, start + duration_s]])

        try:
            series = self.fetch_nwb()[0]["lfp_band"]
            band_times = series.timestamps[:]
            ((a, b),) = times_to_bounds(band_times, window)
            if a == b:
                raise ValueError(
                    f"The band has no samples from {start} to "
                    f"{start + duration_s} s. It runs from {band_times[0]} to "
                    f"{band_times[-1]} s"
                )
            band_times = band_times[a:b]
            column = list(series_electrode_ids(series)).index(electrode)
            band = series.data[a:b, column]
        finally:
            self.close_nwb()

        needed = [electrode] if reference is None else [electrode, reference]
        stored_lfp = fetch_stored_lfp(row["nwb_file_name"], row["lfp_merge_id"])
        with stored_lfp.open() as (source, lfp_times, _):
            ((a, b),) = times_to_bounds(lfp_times, window)
            lfp_times = lfp_times[a:b]
            lfp = source.select(needed).read(a, b)

        minus = "" if reference is None else f" minus electrode {reference}"
        return plot_band_window(
            lfp_times,
            lfp[:, 0] if reference is None else lfp[:, 0] - lfp[:, 1],
            band_times,
            band,
            artifact_times,
            found.by_electrode[electrode],
            valid_times,
            f"LFP, electrode {electrode}{minus}",
            f"{row['lfp_band_params_name']}, electrode {electrode}{minus}",
        )

    def _fetch_frame(
        self,
        compute: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
        unit: str,
        electrode_list: Sequence[int] | None = None,
        include_invalid: bool = False,
    ) -> pd.DataFrame:
        """Apply a function to the stored band and cut it to the target.

        Parameters
        ----------
        compute : callable
            Takes the band, shape (n_stored, n_electrodes), the bounds of its
            segments, shape (n_segments, 2), and the margin in samples. Returns
            values of the shape of the band.
        unit : str
            Unit of the values.
        electrode_list : sequence of int, optional
            Electrodes to use, in this order. By default all.
        include_invalid : bool, optional
            Keep the values outside the valid times.

        Returns
        -------
        pd.DataFrame, shape (n_time, n_electrodes)
        """
        try:
            row = self.fetch_nwb()[0]
            source = row["lfp_band"]
            electrode_ids = [int(e) for e in series_electrode_ids(source)]
            if electrode_list is not None:
                missing = sorted(set(electrode_list) - set(electrode_ids))
                if missing:
                    raise ValueError(
                        f"Electrodes {missing} are not in this band, which has "
                        f"{electrode_ids}"
                    )
                positions = [electrode_ids.index(e) for e in electrode_list]
                electrode_ids = [electrode_ids[p] for p in positions]
                # h5py only accepts increasing, unique columns.
                columns, order = np.unique(positions, return_inverse=True)
                band = source.data[:, columns][:, order]
            else:
                band = source.data[:]
            times = source.timestamps[:]
        finally:
            self.close_nwb()

        valid_times = _fetch_valid_times(row)
        margin = _margin_in_output(
            row["edge_margin_s"] * row["lfp_band_sampling_rate"]
        )
        values = compute(
            band, times_to_bounds(times, row["segment_times"]), margin
        )
        if not include_invalid:
            values[~samples_in_intervals(times, valid_times)] = np.nan
        in_target = samples_in_intervals(times, row["target_times"])
        frame = pd.DataFrame(
            values[in_target],
            index=pd.Index(times[in_target], name="time"),
            columns=pd.Index(electrode_ids, name="electrode_id"),
        )
        if not include_invalid:
            n_nan = int(frame.isna().any(axis=1).sum())
            self._info_msg(
                f"{n_nan} of {len(frame)} samples are NaN because they are "
                "outside the valid times"
            )
        frame.attrs["unit"] = unit
        # A list, because pandas cannot compare arrays in attrs when it joins
        # frames.
        frame.attrs["valid_times"] = np.asarray(valid_times).tolist()
        return frame


def _choose_start(
    artifact_times: np.ndarray,
    valid_times: np.ndarray,
    margin_s: float,
    duration_s: float,
) -> float:
    """Choose a window that shows an artifact with valid times beside it.

    Parameters
    ----------
    artifact_times : np.ndarray, shape (n_artifacts, 2)
        In seconds, in any order.
    valid_times : np.ndarray, shape (n_valid, 2)
        In seconds.
    margin_s, duration_s : float
        Edge margin of the band and length of the window.

    Returns
    -------
    float
        Start of the window, in seconds.
    """
    # Valid times start a margin and one sample after an artifact.
    reach = 1.5 * margin_s
    starts, stops = valid_times.T
    for a, b in artifact_times[np.argsort(artifact_times[:, 0])]:
        is_before = np.any((stops >= a - reach) & (stops <= a))
        is_after = np.any((starts <= b + reach) & (starts >= b))
        if not (is_before or is_after):
            continue
        center = (a + b) / 2
        if b - a + 2 * margin_s > 0.75 * duration_s:
            center = a if is_before else b
        return center - duration_s / 2
    return starts[0]


def _fetch_valid_times(row: Mapping) -> np.ndarray:
    """Valid times of a row of ``LFPBandV2``, shape (n, 2), in seconds."""
    return (
        IntervalList
        & {k: row[k] for k in ("nwb_file_name", "interval_list_name")}
    ).fetch1("valid_times")


def _margin_in_output(margin: float, decimation: int = 1) -> int:
    """Whole output samples that cover a margin in input samples."""
    # Rounded first, so that a stored time in seconds gives the same number.
    return int(np.ceil(np.round(margin / decimation, 6)))
