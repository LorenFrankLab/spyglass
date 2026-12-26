"""Tables that find large transients in an LFP from any source."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from uuid import uuid4

import datajoint as dj
import numpy as np

from spyglass.common.common_interval import IntervalList
from spyglass.common.common_session import Session  # noqa: F401
from spyglass.lfp.lfp_merge import LFPOutput  # noqa: F401
from spyglass.lfp.v2.artifacts import detect_artifacts, parse_artifact_params
from spyglass.lfp.v2.stored_lfp import StoredLFP, fetch_stored_lfp
from spyglass.lfp.v2.table_checks import (
    FixedRowsMixin,
    check_key_fields,
    fetch_params,
    naming_row,
)
from spyglass.lfp.v2.valid_times import artifact_free_times
from spyglass.utils import SpyglassMixin

schema = dj.schema("lfp_v2")


@schema
class LFPArtifactParams(FixedRowsMixin, SpyglassMixin, dj.Lookup):
    """How to find artifacts in an LFP.

    ``spyglass.lfp.v2.artifacts`` describes the algorithms and their
    parameters. A stored row does not change: insert new values under a new
    name.

    Shipped rows
    ------------
    none
        Finds no artifacts.
    mad_default
        The threshold of v1's ``default_mad``. An artifact has to be on more
        than 25% of the electrodes instead of 10%, because ripples can pass
        the threshold on a few electrodes. It removes 25 ms on each side of
        an artifact instead of 5 ms, because the tail of an artifact disturbs
        the theta band.
    difference_default
        The numbers of v1's ``default_difference``. The thresholds are in
        microvolts, but v1 compared them with raw counts. It is as sensitive
        as v1 only where one raw count is 1 uV, as in files written by
        ``trodes_to_nwb``. It can mark many ripples as artifacts.
    """

    definition = """
    lfp_artifact_params_name: varchar(64)  # name of this set of values
    ---
    algorithm: varchar(32)                 # none, mad or difference
    params: blob                           # every parameter of the algorithm, with thresholds in uV and windows in ms
    """

    _default_rows = [
        ("none", "none", {}),
        (
            "mad_default",
            "mad",
            {
                "mad_thresh": 6.0,
                "proportion_above_thresh": 0.25,
                "removal_window_ms": 50.0,
            },
        ),
        (
            "difference_default",
            "difference",
            {
                "amplitude_thresh_1st_uv": 500.0,
                "proportion_above_thresh_1st": 0.1,
                "amplitude_thresh_2nd_uv": 1000.0,
                "proportion_above_thresh_2nd": 0.05,
                "removal_window_ms": 10.0,
                "local_window_ms": 40.0,
            },
        ),
    ]

    @staticmethod
    def _check_row(row: dict) -> dict:
        """Return the row with its parameters as floats, or raise."""
        params = row["params"]
        if not isinstance(params, Mapping):
            raise ValueError(f"params must be a dictionary, not {params!r}")
        checked = asdict(parse_artifact_params(row["algorithm"], params))
        return {**row, "params": {k: float(v) for k, v in checked.items()}}


@schema
class LFPArtifactSelection(SpyglassMixin, dj.Manual):
    """Which LFP to search for artifacts, and how."""

    definition = """
    -> Session                                 # the session of the LFP
    -> LFPOutput.proj(lfp_merge_id='merge_id')  # the LFP, from LFPV1, LFPV2 or ImportedLFP
    -> LFPArtifactParams                       # how to find artifacts
    """

    @classmethod
    def insert_selection(cls, key: Mapping) -> dict:
        """Check a selection and insert it, unless it is already stored.

        Parameters
        ----------
        key : mapping
            ``nwb_file_name``, ``lfp_merge_id`` and
            ``lfp_artifact_params_name``.

        Returns
        -------
        dict
            Primary key of the row, to restrict
            ``LFPArtifactDetection.populate``.

        Raises
        ------
        ValueError
            If ``key`` has missing or unknown fields, or if the LFP does not
            exist, is from another session or from ``CommonLFP``, or no longer
            fits its electrode group.
        """
        key = check_key_fields(cls(), key)
        with naming_row(cls.__name__, key):
            _fetch_inputs(key)
        cls().insert1(key, skip_duplicates=True)
        return key


def _fetch_inputs(key: dict) -> list:
    """Fetch what is needed to find artifacts, and check that it fits together.

    Parameters
    ----------
    key : dict
        Primary key of ``LFPArtifactSelection``. The row need not exist.

    Returns
    -------
    algorithm : str
        Name of the algorithm.
    params : dict
        Its parameters.
    stored_lfp : StoredLFP
        Where the LFP is, and its valid times.

    Raises
    ------
    ValueError
        If something is missing or does not belong to the session.
    """
    params = fetch_params(LFPArtifactParams, key["lfp_artifact_params_name"])
    return [
        params["algorithm"],
        params["params"],
        fetch_stored_lfp(key["nwb_file_name"], key["lfp_merge_id"]),
    ]


@schema
class LFPArtifactDetection(SpyglassMixin, dj.Computed):
    """Times of large transients in an LFP. The LFP itself is not changed.

    The interval in ``IntervalList`` holds the valid times of the LFP without
    the artifacts of this table's ``artifact_times``, which are those on enough
    electrodes to meet the proportion rule. ``Electrode`` holds the artifacts
    of each electrode on its own. ``LFPBandV2`` also removes the ones on its
    reference electrodes. It does not remove an artifact that is only on a few
    signal electrodes.

    Steps
    -----
    1. Search each electrode, without a reference, one time segment at a time.
    2. Remove the artifacts from the valid times of the LFP.
    """

    definition = """
    -> LFPArtifactSelection
    ---
    -> IntervalList           # valid times of the LFP without artifacts
    artifact_times: longblob  # first and last sample time of each artifact, with the removal window, shape (n, 2), in s
    """

    class Electrode(SpyglassMixin, dj.Part):
        """Artifacts of each electrode, also where too few others have one."""

        definition = """
        -> master
        electrode_id: int         # electrode of the LFP
        ---
        artifact_times: longblob  # first and last sample time of each artifact, with the removal window, shape (n, 2), in s
        """

    def make_fetch(self, key: dict) -> list:
        """Fetch paths, ids and parameters. See ``_fetch_inputs``.

        ``LFPArtifactSelection.insert_selection`` makes the same checks, but a
        plain insert skips them.
        """
        with naming_row("LFPArtifactSelection", key):
            return _fetch_inputs(key)

    def make_compute(
        self, key: dict, algorithm: str, params: dict, stored_lfp: StoredLFP
    ) -> list:
        """Search the LFP, holding one electrode in memory at a time.

        Parameters
        ----------
        key : dict
            Primary key of ``LFPArtifactSelection``.
        algorithm, params, stored_lfp
            From ``_fetch_inputs``.

        Returns
        -------
        artifact_times : np.ndarray, shape (n_artifacts, 2)
        times_by_electrode : dict of int to np.ndarray, shape (n_artifacts, 2)
        valid_times : np.ndarray, shape (n_valid, 2)
        """
        with (
            naming_row("LFPArtifactSelection", key),
            stored_lfp.open() as (lfp, timestamps, segments),
        ):
            # 1. Search each electrode, one time segment at a time.
            artifacts = detect_artifacts(
                lfp,
                timestamps,
                segments,
                parse_artifact_params(algorithm, params),
            )

            # 2. Remove the artifacts from the valid times of the LFP.
            valid_times = artifact_free_times(
                timestamps, segments, stored_lfp.valid_times, artifacts.group
            )
        return [artifacts.group, artifacts.by_electrode, valid_times]

    def make_insert(
        self,
        key: dict,
        artifact_times: np.ndarray,
        times_by_electrode: dict[int, np.ndarray],
        valid_times: np.ndarray,
    ) -> None:
        """Insert the artifact-free times, the row and its electrodes.

        Parameters
        ----------
        key : dict
            Primary key of ``LFPArtifactSelection``.
        artifact_times, times_by_electrode, valid_times
            From ``make_compute``.
        """
        # A name made from the key would clash with the interval that stays
        # behind when an earlier row is deleted.
        interval_key = {
            "nwb_file_name": key["nwb_file_name"],
            "interval_list_name": f"lfp_v2_artifact_{uuid4()}",
        }
        IntervalList.insert1(
            {**interval_key, "valid_times": valid_times, "pipeline": "lfp_v2"}
        )
        self.insert1({**key, **interval_key, "artifact_times": artifact_times})
        self.Electrode.insert(
            {**key, "electrode_id": electrode, "artifact_times": times}
            for electrode, times in times_by_electrode.items()
        )
