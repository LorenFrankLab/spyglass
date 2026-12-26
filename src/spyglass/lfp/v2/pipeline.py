"""Check, make and look up LFP and bands from a notebook.

- ``initialize_lfp_v2_defaults``: insert the shipped parameters.
- ``preflight_lfp_v2``: list what would stop a run, without changing anything.
- ``run_lfp_v2``: make an LFP, find its artifacts and make bands.
- ``find_lfp_results``: list what was already made for a session.
- ``describe_lfp_electrodes``: list the electrodes of a session.

The tables in ``lfp``, ``lfp_artifact`` and ``lfp_band`` can also be used one
by one.

Examples
--------
Once for each database, insert the shipped parameters.

>>> from spyglass.lfp import LFPElectrodeGroup
>>> from spyglass.lfp.v2.pipeline import (
...     describe_lfp_electrodes,
...     initialize_lfp_v2_defaults,
...     preflight_lfp_v2,
...     run_lfp_v2,
... )
>>> initialize_lfp_v2_defaults()

Once for each session, choose electrodes and name them. ``nwb_file_name`` is
its name in ``Session``, which ends in ``_.nwb``.

>>> electrodes = describe_lfp_electrodes(nwb_file_name)
>>> LFPElectrodeGroup.create_lfp_electrode_group(
...     nwb_file_name=nwb_file_name,
...     group_name="all of ca1",
...     electrode_list=list(electrodes.index[electrodes.region_name == "CA1"]),
... )

Check the settings, run them and look at the result.

>>> settings = dict(
...     nwb_file_name=nwb_file_name,
...     lfp_electrode_group_name="all of ca1",
...     target_interval_list_name="raw data valid times",
...     artifact_params="mad_default",
...     bands=["theta_5_11", "ripple_150_250"],
...     references={2: 9, 5: 9},
... )
>>> print(preflight_lfp_v2(**settings).summary())
>>> run = run_lfp_v2(**settings)
>>> print(run.summary())
>>> lfp = run.lfp().fetch1_dataframe()
>>> theta = run.band("theta_5_11").fetch1_dataframe()
>>> fig = run.band("theta_5_11").plot_example()
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import count
from typing import Any
from uuid import UUID

import numpy as np
import pandas as pd

from spyglass.common.common_ephys import Electrode
from spyglass.common.common_interval import Interval, IntervalList
from spyglass.common.common_nwbfile import Nwbfile
from spyglass.common.common_region import BrainRegion
from spyglass.lfp.lfp_electrode import LFPElectrodeGroup
from spyglass.lfp.lfp_merge import LFPOutput
from spyglass.lfp.v2.artifacts import ArtifactTimes, band_artifact_bounds
from spyglass.lfp.v2.filtering import (
    design_filter,
    edge_margin_samples,
    plan_decimation,
)
from spyglass.lfp.v2.lfp import (
    LFPV2,
    LFPParams,
    LFPSelection,
    RawSeries,
    check_no_leftover_entry,
    fetch_raw,
    limit_to_raw,
)
from spyglass.lfp.v2.lfp_artifact import (
    LFPArtifactDetection,
    LFPArtifactParams,
    LFPArtifactSelection,
)
from spyglass.lfp.v2.lfp_band import (
    BAND_ELECTRODE_CHECKS,
    LFPBandElectrodeGroup,
    LFPBandParams,
    LFPBandSelection,
    LFPBandV2,
    band_edges,
    check_group_name,
    check_same_references,
    check_target_has_lfp,
    fetch_artifact_times,
    pair_references,
)
from spyglass.lfp.v2.sources import make_source
from spyglass.lfp.v2.stored_lfp import open_series
from spyglass.lfp.v2.table_checks import (
    check_session,
    fetch_group_electrodes,
    fetch_params,
    fetch_times,
    is_same_name,
    use_stored_names,
)
from spyglass.lfp.v2.time_segments import (
    TimeSegments,
    check_raw_valid_times,
    evenly_spaced_segments,
    get_timestamps,
    plan_output,
    segments_from_valid_times,
)
from spyglass.lfp.v2.valid_times import (
    band_valid_times,
    lfp_valid_times,
    samples_in_intervals,
)
from spyglass.utils import logger

# Requested time outside the recording is reported above this share, which is
# the smallest that the summary can show.
_NOTICEABLE_SHARE = 0.001


def initialize_lfp_v2_defaults() -> None:
    """Insert the shipped parameters. Safe to repeat.

    Rows that are already stored are kept as they are.
    """
    for table in (LFPParams, LFPArtifactParams, LFPBandParams):
        table.insert_default()


# --------------------------------- Preflight ---------------------------------


@dataclass(frozen=True)
class StageCheck:
    """What a run would do in one stage.

    Parameters
    ----------
    stage : str
        ``LFP``, ``Artifacts`` or the name of the band parameters.
    params_name : str
        Name of its parameters.
    is_stored : bool
        Whether the result already exists and would be reused.
    sampling_rate : float, optional
        True output rate in Hz.
    margin_s : float, optional
        Time beside a gap, artifact or end that is not valid, in seconds.
    """

    stage: str
    params_name: str
    is_stored: bool
    sampling_rate: float | None = None
    margin_s: float | None = None


@dataclass(frozen=True)
class LFPPreflight:
    """Result of ``preflight_lfp_v2``. True if the run can start.

    Parameters
    ----------
    lfp_key : dict
        Primary key of the LFP.
    artifact_params, bands
        As given to ``preflight_lfp_v2``. These and the names in ``lfp_key``
        are spelled as they are stored.
    band_electrode_group_name : str or None
        Band electrode group that would be used. None without bands.
    makes_band_electrode_group : bool
        Whether that group would be new.
    references : dict of int to int or None
        Electrodes of the bands and the reference of each.
    problems : list of str
        What would stop the run, each with its fix.
    warnings : list of str
        What would not stop it but may be a mistake.
    stages : list of StageCheck
        The stages that could be worked out.
    """

    lfp_key: dict
    artifact_params: str | None
    bands: list[str]
    band_electrode_group_name: str | None = None
    makes_band_electrode_group: bool = False
    references: dict[int, int | None] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stages: list[StageCheck] = field(default_factory=list)

    def __bool__(self) -> bool:
        return not self.problems

    def summary(self) -> str:
        """Say what a run would do, or what to fix first."""
        rows = [
            (
                s.stage,
                "stored" if s.is_stored else "to make",
                s.params_name if s.stage != s.params_name else "",
                "" if s.sampling_rate is None else f"{s.sampling_rate:.2f} Hz",
                "" if s.margin_s is None else f"margin {s.margin_s:.3g} s",
            )
            for s in self.stages
        ]
        lines = [_title("LFP v2 check", self.lfp_key), *_align(rows)]
        if self.references:
            lines.append(
                _band_electrodes_line(
                    self.band_electrode_group_name,
                    self.makes_band_electrode_group,
                    self.references,
                )
            )
        lines += _bullets("Warnings", self.warnings)
        if self.problems:
            lines += _bullets("Fix before running", self.problems)
        else:
            lines.append("  Ready to run")
        return "\n".join(lines)


class _Problems(list):
    """Messages of the checks that failed, each starting with its stage."""

    def attempt(self, stage: str, check: Callable, *args) -> Any:
        """Run a check, and keep its message if it fails.

        Returns
        -------
        Any
            What the check returned, or None if it failed.
        """
        try:
            return check(*args)
        except ValueError as err:
            self.append(f"{stage}: {err}")
            return None


@dataclass(frozen=True)
class _LFPTimes:
    """Rate and times of an LFP that is stored or that would be made.

    Parameters
    ----------
    sampling_rate : float
        True rate in Hz.
    segment_times, valid_times : np.ndarray, shape (n, 2), or None
        In seconds. None if the LFP would have none, or should not be used.
    """

    sampling_rate: float
    segment_times: np.ndarray | None
    valid_times: np.ndarray | None


def preflight_lfp_v2(
    nwb_file_name: str,
    lfp_electrode_group_name: str,
    target_interval_list_name: str,
    lfp_params: str = "lowpass_400_1khz",
    artifact_params: str | None = None,
    bands: Sequence[str] | str | None = None,
    band_electrodes: Sequence[int] | None = None,
    references: Mapping[int, int] | None = None,
    band_electrode_group_name: str | None = None,
) -> LFPPreflight:
    """Check a call of ``run_lfp_v2``. Takes the same arguments.

    Nothing is inserted and no signal is read. A check that needs something
    that is missing is left out. Some problems can only be found by the run
    itself, such as signal values that are NaN, timestamps that do not
    increase, and artifacts that leave no valid times.

    Parameters
    ----------
    nwb_file_name, lfp_electrode_group_name, target_interval_list_name, \
lfp_params, artifact_params, bands, band_electrodes, references, \
band_electrode_group_name
        As in ``run_lfp_v2``.

    Returns
    -------
    LFPPreflight
        True if the run can start. ``summary()`` lists the problems found, each
        with its fix, what already exists, the true output rates and the edge
        margins.
    """
    bands = [bands] if isinstance(bands, str) else dict.fromkeys(bands or ())
    lfp_key = {
        "nwb_file_name": nwb_file_name,
        "lfp_electrode_group_name": lfp_electrode_group_name,
        "target_interval_list_name": target_interval_list_name,
        "lfp_params_name": lfp_params,
    }
    problems, warnings, stages = _Problems(), [], []
    attempt = problems.attempt

    # What was asked for, whichever session it is for.
    not_inserted = [
        name
        for table, name in (
            (LFPParams, lfp_params),
            (LFPArtifactParams, artifact_params),
            *((LFPBandParams, band) for band in bands),
        )
        if name in _shipped_names(table)
        and not table & {table.primary_key[0]: name}
    ]
    if not_inserted:
        problems.append(
            f"Parameters: {', '.join(map(repr, not_inserted))} are shipped, "
            "but are not in this database yet. Insert all shipped parameters "
            "with initialize_lfp_v2_defaults()"
        )

    def fetch_row(stage, table, name) -> dict | None:
        if name in not_inserted:
            return None
        return attempt(stage, fetch_params, table, name)

    lfp_row = fetch_row("LFP", LFPParams, lfp_params)
    band_rows = {}
    for band in bands:
        row = fetch_row(band, LFPBandParams, band)
        band_rows[row["lfp_band_params_name"] if row else band] = row
    bands = list(band_rows)
    artifact_row = None
    if artifact_params is not None:
        artifact_row = fetch_row(
            "Artifacts", LFPArtifactParams, artifact_params
        )
        if artifact_row:
            artifact_params = artifact_row["lfp_artifact_params_name"]
            if artifact_row["algorithm"] == "none":
                warnings.append(_NOT_CHECKED)
    elif bands:
        attempt("Artifacts", _ask_for_artifact_params)
    else:
        warnings.append(_NOT_CHECKED)
    if not bands and not (
        band_electrodes is references is band_electrode_group_name is None
    ):
        problems.append(
            "Bands: band_electrodes, references and band_electrode_group_name "
            "are only used for bands. Name at least one band in bands, or "
            "leave them out"
        )

    nwb_file_name = attempt("Session", check_session, nwb_file_name)
    if nwb_file_name is None:
        return LFPPreflight(
            lfp_key,
            artifact_params,
            bands,
            problems=problems,
            warnings=warnings,
        )

    # The LFP.
    session_key = {"nwb_file_name": nwb_file_name}
    lfp_key = use_stored_names(LFPSelection(), {**lfp_key, **session_key})
    members = attempt("LFP", fetch_group_electrodes, lfp_key)
    target = attempt("LFP", fetch_times, session_key, target_interval_list_name)
    raw = attempt("LFP", fetch_raw, nwb_file_name)
    attempt("LFP", check_no_leftover_entry, lfp_key)
    requested = None
    if raw is not None and target is not None:
        requested = attempt("LFP", limit_to_raw, target, raw)
        # Without any data it is a problem, not a warning.
        if requested is not None and (
            missing := _describe_missing(target, requested)
        ):
            warnings.append(missing)
    lfp = None
    stored_lfp = LFPV2 & lfp_key
    if stored_lfp:
        attempt("LFP", stored_lfp.check_electrodes)
        n_problems = len(problems)
        if requested is not None:
            attempt("LFP", stored_lfp.check_times, requested)
        is_changed = len(problems) > n_problems
        lfp = _LFPTimes(
            *stored_lfp.fetch1("lfp_sampling_rate", "segment_times"),
            None if is_changed else _valid_times(stored_lfp),
        )
    elif lfp_row and raw:
        lfp = _plan_lfp(
            problems, nwb_file_name, members or (), lfp_row, raw, requested
        )
    stages.append(
        StageCheck(
            "LFP",
            lfp_key["lfp_params_name"],
            bool(stored_lfp),
            lfp and lfp.sampling_rate,
        )
    )

    # Its artifacts.
    artifact_key = None
    if artifact_row:
        if registered := LFPOutput.LFPV2 & lfp_key:
            artifact_key = _artifact_key(
                lfp_key, registered.fetch1("merge_id"), artifact_params
            )
        is_stored = bool(artifact_key and LFPArtifactDetection & artifact_key)
        stages.append(StageCheck("Artifacts", artifact_params, is_stored))
        if not is_stored:
            artifact_key = None

    # The electrodes of the bands.
    group_name, wanted, is_new = None, {}, False
    if bands and members:
        group_name, wanted, is_new = _choose_band_group(
            problems,
            lfp_key,
            members,
            band_electrodes,
            references,
            band_electrode_group_name,
        )

    # The bands.
    artifacts = None
    if artifact_key:
        artifacts = fetch_artifact_times(artifact_key, wanted.values())
    for band, row in band_rows.items():
        if not (row and lfp):
            continue
        stored_band = artifact_key and LFPBandV2 & _band_key(
            artifact_key, lfp_key, group_name, band
        )
        rate, margin_s = None, None
        if stored_band:
            rate, margin_s = stored_band.fetch1(
                "lfp_band_sampling_rate", "edge_margin_s"
            )
        elif planned := attempt(band, _plan_band, row, lfp.sampling_rate):
            rate, margin = planned
            margin_s = margin / lfp.sampling_rate
            if requested is not None and lfp.valid_times is not None:
                attempt(
                    band, _check_band_times, row, margin, lfp, target, artifacts
                )
        stages.append(StageCheck(band, band, bool(stored_band), rate, margin_s))

    if members and (bad := _describe_bad(members, wanted)):
        warnings.append(bad)
    return LFPPreflight(
        lfp_key=lfp_key,
        artifact_params=artifact_params,
        bands=bands,
        band_electrode_group_name=group_name,
        makes_band_electrode_group=is_new,
        references=wanted,
        problems=problems,
        warnings=warnings,
        stages=stages,
    )


def _shipped_names(table) -> list[str]:
    """Names of the parameters that ``initialize_lfp_v2_defaults`` inserts."""
    return [row[0] for row in table._default_rows]


def _ask_for_artifact_params() -> None:
    """Raise with the choices for ``artifact_params``."""
    stored = LFPArtifactParams().fetch(
        "lfp_artifact_params_name", log_export=False
    )
    names = list(dict.fromkeys([*_shipped_names(LFPArtifactParams), *stored]))
    raise ValueError(
        "artifact_params is needed to make bands and has no default. Choose "
        f"one of {names}, where 'none' keeps the artifacts"
    )


def _plan_lfp(
    problems: _Problems,
    nwb_file_name: str,
    electrodes: Iterable[int],
    params: dict,
    raw: RawSeries,
    requested_times: np.ndarray | None,
) -> _LFPTimes | None:
    """Work out the rate and times of an LFP that was not made yet.

    Parameters
    ----------
    problems : _Problems
        Gets the reasons why ``LFPV2`` could not make it.
    nwb_file_name : str
    electrodes : iterable of int
        Electrodes of the LFP.
    params : dict
        Row of ``LFPParams``.
    raw : RawSeries
    requested_times : np.ndarray, shape (n_intervals, 2), or None
        Target times with valid raw data, if there are any.

    Returns
    -------
    _LFPTimes or None
        None if the LFP would have no rate.
    """
    edges_hz = (params["pass_hz"], params["stop_hz"])

    def design() -> tuple[TimeSegments, int, float, int]:
        check_raw_valid_times(timestamps, raw.valid_times)
        segments = segments_from_valid_times(timestamps, raw.valid_times)
        raw_rate = segments.sampling_rate
        decimation, lfp_rate = plan_decimation(
            raw_rate, params["target_sampling_rate"], edges_hz
        )
        margin = edge_margin_samples(design_filter(edges_hz, raw_rate))
        return segments, decimation, lfp_rate, margin

    def choose_times() -> tuple[np.ndarray, np.ndarray]:
        grid = plan_output(timestamps, segments, requested_times, decimation)
        valid_times = lfp_valid_times(
            grid, timestamps, margin, params["min_segment_s"]
        )
        ends = grid.sample_bounds - [0, 1]
        return np.array([[timestamps[i] for i in e] for e in ends]), valid_times

    path = Nwbfile.get_abs_path(nwb_file_name)
    with open_series(path, raw.object_id) as series:
        problems.attempt("LFP", make_source, series, list(electrodes))
        timestamps = get_timestamps(series)
        designed = problems.attempt("LFP", design)
        if designed is None:
            return None
        segments, decimation, lfp_rate, margin = designed
        times = None
        if requested_times is not None:
            times = problems.attempt("LFP", choose_times)
    return _LFPTimes(lfp_rate, *(times or (None, None)))


def _plan_band(params: dict, lfp_rate: float) -> tuple[float, int]:
    """Work out the rate of a band in Hz, and its margin in LFP samples.

    Raises
    ------
    ValueError
        If the filter or the output rate does not suit the LFP.
    """
    edges_hz = band_edges(params)
    _, band_rate = plan_decimation(
        lfp_rate, params["target_sampling_rate"], edges_hz
    )
    return band_rate, edge_margin_samples(design_filter(edges_hz, lfp_rate))


def _check_band_times(
    params: dict,
    margin: int,
    lfp: _LFPTimes,
    target: Interval,
    artifacts: ArtifactTimes | None,
) -> None:
    """Raise if a band would have no valid times.

    ``artifacts`` is None if they were not searched for yet.
    """
    check_target_has_lfp(target, lfp.valid_times)
    timestamps, segments = evenly_spaced_segments(
        lfp.segment_times, lfp.sampling_rate
    )
    bounds = np.empty((0, 2), dtype=int)
    if artifacts:
        bounds = band_artifact_bounds(
            artifacts, artifacts.by_electrode, timestamps, segments
        )
    band_valid_times(
        timestamps,
        segments,
        target.times,
        lfp.valid_times,
        bounds,
        margin,
        params["min_segment_s"],
    )


def _choose_band_group(
    problems: _Problems,
    lfp_key: dict,
    members: dict[int, bool],
    band_electrodes: Sequence[int] | None,
    references: Mapping[int, int] | None,
    name: str | None,
) -> tuple[str | None, dict[int, int | None], bool]:
    """Find the band electrode group to use, or a name for a new one.

    Parameters
    ----------
    problems : _Problems
        Gets the problems found here.
    lfp_key : dict
        Key with ``nwb_file_name`` and ``lfp_electrode_group_name``.
    members : dict of int to bool
        Electrodes of the LFP, and whether each is marked as bad.
    band_electrodes, references, name
        As given to ``run_lfp_v2``.

    Returns
    -------
    name : str or None
    references : dict of int to int or None
        Reference of each electrode. Empty if they are not valid.
    is_new : bool
        Whether the group has to be made.
    """
    stage = "Band electrodes"
    rows = _look_up(
        LFPBandElectrodeGroup.Electrode,
        {k: lfp_key[k] for k in ("nwb_file_name", "lfp_electrode_group_name")},
    ).fetch(as_dict=True, order_by="KEY", log_export=False)
    stored = {}
    for row in rows:
        group = stored.setdefault(row["lfp_band_electrode_group_name"], {})
        group[row["electrode_id"]] = row["reference_electrode_id"]
    if name is not None:
        name = next((n for n in stored if is_same_name(n, name)), name)

    if name is not None and band_electrodes is references is None:
        wanted = stored.get(name)
        if wanted is None:
            problems.append(
                f"{stage}: there is no band electrode group '{name}' for this "
                f"LFP electrode group, which has {list(stored)}. Choose one of "
                "those, or give band_electrodes to make it"
            )
    else:
        wanted = problems.attempt(
            stage,
            pair_references,
            members if band_electrodes is None else band_electrodes,
            references,
        )
    if wanted is None:
        return name, {}, False
    for check in BAND_ELECTRODE_CHECKS:
        problems.attempt(stage, check, wanted, members)

    if name in stored:
        problems.attempt(stage, check_same_references, stored[name], wanted)
    elif name is None:
        numbered = (f"electrodes_{i}" for i in count(1))
        name = next(numbered)
        while name in stored and stored[name] != wanted:
            name = next(numbered)
        # A group that someone else named is as good as a new one.
        if name not in stored:
            name = next((n for n in stored if stored[n] == wanted), name)
    else:
        problems.attempt(stage, check_group_name, name)
    return name, wanted, name not in stored


# ------------------------------------ Run ------------------------------------


def run_lfp_v2(
    nwb_file_name: str,
    lfp_electrode_group_name: str,
    target_interval_list_name: str,
    lfp_params: str = "lowpass_400_1khz",
    artifact_params: str | None = None,
    bands: Sequence[str] | str | None = None,
    band_electrodes: Sequence[int] | None = None,
    references: Mapping[int, int] | None = None,
    band_electrode_group_name: str | None = None,
) -> LFPRun:
    """Make an LFP, find its artifacts and filter it to bands.

    Runs ``preflight_lfp_v2``, then inserts the selection of each stage and
    populates it. Results that already exist are reused, so the same call
    gives the same ids and adds no rows. What to look at before using the
    results is logged as warnings.

    Parameters
    ----------
    nwb_file_name : str
        Session, as named in ``Session``.
    lfp_electrode_group_name : str
        Electrodes of the LFP. The group must exist: see
        ``describe_lfp_electrodes`` and
        ``LFPElectrodeGroup.create_lfp_electrode_group``.
    target_interval_list_name : str
        Times to keep, for the LFP and the bands. A band loses its edge margin
        at each end of the LFP, so choose a longer interval than you need.
    lfp_params : str, optional
        Name in ``LFPParams``.
    artifact_params : str, optional
        Name in ``LFPArtifactParams``. Needed for bands; ``"none"`` keeps the
        artifacts.
    bands : sequence of str, optional
        Names in ``LFPBandParams``. By default only the LFP is made.
    band_electrodes : sequence of int, optional
        Electrodes to filter to bands. By default all in the group.
    references : mapping of int to int, optional
        Electrode to subtract from each band electrode. Those left out are not
        referenced.
    band_electrode_group_name : str, optional
        Name of the ``LFPBandElectrodeGroup``. On its own it uses that stored
        group. With ``band_electrodes`` or ``references`` it names the group
        they make. By default a group with the same electrodes and references
        is reused, or else ``electrodes_1``, ``electrodes_2``, ... is made.

    Returns
    -------
    LFPRun
        Keys of the results. ``summary()`` says what was made and what to
        look at, ``lfp()`` gives the LFP and ``band(name)`` a band.

    Raises
    ------
    ValueError
        If the preflight found problems. Nothing was inserted.
    RuntimeError
        If a stage failed. The message names it and what was kept. If this
        call inserted the selection of that stage, it is deleted again.
    """
    report = preflight_lfp_v2(
        nwb_file_name,
        lfp_electrode_group_name,
        target_interval_list_name,
        lfp_params=lfp_params,
        artifact_params=artifact_params,
        bands=bands,
        band_electrodes=band_electrodes,
        references=references,
        band_electrode_group_name=band_electrode_group_name,
    )
    if not report:
        raise ValueError(report.summary())

    kept, computed = [], set()

    def make(stage, selection, table, key) -> dict:
        is_new = not selection & key
        key = selection.insert_selection(key)
        if table & key:
            return key
        try:
            table.populate(key)
        except Exception:
            # Or a later populate of the whole table would stop here too.
            if is_new:
                (selection & key).delete_quick()
            raise
        computed.add(stage)
        return key

    lfp_key = report.lfp_key
    with _stage("LFP", kept):
        make("LFP", LFPSelection, LFPV2, lfp_key)
        # Someone may have deleted the entry and kept the LFP.
        if not LFPOutput.LFPV2 & lfp_key:
            LFPOutput.insert1(lfp_key, part_name="LFPV2")
        lfp_merge_id = (LFPOutput.LFPV2 & lfp_key).fetch1("merge_id")

    artifact_key, band_keys = None, {}
    if artifact_params is not None:
        artifact_key = _artifact_key(
            lfp_key, lfp_merge_id, report.artifact_params
        )
        with _stage("Artifacts", kept):
            artifact_key = make(
                "Artifacts",
                LFPArtifactSelection,
                LFPArtifactDetection,
                artifact_key,
            )

    if report.bands:
        with _stage("Band electrodes", kept):
            LFPBandElectrodeGroup.create_group(
                lfp_key["nwb_file_name"],
                lfp_key["lfp_electrode_group_name"],
                report.band_electrode_group_name,
                list(report.references),
                report.references,
            )
    for band in report.bands:
        band_key = _band_key(
            artifact_key, lfp_key, report.band_electrode_group_name, band
        )
        with _stage(band, kept):
            band_keys[band] = make(band, LFPBandSelection, LFPBandV2, band_key)

    run = LFPRun(
        lfp_key=lfp_key,
        lfp_merge_id=lfp_merge_id,
        artifact_key=artifact_key,
        band_keys=band_keys,
        computed=frozenset(computed),
        made_band_electrode_group=report.makes_band_electrode_group,
    )
    for warning in run.warnings:
        logger.warning(f"run_lfp_v2: {warning}")
    return run


@contextmanager
def _stage(name: str, kept: list[str]) -> Iterator[None]:
    """Name the stage in any error, and note it as kept if there is none."""
    try:
        yield
    except Exception as err:
        raise RuntimeError(
            f"run_lfp_v2 failed at the stage '{name}': {err}\n"
            f"Finished stages were kept: {', '.join(kept) or 'none'}. If the "
            "settings are the reason, change them. Otherwise repeat the same "
            "call after a fix, to go on from there"
        ) from err
    kept.append(name)


def _artifact_key(lfp_key: dict, merge_id: UUID, params_name: str) -> dict:
    """Primary key of ``LFPArtifactDetection``."""
    return {
        "nwb_file_name": lfp_key["nwb_file_name"],
        "lfp_merge_id": merge_id,
        "lfp_artifact_params_name": params_name,
    }


def _band_key(
    artifact_key: dict, lfp_key: dict, group_name: str, params_name: str
) -> dict:
    """Primary key of ``LFPBandV2``, for the times of the LFP."""
    return {
        **artifact_key,
        "lfp_electrode_group_name": lfp_key["lfp_electrode_group_name"],
        "lfp_band_electrode_group_name": group_name,
        "lfp_band_params_name": params_name,
        "target_interval_list_name": lfp_key["target_interval_list_name"],
    }


@dataclass(frozen=True)
class LFPRun:
    """What ``run_lfp_v2`` made or reused.

    Parameters
    ----------
    lfp_key : dict
        Primary key of ``LFPV2``.
    lfp_merge_id : UUID
        ``merge_id`` of the LFP in ``LFPOutput``.
    artifact_key : dict or None
        Primary key of ``LFPArtifactDetection``. None if no artifacts were
        searched for.
    band_keys : dict of str to dict
        Primary key of ``LFPBandV2`` for each band, by the name of its
        parameters.
    computed : frozenset of str
        Stages that were computed by this call: ``LFP``, ``Artifacts`` or the
        name of a band. The others were reused.
    made_band_electrode_group : bool
        Whether this call made the band electrode group.
    """

    lfp_key: dict
    lfp_merge_id: UUID
    artifact_key: dict | None = None
    band_keys: dict[str, dict] = field(default_factory=dict)
    computed: frozenset[str] = frozenset()
    made_band_electrode_group: bool = False

    def lfp(self) -> LFPV2:
        """Return ``LFPV2`` restricted to the LFP of this run."""
        return LFPV2 & self.lfp_key

    def band(self, name: str) -> LFPBandV2:
        """Return ``LFPBandV2`` restricted to one band of this run.

        Parameters
        ----------
        name : str
            Name of its parameters, such as ``"theta_5_11"``.

        Returns
        -------
        LFPBandV2
        """
        for stored_name, key in self.band_keys.items():
            if is_same_name(stored_name, name):
                return LFPBandV2 & key
        raise ValueError(
            f"This run has no band '{name}'. It has {list(self.band_keys)}"
        )

    @property
    def references(self) -> dict[int, int | None]:
        """Electrodes of the bands and the reference of each."""
        for key in self.band_keys.values():
            return LFPBandElectrodeGroup.fetch_references(key)
        return {}

    @property
    def warnings(self) -> list[str]:
        """What to look at before using the results."""
        found = []
        if self.artifact_key is None or not _searches(self.artifact_key):
            found.append(_NOT_CHECKED)
        references = self.references
        members = fetch_group_electrodes(self.lfp_key)
        session_key = {"nwb_file_name": self.lfp_key["nwb_file_name"]}
        target = fetch_times(
            session_key, self.lfp_key["target_interval_list_name"]
        )
        raw = fetch_raw(session_key["nwb_file_name"])
        covered = target.intersect(raw.valid_times).times
        if missing := _describe_missing(target, covered):
            found.append(missing)
        if bad := _describe_bad(members, references):
            found.append(bad)
        if left := self._count_artifacts_left(references):
            found.append(
                "some electrodes have artifacts of their own that were not "
                "removed from the bands, because too few other electrodes had "
                f"them. Electrode (number of artifacts): {_counts(left)}. "
                "Look at some with plot_example, because large sharp waves and "
                "dentate spikes can be among them. Leave out the electrodes "
                "with real artifacts"
            )
        return found

    def _count_artifacts_left(
        self, electrodes: Iterable[int]
    ) -> dict[int, int]:
        """Count the artifacts of each electrode that reach valid band times.

        The valid times leave out the artifacts that were removed, so what is
        left was only on too few signal electrodes.
        """
        valid = [_valid_times(self.band(name)) for name in self.band_keys]
        if not valid:
            return {}
        rows = (LFPArtifactDetection.Electrode & self.artifact_key).fetch(
            "electrode_id", "artifact_times", order_by="electrode_id"
        )
        left = {
            int(electrode): int(
                np.any([_overlaps(times, v) for v in valid], axis=0).sum()
            )
            for electrode, times in zip(*rows)
            if electrode in electrodes
        }
        return {electrode: n for electrode, n in left.items() if n}

    def _count_reference_artifacts(self) -> dict[int, int]:
        """Count the artifacts of each reference that the LFP as a whole lacks.

        One that is in both can last a little longer on the reference, so what
        counts is its middle.
        """
        if not self.band_keys:
            return {}
        found = fetch_artifact_times(
            self.artifact_key, self.references.values()
        )
        counts = {
            electrode: int(
                np.sum(~samples_in_intervals(times.mean(axis=1), found.group))
            )
            for electrode, times in found.by_electrode.items()
        }
        return {electrode: n for electrode, n in counts.items() if n}

    def summary(self) -> str:
        """Say what was made or reused, how much is valid and what to check.

        Shares are of all the time that was requested, including any that the
        recording does not cover.
        """
        session_key = {"nwb_file_name": self.lfp_key["nwb_file_name"]}
        target = fetch_times(
            session_key, self.lfp_key["target_interval_list_name"]
        )
        requested_s = _duration(target.times)

        def row(stage, params_name, table, *details):
            share = _duration(_valid_times(table)) / requested_s
            return (
                stage,
                "computed" if stage in self.computed else "reused",
                *details,
                f"valid {share:.1%} of {requested_s:.1f} s",
                params_name,
            )

        lfp = self.lfp()
        rate = lfp.fetch1("lfp_sampling_rate")
        rows = [
            row("LFP", self.lfp_key["lfp_params_name"], lfp, f"{rate:.2f} Hz")
        ]
        if self.artifact_key:
            detection = LFPArtifactDetection & self.artifact_key
            found = "not searched"
            if _searches(self.artifact_key):
                found = f"{len(detection.fetch1('artifact_times'))} found"
            params_name = self.artifact_key["lfp_artifact_params_name"]
            rows.append(row("Artifacts", params_name, detection, found))
        for name in self.band_keys:
            band = self.band(name)
            rate, margin_s = band.fetch1(
                "lfp_band_sampling_rate", "edge_margin_s"
            )
            rows.append(
                row(name, f"margin {margin_s:.3g} s", band, f"{rate:.2f} Hz")
            )

        lines = [_title("LFP v2", self.lfp_key), *_align(rows)]
        electrodes = fetch_group_electrodes(self.lfp_key)
        lines.append(f"  LFP electrodes: {_ranges(electrodes)}")
        for key in list(self.band_keys.values())[:1]:
            lines.append(
                _band_electrodes_line(
                    key["lfp_band_electrode_group_name"],
                    self.made_band_electrode_group,
                    self.references,
                )
            )
        if removed := self._count_reference_artifacts():
            lines.append(
                f"  Artifacts on reference {_counts(removed)} were also removed "
                "from the bands"
            )
        lines.append(f"  LFP merge id: {self.lfp_merge_id}")

        lines += _bullets("Warnings", self.warnings)
        if self.band_keys:
            lines.append(
                "  These bands cannot be used for ripple detection yet"
            )
        return "\n".join(lines)


_NOT_CHECKED = (
    "artifacts were not searched for, so valid times may contain some. Choose "
    "artifact_params, such as 'mad_default', to leave them out"
)


def _searches(artifact_key: dict) -> bool:
    """Whether these artifact parameters search for anything."""
    name = artifact_key["lfp_artifact_params_name"]
    return fetch_params(LFPArtifactParams, name)["algorithm"] != "none"


def _describe_missing(target: Interval, covered: np.ndarray) -> str | None:
    """Say how much of the target the recording does not cover, if any."""
    requested_s = _duration(target.times)
    missing_s = requested_s - _duration(covered)
    if missing_s <= _NOTICEABLE_SHARE * requested_s:
        return None
    return (
        f"the recording has no data for {missing_s:.1f} of the "
        f"{requested_s:.1f} s requested ({missing_s / requested_s:.1%})"
    )


def _describe_bad(
    members: Mapping[int, bool], references: Mapping[int, int | None]
) -> str | None:
    """Name the electrodes that are used but marked as bad, if any."""
    bad = [e for e, is_bad in members.items() if is_bad]
    if not bad:
        return None
    text = f"electrodes marked as bad are in the LFP: {_ranges(bad)}"
    if in_bands := [e for e in bad if e in references]:
        text += f", and in the bands: {_ranges(in_bands)}"
    return text


# ---------------------------------- Look up ----------------------------------


def _look_up(table, restriction):
    """Restrict a table without adding the rows to an export in progress."""
    return table().restrict(restriction, log_export=False)


def find_lfp_results(nwb_file_name: str) -> pd.DataFrame:
    """List the LFPs of ``LFPV2`` and the bands of ``LFPBandV2`` of a session.

    Parameters
    ----------
    nwb_file_name : str
        Session, as named in ``Session``.

    Returns
    -------
    pd.DataFrame
        One row for each result, with ``result`` either ``LFP`` or ``band``.
        Each LFP is followed by its bands. Bands made from an LFP of another
        table come last. Empty if there are no results.

        The other columns are the electrode groups, the parameter names and the
        target interval that it was made from (None where one does not apply),
        its true rate in Hz, the duration of its valid times in seconds, the
        ``merge_id`` of the LFP in ``LFPOutput`` (None if that entry was
        deleted), and the name of its valid times in ``IntervalList``.

    Examples
    --------
    A row restricts the table of its result.

    >>> results = find_lfp_results(nwb_file_name)
    >>> band = LFPBandV2 & results.loc[1].to_dict()
    """
    check_session(nwb_file_name)
    session_key = {"nwb_file_name": nwb_file_name}

    def fetch(table, rate_column) -> list[dict]:
        rows = (
            _look_up(table, session_key)
            .join(IntervalList(), log_export=False)
            .fetch(as_dict=True, order_by="KEY")
        )
        for row in rows:
            row["rate_hz"] = row[rate_column]
            row["valid_s"] = _duration(row["valid_times"])
        return rows

    lfps = fetch(LFPV2, "lfp_sampling_rate")
    bands = fetch(LFPBandV2, "lfp_band_sampling_rate")
    registered = _look_up(LFPOutput.LFPV2, session_key).fetch(
        as_dict=True, log_export=False
    )
    rows = []
    for lfp in lfps:
        lfp["result"] = "LFP"
        lfp["lfp_merge_id"] = next(
            (
                r["merge_id"]
                for r in registered
                if all(r[k] == lfp[k] for k in LFPV2.primary_key)
            ),
            None,
        )
        rows.append(lfp)
        for band in bands:
            if band["lfp_merge_id"] == lfp["lfp_merge_id"]:
                band["lfp_params_name"] = lfp["lfp_params_name"]
                rows.append(band)
    rows += [band for band in bands if "lfp_params_name" not in band]
    if not rows:
        logger.info(
            f"No LFPV2 or LFPBandV2 results for {nwb_file_name} yet. Make some "
            "with run_lfp_v2"
        )
    table = pd.DataFrame(
        [{"result": "band", **row} for row in rows], columns=_RESULT_COLUMNS
    )
    return (
        table.astype(object)
        .where(table.notna(), None)
        .astype({"rate_hz": float, "valid_s": float})
    )


_RESULT_COLUMNS = [
    "result",
    "lfp_electrode_group_name",
    "lfp_params_name",
    "target_interval_list_name",
    "lfp_artifact_params_name",
    "lfp_band_electrode_group_name",
    "lfp_band_params_name",
    "rate_hz",
    "valid_s",
    "lfp_merge_id",
    "interval_list_name",
    "nwb_file_name",
]


def describe_lfp_electrodes(nwb_file_name: str) -> pd.DataFrame:
    """List the electrodes of a session, to choose LFP and band electrodes.

    Parameters
    ----------
    nwb_file_name : str
        Session, as named in ``Session``.

    Returns
    -------
    pd.DataFrame
        One row for each electrode, indexed by ``electrode_id``.

        electrode_group_name
            Its ``ElectrodeGroup``, such as a tetrode or a probe.
        region_name
            Brain region.
        bad_channel
            Whether it is marked as bad.
        lfp_electrode_groups
            Names of the LFP electrode groups that have it, as a list.
    """
    check_session(nwb_file_name)
    session_key = {"nwb_file_name": nwb_file_name}
    electrodes = pd.DataFrame(
        _look_up(Electrode, session_key)
        .join(BrainRegion(), log_export=False)
        .fetch(
            "electrode_id",
            "electrode_group_name",
            "region_name",
            "bad_channel",
            as_dict=True,
            order_by="electrode_id",
        ),
        columns=[
            "electrode_id",
            "electrode_group_name",
            "region_name",
            "bad_channel",
        ],
    )
    electrodes["bad_channel"] = electrodes["bad_channel"] == "True"
    names, members = _look_up(
        LFPElectrodeGroup.LFPElectrode, session_key
    ).fetch(
        "lfp_electrode_group_name",
        "electrode_id",
        order_by="lfp_electrode_group_name",
        log_export=False,
    )
    electrodes["lfp_electrode_groups"] = [
        list(names[members == electrode])
        for electrode in electrodes["electrode_id"]
    ]
    return electrodes.set_index("electrode_id")


# ----------------------------------- Times -----------------------------------


def _valid_times(row) -> np.ndarray:
    """Valid times of one row of a result table, shape (n, 2), in seconds."""
    key = row.fetch1("nwb_file_name", "interval_list_name")
    return (
        IntervalList & dict(zip(("nwb_file_name", "interval_list_name"), key))
    ).fetch1("valid_times")


def _duration(times: np.ndarray) -> float:
    """Total time inside any of the intervals, in seconds.

    Parameters
    ----------
    times : np.ndarray, shape (n, 2)
        Intervals in any order, which may overlap.
    """
    times = np.asarray(times, dtype=float).reshape(-1, 2)
    starts, stops = times[np.argsort(times[:, 0])].T
    reached = np.maximum.accumulate(np.r_[-np.inf, stops])
    return float(
        np.sum(np.maximum(stops - np.maximum(starts, reached[:-1]), 0))
    )


def _overlaps(times: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Mark the intervals that share a time with any of the others.

    Parameters
    ----------
    times : np.ndarray, shape (n, 2)
    others : np.ndarray, shape (m, 2)
        Separate and in order.

    Returns
    -------
    np.ndarray of bool, shape (n,)
    """
    following = np.searchsorted(others[:, 1], times[:, 0])
    starts = np.r_[others[:, 0], np.inf]
    return starts[following] <= times[:, 1]


# ----------------------------------- Text ------------------------------------


def _title(what: str, lfp_key: dict) -> str:
    """First line of a summary."""
    return (
        f"{what}: {lfp_key['nwb_file_name']} / "
        f"{lfp_key['lfp_electrode_group_name']} / "
        f"{lfp_key['target_interval_list_name']}"
    )


def _align(rows: list[tuple[str, ...]]) -> list[str]:
    """Lines of text with the columns of the rows aligned."""
    widths = [max(map(len, column)) for column in zip(*rows)]
    return [
        "  " + "  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip()
        for row in rows
    ]


def _bullets(heading: str, items: list[str]) -> list[str]:
    """Lines of a list under a heading, or none if it is empty."""
    return [f"  {heading}:", *(f"    - {i}" for i in items)] if items else []


def _band_electrodes_line(
    name: str, is_new: bool, references: Mapping[int, int | None]
) -> str:
    """Line that names the band electrodes and their references."""
    by_reference = {}
    for electrode, reference in references.items():
        by_reference.setdefault(reference, []).append(electrode)
    text = "; ".join(
        f"{_ranges(electrodes)} "
        + ("without reference" if reference is None else f"minus {reference}")
        for reference, electrodes in by_reference.items()
    )
    new = ", new" if is_new else ""
    return f"  Band electrodes: {text} (group '{name}'{new})"


def _counts(by_electrode: Mapping[int, int]) -> str:
    """List electrodes, each with its number of artifacts: ``9 (1), 12 (3)``."""
    return ", ".join(f"{e} ({n})" for e, n in by_electrode.items())


def _ranges(electrodes: Iterable[int]) -> str:
    """List numbers, with runs of three or more shortened: ``1, 4-7``."""
    runs = []
    for electrode in sorted(electrodes):
        if runs and electrode == runs[-1][-1] + 1:
            runs[-1].append(electrode)
        else:
            runs.append([electrode])
    return ", ".join(
        f"{run[0]}-{run[-1]}" if len(run) > 2 else ", ".join(map(str, run))
        for run in runs
    )
