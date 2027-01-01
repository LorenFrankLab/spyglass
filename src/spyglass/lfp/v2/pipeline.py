"""Check, make and look up LFP and bands from a notebook.

- ``initialize_lfp_v2_defaults``: insert the shipped parameters.
- ``preflight_lfp_v2``: list what would stop a run, without changing anything.
- ``run_lfp_v2``: make an LFP, find its artifacts and make bands.
- ``find_lfp_results``: list what was already made for a session.
- ``describe_lfp_electrodes``: list the electrodes of a session.

The tables in ``lfp``, ``lfp_artifact`` and ``lfp_band`` can also be used one
by one. Their ``insert_selection`` and ``make`` call the same checks as the
preflight. Only the preflight finds these:

- bands without ``artifact_params``, or band settings without bands
- a raw file that is not on this computer, which new LFPs and bands need
- as warnings: a target that the recording covers only in part, bad electrodes
  in the LFP, and a band above the frequencies of the LFP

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
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import pandas as pd
from datajoint.errors import DuplicateError

from spyglass.common.common_ephys import Electrode
from spyglass.common.common_interval import Interval, IntervalList
from spyglass.common.common_nwbfile import Nwbfile
from spyglass.common.common_region import BrainRegion
from spyglass.lfp.lfp_electrode import LFPElectrodeGroup
from spyglass.lfp.lfp_merge import LFPOutput
from spyglass.lfp.v2.artifacts import ArtifactTimes
from spyglass.lfp.v2.lfp import (
    LFPV2,
    LFPParams,
    LFPSelection,
    fetch_raw,
    limit_to_raw,
)
from spyglass.lfp.v2.lfp_artifact import (
    LFPArtifactDetection,
    LFPArtifactParams,
    LFPArtifactSelection,
)
from spyglass.lfp.v2.lfp_band import (
    LFPBandElectrodeGroup,
    LFPBandParams,
    LFPBandSelection,
    LFPBandV2,
    band_electrode_problems,
    check_group_name,
    check_same_references,
    fetch_artifact_times,
    pair_references,
)
from spyglass.lfp.v2.sources import make_source, open_series
from spyglass.lfp.v2.table_checks import (
    check_session,
    delete_command,
    fetch_group_electrodes,
    fetch_params,
    fetch_times,
    fetch_valid_times,
    is_same_name,
    use_stored_names,
)
from spyglass.lfp.v2.time_segments import (
    check_raw_valid_times,
    estimate_rate,
    get_timestamps,
)
from spyglass.lfp.v2.valid_times import samples_in_intervals
from spyglass.utils import logger

# Requested time outside the recording is reported above this share, which is
# the smallest that the summary can show.
_NOTICEABLE_SHARE = 0.001

# Electrodes named in a message about artifacts.
_MAX_COUNTS = 5


def initialize_lfp_v2_defaults() -> None:
    """Insert the shipped parameters. Safe to repeat.

    Rows that are already stored are kept as they are.
    """
    for table in (LFPParams, LFPArtifactParams, LFPBandParams):
        table.insert_default()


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
        except BaseException as err:
            if not table & key:
                # Or a later populate of the whole table would make this row.
                if is_new:
                    (selection & key).delete_quick()
                raise
            # Another process was faster and made the same result.
            if not isinstance(err, DuplicateError):
                raise
            return key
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

    group_name, makes_group = report.band_electrode_group_name, False
    if report.bands:
        with _stage("Band electrodes", kept):
            groups = _fetch_band_groups(lfp_key)
            if band_electrode_group_name is None:
                # Another process may have taken the name since the preflight.
                group_name = _choose_group_name(groups, report.references)
            makes_group = group_name not in groups
            if groups.get(group_name) != report.references:
                LFPBandElectrodeGroup.create_group(
                    lfp_key["nwb_file_name"],
                    lfp_key["lfp_electrode_group_name"],
                    group_name,
                    list(report.references),
                    report.references,
                )
    for band in report.bands:
        band_key = _band_key(artifact_key, lfp_key, group_name, band)
        with _stage(band, kept):
            band_keys[band] = make(band, LFPBandSelection, LFPBandV2, band_key)

    for warning in report.warnings:
        logger.warning(f"run_lfp_v2: {warning}")
    return LFPRun(
        lfp_key=lfp_key,
        lfp_merge_id=lfp_merge_id,
        artifact_key=artifact_key,
        band_keys=band_keys,
        computed=frozenset(computed),
        references=report.references,
        made_band_electrode_group=makes_group,
        warnings=report.warnings,
    )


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
        Primary key of ``LFPArtifactDetection``. None if ``artifact_params``
        was not given. The parameters ``none`` have a key too.
    band_keys : dict of str to dict
        Primary key of ``LFPBandV2`` for each band, by the name of its
        parameters.
    computed : frozenset of str
        Stages that were computed by this call: ``LFP``, ``Artifacts`` or the
        name of a band. The others were reused.
    references : dict of int to int or None
        Electrodes of the bands and the reference of each.
    made_band_electrode_group : bool
        Whether this call made the band electrode group.
    warnings : list of str
        What to look at before using the results, as found by the preflight.
    """

    lfp_key: dict
    lfp_merge_id: UUID
    artifact_key: dict | None
    band_keys: dict[str, dict]
    computed: frozenset[str]
    references: dict[int, int | None]
    made_band_electrode_group: bool
    warnings: list[str]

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

    def summary(self) -> str:
        """Say what was made or reused, how much is valid and what to check.

        Shares are of all the time that was requested, including any that the
        recording does not cover.
        """
        target = fetch_times(
            self.lfp_key["nwb_file_name"],
            self.lfp_key["target_interval_list_name"],
        )
        requested_s = _duration(target.times)

        def row(stage, params_name, valid_times, *details):
            share = _duration(valid_times) / requested_s
            return (
                stage,
                "computed" if stage in self.computed else "reused",
                *details,
                f"valid {share:.1%} of {requested_s:.1f} s",
                params_name,
            )

        lfp = self.lfp().fetch1()
        rows = [
            row(
                "LFP",
                self.lfp_key["lfp_params_name"],
                fetch_valid_times(lfp),
                f"{lfp['lfp_sampling_rate']:.2f} Hz",
            )
        ]
        if self.artifact_key:
            detection = (LFPArtifactDetection & self.artifact_key).fetch1()
            found = "not searched"
            if _searches(self.artifact_key):
                found = f"{len(detection['artifact_times'])} found"
            params_name = self.artifact_key["lfp_artifact_params_name"]
            rows.append(
                row(
                    "Artifacts",
                    params_name,
                    fetch_valid_times(detection),
                    found,
                )
            )
        valid_times = []
        for name, key in self.band_keys.items():
            band = (LFPBandV2 & key).fetch1()
            valid_times.append(fetch_valid_times(band))
            rows.append(
                row(
                    name,
                    f"margin {band['edge_margin_s']:.3g} s",
                    valid_times[-1],
                    f"{band['lfp_band_sampling_rate']:.2f} Hz",
                )
            )

        lines = [_title("LFP v2", self.lfp_key), *_align(rows)]
        electrodes = fetch_group_electrodes(self.lfp_key)
        lines.append(f"  LFP electrodes: {_ranges(electrodes)}")
        if self.band_keys:
            band_key = next(iter(self.band_keys.values()))
            lines.append(
                _band_electrodes_line(
                    band_key["lfp_band_electrode_group_name"],
                    self.made_band_electrode_group,
                    self.references,
                )
            )
            lines += self._describe_artifacts(valid_times)
        lines.append(f"  LFP merge id: {self.lfp_merge_id}")

        lines += _bullets("Warnings", self.warnings)
        if self.band_keys:
            lines.append(
                "  These bands cannot be used for ripple detection yet"
            )
        return "\n".join(lines)

    def _describe_artifacts(self, valid_times: list[np.ndarray]) -> list[str]:
        """Count the artifacts of single electrodes, as lines of the summary.

        ``valid_times`` has those of each band, shape (n_valid, 2).
        """
        found = fetch_artifact_times(self.artifact_key)
        lines = []
        if removed := _count_on_references(found, self.references):
            lines.append(
                f"  Artifacts on reference {_counts(removed)} were also removed "
                "from the bands"
            )
        left = {e: len(found.left_in(e, *valid_times)) for e in self.references}
        if left := {electrode: n for electrode, n in left.items() if n}:
            lines.append(
                "  Artifacts on too few electrodes to be removed: "
                f"{_counts(left)}. They can be sharp waves or dentate spikes. "
                "Look at some with plot_example("
                f"{max(left, key=left.get)}, left_in=True)"
            )
        return lines


@contextmanager
def _stage(name: str, kept: list[str]) -> Iterator[None]:
    """Name the stage in any error, and note it as kept if there is none."""
    try:
        yield
    except Exception as err:
        raise RuntimeError(
            f"run_lfp_v2 failed at the stage '{name}': "
            f"{type(err).__name__}: {err}\n"
            f"Finished stages were kept: {', '.join(kept) or 'none'}. Fix the "
            "cause and repeat the call to go on from there"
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


def _count_on_references(
    found: ArtifactTimes, references: Mapping[int, int | None]
) -> dict[int, int]:
    """Count the artifacts of each reference that the LFP as a whole lacks.

    One that is in both can last a little longer on the reference, so what
    counts is its middle.
    """
    counts = {}
    for reference in sorted(set(references.values()) - {None}):
        middles = found.by_electrode[reference].mean(axis=1)
        is_in_group = samples_in_intervals(middles, found.group)
        counts[reference] = int(np.sum(~is_in_group))
    return {electrode: n for electrode, n in counts.items() if n}


def _searches(artifact_key: dict) -> bool:
    """Whether these artifact parameters search for anything."""
    name = artifact_key["lfp_artifact_params_name"]
    return fetch_params(LFPArtifactParams, name)["algorithm"] != "none"


# --------------------------------- Preflight ---------------------------------


_NOT_CHECKED = (
    "artifacts were not searched for, so valid times may contain some. Choose "
    "artifact_params, such as 'mad_default', to leave them out"
)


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
    increase, and a target too short to leave any valid times.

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
        with its fix, what already exists, the output rates and the edge
        margins.
    """
    bands = [bands] if isinstance(bands, str) else list(bands or ())
    for name in (lfp_params, artifact_params, *bands):
        if not isinstance(name, str | None):
            raise TypeError(
                "lfp_params, artifact_params and bands take names of stored "
                f"parameters, not {name!r}. Insert the values under a name in "
                "LFPParams, LFPArtifactParams or LFPBandParams first"
            )
    bands = list(dict.fromkeys(bands))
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
            "but not in this database yet. Insert them with "
            "initialize_lfp_v2_defaults()"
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
        problems.append(f"Artifacts: {_choices_of_artifact_params()}")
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
    target = attempt(
        "LFP", fetch_times, nwb_file_name, target_interval_list_name
    )
    raw = attempt("LFP", fetch_raw, nwb_file_name)
    attempt("LFP", LFPOutput.check_no_leftover, "LFPV2", lfp_key)
    requested = None
    if raw is not None and target is not None:
        requested = attempt("LFP", limit_to_raw, target, raw)
        # Without any data it is a problem, not a warning.
        if requested is not None and (
            missing := _describe_missing(target, requested)
        ):
            warnings.append(missing)
    raw_path = Nwbfile.get_abs_path(nwb_file_name)
    lfp_rate = valid_times = None
    stored_lfp = LFPV2 & lfp_key
    if stored_lfp:
        try:
            attempt("LFP", stored_lfp.check_electrodes)
        except FileNotFoundError as err:
            problems.append(
                f"LFP: {err}. Put the file back, or delete the LFP with "
                f"{delete_command('LFPV2', lfp_key)} and make it again"
            )
        lfp_rate = stored_lfp.fetch1("lfp_sampling_rate")
        if requested is not None:
            valid_times = attempt(
                "LFP", _fetch_unchanged_times, stored_lfp, requested
            )
    elif lfp_row and raw:
        try:
            lfp_rate = attempt(
                "LFP",
                _plan_rate,
                problems,
                raw_path,
                members or (),
                lfp_row,
                raw,
            )
        except FileNotFoundError:
            # The check of the raw file below says where to put it.
            pass
    stages.append(
        StageCheck(
            "LFP",
            lfp_key["lfp_params_name"],
            bool(stored_lfp),
            lfp_rate,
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
    for band, row in band_rows.items():
        if not (row and lfp_rate):
            continue
        band_key = artifact_key and _band_key(
            artifact_key, lfp_key, group_name, band
        )
        stored_band = band_key and LFPBandV2 & band_key
        rate, margin_s = None, None
        if stored_band:
            rate, margin_s = stored_band.fetch1(
                "lfp_band_sampling_rate", "edge_margin_s"
            )
            attempt(
                band,
                stored_band.check_references,
                LFPBandElectrodeGroup.fetch_references(band_key),
            )
            if valid_times is not None:
                attempt(
                    band, stored_band.check_times, target.times, valid_times
                )
        elif bandpass := attempt(band, LFPBandParams.design, row, lfp_rate):
            rate, margin_s = bandpass.output_rate, bandpass.margin_s
        stages.append(StageCheck(band, band, bool(stored_band), rate, margin_s))

    makes_file = any(s.stage != "Artifacts" and not s.is_stored for s in stages)
    if makes_file and not Path(raw_path).exists():
        problems.append(
            "Session: the raw file is not on this computer, and part of it is "
            f"copied into each new result file. Download it to {raw_path}"
        )

    lfp_pass_hz = lfp_row["pass_hz"] if lfp_row else np.inf
    if too_high := [
        band
        for band, row in band_rows.items()
        if row and row["high_pass_hz"] > lfp_pass_hz
    ]:
        warnings.append(
            f"{', '.join(too_high)}: the LFP filter weakens or removes "
            f"frequencies above {lfp_pass_hz:g} Hz, which are in this band"
        )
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
        Output rate in Hz. Estimated from the first samples if the LFP is not
        stored yet.
    margin_s : float, optional
        Time beside a gap, artifact or end that is not valid, in seconds.
    """

    stage: str
    params_name: str
    is_stored: bool
    sampling_rate: float | None = None
    margin_s: float | None = None


class _Problems(list):
    """Messages of the checks that failed, each starting with its stage."""

    def attempt(self, stage: str, check: Callable, *args) -> Any:
        """Return what a check returns, or keep its message and return None."""
        try:
            return check(*args)
        except ValueError as err:
            self.append(f"{stage}: {err}")
            return None


def _shipped_names(table) -> list[str]:
    """Names of the parameters that ``initialize_lfp_v2_defaults`` inserts."""
    return [row[0] for row in table._default_rows]


def _choices_of_artifact_params() -> str:
    """Say that ``artifact_params`` is needed, and what it can be."""
    stored = LFPArtifactParams().fetch(
        "lfp_artifact_params_name", log_export=False
    )
    names = list(dict.fromkeys([*_shipped_names(LFPArtifactParams), *stored]))
    return (
        "artifact_params is needed to make bands and has no default. Choose "
        f"one of {names}, where 'none' keeps the artifacts"
    )


def _plan_rate(
    problems: _Problems,
    raw_path: str,
    electrodes: Iterable[int],
    params: dict,
    raw: dict,
) -> float:
    """Work out the rate of an LFP that was not made yet in Hz, or raise.

    ``problems`` gets what is wrong with its electrodes.
    """
    with open_series(raw_path, raw["raw_object_id"]) as series:
        problems.attempt("LFP", make_source, series, list(electrodes))
        timestamps = get_timestamps(series)
        check_raw_valid_times(timestamps, raw["valid_times"])
        return LFPParams.design(params, estimate_rate(timestamps)).output_rate


def _fetch_unchanged_times(
    stored_lfp: LFPV2, requested_times: np.ndarray
) -> np.ndarray:
    """Fetch the valid times of an LFP, or raise if its times changed."""
    stored_lfp.check_times(requested_times)
    return fetch_valid_times(stored_lfp.fetch1())


def _choose_band_group(
    problems: _Problems,
    lfp_key: dict,
    members: dict[int, bool],
    band_electrodes: Sequence[int] | None,
    references: Mapping[int, int] | None,
    name: str | None,
) -> tuple[str | None, dict[int, int | None], bool]:
    """Find the band electrode group to use, or a name for a new one.

    ``members`` has the electrodes of the LFP, and whether each is marked as
    bad. ``problems`` gets the problems found here.

    Returns
    -------
    name : str or None
    references : dict of int to int or None
        Reference of each electrode. Empty if they are not valid.
    is_new : bool
        Whether the group has to be made.
    """
    stage = "Band electrodes"
    stored = _fetch_band_groups(lfp_key)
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
    problems += [
        f"{stage}: {problem}"
        for problem in band_electrode_problems(wanted, members)
    ]

    if name in stored:
        problems.attempt(stage, check_same_references, stored[name], wanted)
    elif name is None:
        name = _choose_group_name(stored, wanted)
    else:
        problems.attempt(stage, check_group_name, name)
    return name, wanted, name not in stored


def _fetch_band_groups(lfp_key: dict) -> dict[str, dict[int, int | None]]:
    """Fetch the references of every band electrode group of an LFP, by name."""
    rows = _look_up(
        LFPBandElectrodeGroup.Electrode,
        {k: lfp_key[k] for k in ("nwb_file_name", "lfp_electrode_group_name")},
    ).fetch(as_dict=True, order_by="KEY", log_export=False)
    groups = {}
    for row in rows:
        group = groups.setdefault(row["lfp_band_electrode_group_name"], {})
        group[row["electrode_id"]] = row["reference_electrode_id"]
    return groups


def _choose_group_name(
    stored: Mapping[str, dict[int, int | None]],
    wanted: Mapping[int, int | None],
) -> str:
    """Name a stored group with these references, or a new one."""
    numbered = (f"electrodes_{i}" for i in count(1))
    name = next(numbered)
    while name in stored and stored[name] != wanted:
        name = next(numbered)
    # A group that someone else named is as good as a new one.
    if name not in stored:
        name = next((n for n in stored if stored[n] == wanted), name)
    return name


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

        ``electrodes`` lists the electrodes: for an LFP, those that its group
        has now. ``references`` has the electrode that was subtracted from each
        band electrode, for those that have one.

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

    members = {}
    for member in _look_up(LFPElectrodeGroup.LFPElectrode, session_key).fetch(
        "lfp_electrode_group_name",
        "electrode_id",
        as_dict=True,
        order_by="electrode_id",
        log_export=False,
    ):
        # A row inserted by hand can spell the name in another case.
        name = member["lfp_electrode_group_name"].casefold()
        members.setdefault(name, []).append(member["electrode_id"])

    def lfp_key(row) -> tuple:
        return tuple(row[k] for k in LFPV2.primary_key)

    for band in bands:
        references = band["electrode_references"]
        band["electrodes"] = list(references)
        band["references"] = {
            electrode: reference
            for electrode, reference in references.items()
            if reference is not None
        }

    merge_ids = {lfp_key(row): row["merge_id"] for row in registered}
    rows = []
    for lfp in lfps:
        lfp["result"] = "LFP"
        lfp["electrodes"] = members[lfp["lfp_electrode_group_name"].casefold()]
        lfp["lfp_merge_id"] = merge_ids.get(lfp_key(lfp))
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
    "electrodes",
    "references",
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
    columns = [
        "electrode_id",
        "electrode_group_name",
        "region_name",
        "bad_channel",
    ]
    electrodes = pd.DataFrame(
        _look_up(Electrode, session_key)
        .join(BrainRegion(), log_export=False)
        .fetch(*columns, as_dict=True, order_by="electrode_id"),
        columns=columns,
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


def _look_up(table, restriction):
    """Restrict a table without adding the rows to an export in progress."""
    return table().restrict(restriction, log_export=False)


# ----------------------------------- Times -----------------------------------


def _duration(times: np.ndarray) -> float:
    """Total time inside any of the intervals, shape (n, 2), in seconds."""
    merged = Interval(np.asarray(times), warn=False).union([])
    return float(np.sum(np.diff(merged.times)))


# ------------------------------------ Text -----------------------------------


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
    """List the electrodes with most artifacts: ``12 (3), 9 (1)``."""
    most = sorted(by_electrode.items(), key=lambda item: -item[1])[:_MAX_COUNTS]
    others = len(by_electrode) - len(most)
    return ", ".join(f"{e} ({n})" for e, n in most) + (
        f" and {others} others" if others else ""
    )


def _ranges(electrodes: Iterable[int]) -> str:
    """List numbers, with runs of three or more shortened: ``1, 4-7``."""
    parts = []
    for first, last in Interval.from_inds(list(electrodes)):
        if last - first > 1:
            parts.append(f"{first}-{last}")
        else:
            parts += map(str, range(first, last + 1))
    return ", ".join(parts)
