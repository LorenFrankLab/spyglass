"""Deterministic, content-addressed identities for v2 selection rows.

Each selection's primary key is a ``uuid5`` of its canonical logical identity,
so the primary-key constraint (not a check-then-insert race) deduplicates
concurrent inserts.

Values are canonicalized by :mod:`spyglass.utils.identity`.
"""

from __future__ import annotations

import uuid
from collections.abc import Collection, Mapping

import numpy as np

from spyglass.utils.identity import parse_uuid, sha256_json
from spyglass.utils.identity import deterministic_id as _deterministic_id
from spyglass.spikesorting.v2._core.signal_math import (
    normalize_manual_exclusions,
    normalize_spans,
)
from spyglass.spikesorting.v2.exceptions import DuplicateSelectionError

V2_SELECTION_NAMESPACE = uuid.uuid5(
    uuid.NAMESPACE_DNS, "spyglass.spikesorting.v2.selection"
)

RECORDING_IDENTITY_FIELDS = (
    "nwb_file_name",
    "sort_group_id",
    "interval_list_name",
    "preprocessing_params_name",
    "team_name",
)


def deterministic_id(kind: str, payload: dict) -> uuid.UUID:
    """Derive a selection's primary-key UUID from its logical identity.

    Payloads for part-bearing tables must include ``source_kind``.

    Parameters
    ----------
    kind : str
        Selection-table namespace: ``"recording"``,
        ``"artifact_detection"``, or ``"sorting"``.
    payload : dict
        The full logical identity of the selection.

    Returns
    -------
    uuid.UUID
        The deterministic ``uuid5`` primary key for the selection.
    """
    return _deterministic_id(V2_SELECTION_NAMESPACE, kind, payload)


def evaluation_selection_id(identity: dict, curation_uuid) -> uuid.UUID:
    """Return the ``curation_evaluation_id`` of a selection.

    Parameters
    ----------
    identity : dict
        The selection's ``sorting_id``, ``curation_id``,
        ``metric_params_name``, ``auto_curation_rules_name``,
        ``metric_waveform_params_name`` and ``observation_version``.
    curation_uuid
        The evaluated curation's ``curation_uuid``.

    Returns
    -------
    uuid.UUID
        The deterministic ``uuid5`` primary key.
    """
    return deterministic_id(
        "curation_evaluation",
        {**identity, "curation_uuid": str(curation_uuid)},
    )


def recording_identity_payload(key: dict) -> dict:
    """Build a ``RecordingSelection`` logical-identity payload.

    The identity is :data:`RECORDING_IDENTITY_FIELDS`. ``recording_id`` is
    accepted but not hashed. Extra fields are rejected so a joined dict cannot
    silently change the id.

    Parameters
    ----------
    key : dict
        The supplied ``RecordingSelection`` fields, including the FK set
        and possibly the ``recording_id`` PK.

    Returns
    -------
    dict
        The canonical FK identity payload, ordered as
        :data:`RECORDING_IDENTITY_FIELDS`.

    Raises
    ------
    ValueError
        If a required identity field is missing, or if ``key`` contains a
        field other than the identity fields and optional ``recording_id``.
    """
    allowed = set(RECORDING_IDENTITY_FIELDS) | {"recording_id"}
    extra = sorted(set(key) - allowed)
    if extra:
        raise ValueError(
            "RecordingSelection.insert_selection received unknown field(s) "
            f"{extra}. Pass only {list(RECORDING_IDENTITY_FIELDS)} and the "
            "optional recording_id; extra joined/fetched columns would change "
            "the deterministic recording_id."
        )
    missing = [field for field in RECORDING_IDENTITY_FIELDS if field not in key]
    if missing:
        raise ValueError(
            "RecordingSelection.insert_selection requires field(s) "
            f"{missing}. Required identity fields are "
            f"{list(RECORDING_IDENTITY_FIELDS)}."
        )
    return {field: key[field] for field in RECORDING_IDENTITY_FIELDS}


def artifact_detection_identity_payload(
    *,
    artifact_detection_params_name,
    recording_id=None,
    shared_artifact_group_name=None,
    nwb_file_name=None,
    member_recording_ids=None,
    manual_excluded_times=None,
) -> dict:
    """Build an artifact-detection selection logical-identity payload.

    Exactly one of ``recording_id`` or ``shared_artifact_group_name`` must be
    given. ``source_kind`` keeps the two source kinds from aliasing. A shared
    group's identity is its session, name and member set, so a group of the
    same name in another session, or with other members, gets another id.

    Parameters
    ----------
    artifact_detection_params_name : str
        Name of the ``ArtifactDetectionParameters`` row.
    recording_id : optional
        The single-recording source id. Mutually exclusive with
        ``shared_artifact_group_name``. Default ``None``.
    shared_artifact_group_name : optional
        The cross-recording shared-group source name. Mutually exclusive
        with ``recording_id``. Default ``None``.
    nwb_file_name : str, optional
        The shared group's session. Required with
        ``shared_artifact_group_name``.
    member_recording_ids : iterable, optional
        The shared group's member ``recording_id`` values; order does not
        matter. Required (non-empty) with ``shared_artifact_group_name``.
    manual_excluded_times : optional
        Manual exclusion intervals; hashed into the identity when non-empty.

    Returns
    -------
    dict
        The logical-identity payload, with an explicit ``source_kind``.

    Raises
    ------
    ValueError
        If neither or both of ``recording_id`` and
        ``shared_artifact_group_name`` are given, or a shared group lacks its
        session or members.
    """
    if (recording_id is None) == (shared_artifact_group_name is None):
        raise ValueError(
            "artifact_detection_identity_payload requires exactly one source: "
            "recording_id xor shared_artifact_group_name."
        )

    exclusions = normalize_manual_exclusions(manual_excluded_times)
    manual = (
        {
            "manual_exclusions_hash": sha256_json(
                exclusions, separators=(", ", ": ")
            )
        }
        if exclusions
        else {}
    )
    if recording_id is not None:
        return {
            **manual,
            "source_kind": "recording",
            "artifact_detection_params_name": artifact_detection_params_name,
            "recording_id": recording_id,
        }
    members = sorted(str(rid) for rid in member_recording_ids or ())
    if nwb_file_name is None or not members:
        raise ValueError(
            "artifact_detection_identity_payload: a shared artifact group "
            "source needs its nwb_file_name and member_recording_ids."
        )
    return {
        **manual,
        "source_kind": "shared_artifact_group",
        "artifact_detection_params_name": artifact_detection_params_name,
        "nwb_file_name": nwb_file_name,
        "shared_artifact_group_name": shared_artifact_group_name,
        "member_set_hash": sha256_json(members, separators=(", ", ": ")),
    }


def recording_input_hash(
    *,
    electrode_ids,
    reference_mode,
    reference_electrode_id,
    interpolated_bad_channel_ids,
    saved_intervals,
) -> str:
    """Content-address a recording's RESOLVED construction inputs.

    Electrode membership, reference, interpolated bad channels and the saved
    time intervals can change outside the FK identity. The hash is part of
    ``recording_id`` and is stored on ``RecordingSelection`` so ``make_fetch``
    rejects drift. Id sets are order-independent.

    Parameters
    ----------
    electrode_ids : iterable
        The sort group's member electrode ids (``int`` or integer-like).
    reference_mode : str
        The sort group's ``reference_mode``.
    reference_electrode_id : int or None
        The specific-reference electrode id, or ``None`` for non-specific modes.
    interpolated_bad_channel_ids : iterable
        The resolved interior bad-channel ids re-included on the ``interpolate``
        path; empty on ``remove`` / ``none``.
    saved_intervals : array_like
        The ``[start, end]`` seconds the recording is cut to, shape
        ``(n_intervals, 2)``: the sort interval intersected with the raw valid
        times after ``min_segment_length`` filtering. Hashed as exact floats.

    Returns
    -------
    str
        The 64-char sha256 hex digest of the canonicalized inputs.
    """
    payload = {
        "electrode_ids": sorted(int(e) for e in electrode_ids),
        "reference_mode": str(reference_mode),
        "reference_electrode_id": (
            None
            if reference_electrode_id is None
            else int(reference_electrode_id)
        ),
        "interpolated_bad_channel_ids": sorted(
            int(c) for c in interpolated_bad_channel_ids
        ),
        "saved_intervals": [
            [float(start), float(end)] for start, end in saved_intervals
        ],
    }
    return sha256_json(payload)


def sorting_identity_payload(
    *,
    sorter: str,
    sorter_params_name: str,
    recording_id=None,
    concat_recording_id=None,
    artifact_detection_id=None,
    motion_corrected_recording_id=None,
) -> dict:
    """Build a ``SortingSelection`` logical-identity payload.

    ``source_kind`` keeps recording and concat sources from aliasing. Concat
    sources carry no ``artifact_detection_id``. The motion term is omitted, not
    ``None``, for an uncorrected sort.

    Parameters
    ----------
    sorter : str
        Sorter name.
    sorter_params_name : str
        Name of the ``SorterParameters`` row.
    recording_id : optional
        The single-session recording source id. Mutually exclusive with
        ``concat_recording_id``. Default ``None``.
    concat_recording_id : optional
        The concatenated-recording source id. Mutually exclusive with
        ``recording_id``. Default ``None``.
    artifact_detection_id : optional
        The optional artifact-detection pass id (recording source only),
        normalized to a ``uuid.UUID``; ``None`` is the "no artifact-detection
        pass" form. Default ``None``.
    motion_corrected_recording_id : optional
        The ``MotionCorrectedRecording`` the sort reads instead of its
        source's own traces, for either source kind; ``None`` (the default)
        means the sort reads the source's traces.

    Returns
    -------
    dict
        The logical-identity payload, with an explicit ``source_kind``.

    Raises
    ------
    ValueError
        If neither or both of ``recording_id`` and ``concat_recording_id``
        are given, or if a concat source has an ``artifact_detection_id``.
    """
    if (recording_id is None) == (concat_recording_id is None):
        raise ValueError(
            "sorting_identity_payload requires exactly one source: "
            "recording_id xor concat_recording_id."
        )
    if concat_recording_id is not None:
        if artifact_detection_id is not None:
            raise ValueError(
                "sorting_identity_payload: a concat source cannot carry an "
                "artifact_detection_id; configure member masks on the concat selection."
            )
        payload = {
            "source_kind": "concat",
            "concat_recording_id": concat_recording_id,
            "sorter": sorter,
            "sorter_params_name": sorter_params_name,
        }
    else:
        if artifact_detection_id is not None:
            artifact_detection_id = uuid.UUID(str(artifact_detection_id))
        payload = {
            "source_kind": "recording",
            "recording_id": recording_id,
            "sorter": sorter,
            "sorter_params_name": sorter_params_name,
            "artifact_detection_id": artifact_detection_id,
        }
    if motion_corrected_recording_id is not None:
        payload["motion_corrected_recording_id"] = uuid.UUID(
            str(motion_corrected_recording_id)
        )
    return payload


def reject_unknown_fields(key, allowed, *, caller: str) -> None:
    """Refuse a selection key carrying a field outside ``allowed``.

    Parameters
    ----------
    key : Mapping
        The caller's selection key.
    allowed : set of str
        Every field the selection accepts.
    caller : str
        Names the refusing method in the message.

    Raises
    ------
    ValueError
        If ``key`` has a field not in ``allowed``.
    """
    extra = sorted(set(key) - set(allowed))
    if extra:
        raise ValueError(
            f"{caller} received unknown field(s) {extra}; pass only "
            f"{sorted(allowed)}."
        )


def assert_supplied_id_matches(supplied, deterministic, *, field: str) -> None:
    """Reject a caller-supplied selection PK that is not the deterministic id.

    Parameters
    ----------
    supplied : uuid.UUID, str, or None
        The caller-supplied selection PK. ``None`` is a no-op.
    deterministic : uuid.UUID
        The id derived from the selection's logical identity.
    field : str
        Name of the PK field, used in the error message.

    Raises
    ------
    ValueError
        If ``supplied`` is non-``None`` and does not equal
        ``deterministic`` (including when it is not a well-formed UUID).
    """
    if supplied is None:
        return
    if isinstance(supplied, uuid.UUID):
        normalized = supplied
    elif isinstance(supplied, str):
        normalized = parse_uuid(supplied)  # None if not a well-formed UUID
    else:
        normalized = None
    if normalized != deterministic:
        raise ValueError(
            f"insert_selection: supplied {field}={supplied!r} does not match "
            f"the deterministic id {deterministic} derived from the "
            f"selection's logical identity. Omit {field}; the id is "
            "content-addressed from the logical fields."
        )


def existing_selection_pk(
    master_ids: Collection,
    canonical_id: uuid.UUID,
    *,
    table_name: str,
    pk_field: str,
    identity: Mapping,
) -> dict | None:
    """Return the canonical PK among a selection's matching masters, or None.

    Any id other than ``canonical_id`` came from a raw ``insert`` bypass.

    Parameters
    ----------
    master_ids : Collection
        Primary-key values of the matching master rows, shape
        ``(n_matches,)``. Iteration order sets the order of the ids in the
        error message.
    canonical_id : uuid.UUID
        The deterministic id derived from the selection's logical identity.
    table_name : str
        The selection table's name, for the error message.
    pk_field : str
        Name of the table's primary-key field.
    identity : Mapping
        The logical identity the masters matched, for the error message.

    Returns
    -------
    dict or None
        ``{pk_field: canonical_id}`` when a master matches, else ``None``.

    Raises
    ------
    DuplicateSelectionError
        If any matching master's id is not ``canonical_id``.
    """
    bypassed = [
        str(master_id) for master_id in master_ids if master_id != canonical_id
    ]
    if bypassed:
        raise DuplicateSelectionError(
            f"{table_name} has {len(bypassed)} duplicate selection row(s) "
            f"for logical identity {dict(identity)} whose {pk_field} is not "
            f"the deterministic id {canonical_id}: {bypassed}. A "
            "non-deterministic row comes from a raw insert bypassing "
            f"insert_selection; drop it and re-insert via "
            f"{table_name}.insert_selection()."
        )
    return {pk_field: canonical_id} if len(master_ids) else None


def motion_corrected_identity_payload(
    *,
    motion_estimate_id,
    motion_interpolation_params_name: str,
    resolved_params_hash: str,
    spikeinterface_version: str,
    motion_interpolation_algorithm_version: int,
) -> dict:
    """The logical identity a ``motion_corrected_recording_id`` is derived from.

    Parameters
    ----------
    motion_estimate_id : uuid.UUID or str
        The saved estimate (it carries the source, mask, estimation recipe,
        SpikeInterface version and estimation algorithm version).
    motion_interpolation_params_name : str
    resolved_params_hash : str
        :func:`resolved_params_hash` of the resolved interpolation.
    spikeinterface_version : str
        SpikeInterface whose ``interpolate_motion`` applies the estimate.
    motion_interpolation_algorithm_version : int

    Returns
    -------
    dict
        Payload for ``_core.selection_identity.deterministic_id``.
    """
    return {
        "motion_estimate_id": motion_estimate_id,
        "motion_interpolation_params_name": motion_interpolation_params_name,
        "resolved_params_hash": resolved_params_hash,
        "spikeinterface_version": spikeinterface_version,
        "motion_interpolation_algorithm_version": int(
            motion_interpolation_algorithm_version
        ),
    }


def motion_estimate_identity_payload(
    *,
    source_kind: str,
    source_id,
    source_content_hash: str,
    artifact_detection_id,
    motion_estimation_params_name: str,
    resolved_params_hash: str,
    spikeinterface_version: str,
    motion_algorithm_version: int,
) -> dict:
    """The logical identity a ``motion_estimate_id`` is derived from.

    ``artifact_detection_id`` is omitted (not encoded as ``null``) when there
    is no artifact pass.

    Parameters
    ----------
    source_kind : {"recording", "concatenated_recording"}
    source_id : uuid.UUID or str
        The ``recording_id`` or ``concat_recording_id``.
    source_content_hash : str
        The source artifact's persisted ``content_hash``.
    artifact_detection_id : uuid.UUID, str or None
    motion_estimation_params_name : str
    resolved_params_hash : str
        :func:`resolved_params_hash` of the resolved configuration.
    spikeinterface_version : str
    motion_algorithm_version : int

    Returns
    -------
    dict
        Payload for ``_core.selection_identity.deterministic_id``.
    """
    payload = {
        "source_kind": source_kind,
        "source_id": source_id,
        "source_content_hash": source_content_hash,
        "motion_estimation_params_name": motion_estimation_params_name,
        "resolved_params_hash": resolved_params_hash,
        "spikeinterface_version": spikeinterface_version,
        "motion_algorithm_version": int(motion_algorithm_version),
    }
    if artifact_detection_id is not None:
        payload["artifact_detection_id"] = artifact_detection_id
    return payload


def motion_input_hash(
    *,
    source_content_hash: str,
    artifact_detection_id,
    n_samples: int,
    sampling_frequency: float,
    continuity_spans,
    continuity_start_s,
    continuity_end_s,
    statistics_spans,
    channel_ids,
    channel_locations,
    resolved_params_hash: str,
) -> str:
    """SHA-256 of everything an estimate was computed from.

    The source content, mask choice, frame spans and the continuity spans'
    first and last timestamps, estimation channels and their positions, and
    the resolved configuration (which holds the gap cap). Two estimates with
    the same fingerprint read the same valid samples on the same estimation
    clock and geometry with the same settings.

    Returns
    -------
    str
        64-character hex digest.
    """
    payload = {
        "source_content_hash": str(source_content_hash),
        "artifact_detection_id": (
            None
            if artifact_detection_id is None
            else str(artifact_detection_id)
        ),
        "n_samples": int(n_samples),
        "sampling_frequency": float(sampling_frequency),
        "continuity_spans": [
            list(span) for span in normalize_spans(continuity_spans)
        ],
        "continuity_start_s": np.asarray(
            continuity_start_s, dtype=np.float64
        ).tolist(),
        "continuity_end_s": np.asarray(
            continuity_end_s, dtype=np.float64
        ).tolist(),
        "statistics_spans": [
            list(span) for span in normalize_spans(statistics_spans)
        ],
        "channel_ids": [str(c) for c in np.asarray(channel_ids).tolist()],
        "channel_locations": np.asarray(
            channel_locations, dtype=float
        ).tolist(),
        "resolved_params_hash": str(resolved_params_hash),
    }
    return sha256_json(payload)
