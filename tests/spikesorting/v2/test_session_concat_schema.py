"""SessionGroup / ConcatenatedRecording schema-shape invariants."""

from __future__ import annotations

import pytest

from tests.spikesorting.v2._ingest_helpers import foreign_key_checks_off


@pytest.mark.usefixtures("dj_conn")
def test_session_group_member_index_unique_within_master():
    """Two members sharing ``(group, member_index)`` collide.

    Inserted with FK checks off, since upstream FKs are irrelevant here.
    """
    import datajoint as dj

    from spyglass.spikesorting.v2.session_group import SessionGroup

    owner, group = "a31_team", "a31_group"
    with foreign_key_checks_off():
        try:
            SessionGroup.insert1(
                {
                    "session_group_owner": owner,
                    "session_group_name": group,
                    "description": "a31 uniqueness probe",
                },
                allow_direct_insert=True,
            )
            member = {
                "session_group_owner": owner,
                "session_group_name": group,
                "member_index": 0,
                "nwb_file_name": "a31_x_.nwb",
                "sort_group_id": 0,
                "interval_list_name": "raw data valid times",
                "team_name": owner,
            }
            SessionGroup.Member.insert1(member, allow_direct_insert=True)
            # Same (group, member_index), different downstream fields -> collision.
            dup = {**member, "sort_group_id": 1}
            with pytest.raises(dj.errors.DuplicateError):
                SessionGroup.Member.insert1(dup, allow_direct_insert=True)
        finally:
            (
                SessionGroup.Member
                & {
                    "session_group_owner": owner,
                    "session_group_name": group,
                }
            ).delete_quick()
            (
                SessionGroup
                & {
                    "session_group_owner": owner,
                    "session_group_name": group,
                }
            ).delete_quick()


@pytest.mark.usefixtures("dj_conn")
def test_concatenated_recording_has_total_duration_s_column():
    """``ConcatenatedRecording`` declares ``total_duration_s`` (unlike
    ``Recording.duration_s``)."""
    from spyglass.spikesorting.v2.session_group import ConcatenatedRecording

    assert "total_duration_s" in ConcatenatedRecording.heading.attributes


@pytest.mark.usefixtures("dj_conn")
def test_concat_selection_stores_member_set_hash():
    """``ConcatenatedRecordingSelection`` stores the member-set hash as a
    secondary attribute."""
    from spyglass.spikesorting.v2.session_group import (
        ConcatenatedRecordingSelection,
    )

    attrs = ConcatenatedRecordingSelection.heading.attributes
    assert "member_set_hash" in attrs
    assert "member_set_hash" not in ConcatenatedRecordingSelection.primary_key


@pytest.mark.usefixtures("dj_conn")
def test_concat_selection_member_snapshot_part_shape():
    """The frozen ``MemberSnapshot`` part captures each member's logical identity
    plus its ``Recording`` content hash, keyed by ``member_index``.

    Plain columns, not FKs, so later edits upstream cannot cascade into it.
    """
    from spyglass.spikesorting.v2.session_group import (
        ConcatenatedRecordingSelection,
    )

    snapshot = ConcatenatedRecordingSelection.MemberSnapshot
    attrs = snapshot.heading.attributes
    for column in (
        "member_index",
        "nwb_file_name",
        "sort_group_id",
        "interval_list_name",
        "team_name",
        "recording_id",
        "recording_content_hash",
    ):
        assert column in attrs, column
    assert "member_index" in snapshot.primary_key
    from spyglass.spikesorting.v2.artifact import RecordingArtifactDetection
    from spyglass.spikesorting.v2.recording import Recording

    assert set(snapshot.parents()) == {
        ConcatenatedRecordingSelection.full_table_name,
        Recording.full_table_name,
        RecordingArtifactDetection.full_table_name,
    }
    assert attrs["artifact_detection_id"].nullable


@pytest.mark.usefixtures("dj_conn")
def test_concat_tables_carry_no_motion_correction():
    """Concatenation applies no motion correction, so neither the concat
    selection identity nor the materialized row names a motion recipe or
    preset."""
    from spyglass.spikesorting.v2.session_group import (
        ConcatenatedRecording,
        ConcatenatedRecordingSelection,
    )

    assert ConcatenatedRecordingSelection._IDENTITY_FIELDS == (
        "session_group_owner",
        "session_group_name",
        "preprocessing_params_name",
    )
    for table in (ConcatenatedRecordingSelection, ConcatenatedRecording):
        assert not any(
            "motion" in name for name in table.heading.attributes
        ), table.__name__
