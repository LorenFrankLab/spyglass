"""Database-backed tests for UnitAnnotation unit ids and their remapping."""

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from tests.spikesorting._annotation_fixtures import (
    FakeSpikeSortingOutput,
    clear_annotation_tables,
    stored_unit_ids,
)

pytestmark = pytest.mark.integration

SPARSE_IDS = [2, 3, 4, 10]
DENSE_IDS = [0, 1, 2, 3]


def _units(unit_ids):
    """A units table whose spike times encode each unit's NWB id."""
    return pd.DataFrame(
        {"spike_times": [np.array([unit_id + 0.1]) for unit_id in unit_ids]},
        index=pd.Index(unit_ids),
    )


@pytest.fixture
def annotation_case(annotation_table, monkeypatch):
    """Insert sparse and dense namespaces with positional annotation ids."""
    import spyglass.spikesorting.analysis.v1.unit_annotation as module

    sparse_id = uuid4()
    dense_id = uuid4()
    payloads = {
        sparse_id: {"object_id": _units(SPARSE_IDS)},
        dense_id: {"object_id": _units(DENSE_IDS)},
    }
    monkeypatch.setattr(
        module, "SpikeSortingOutput", FakeSpikeSortingOutput(payloads)
    )

    annotation_table.insert(
        [
            {"spikesorting_merge_id": merge_id, "unit_id": unit_id}
            for merge_id in (sparse_id, dense_id)
            for unit_id in range(4)
        ]
    )
    annotation_table.Annotation.insert(
        [
            {
                "spikesorting_merge_id": sparse_id,
                "unit_id": unit_id,
                "annotation": f"annotation-{unit_id}",
                "label": f"label-{unit_id}",
                "quantification": unit_id + 0.5,
            }
            for unit_id in range(4)
        ]
    )

    yield {
        "table": annotation_table,
        "sparse_id": sparse_id,
        "dense_id": dense_id,
        "payloads": payloads,
    }

    clear_annotation_tables(annotation_table)


def _fetch_rows(relation):
    """Return fetched rows in deterministic primary-key order."""
    return sorted(
        relation.fetch(as_dict=True),
        key=lambda row: tuple(str(row[key]) for key in relation.primary_key),
    )


def _payload(table, merge_id):
    """Annotation contents of one merge, without unit ids, sorted."""
    return sorted(
        (row["annotation"], row["label"], row["quantification"])
        for row in (
            table.Annotation & {"spikesorting_merge_id": merge_id}
        ).fetch(as_dict=True)
    )


@pytest.mark.parametrize(
    "merge, namespace", [("sparse_id", SPARSE_IDS), ("dense_id", DENSE_IDS)]
)
def test_fetch_selects_by_nwb_unit_id(annotation_case, merge, namespace):
    """unit_id 3 returns NWB unit 3's spikes, whatever its position."""
    case = annotation_case
    merge_id = case[merge]
    case["table"].insert1(
        {"spikesorting_merge_id": merge_id, "unit_id": 3}, skip_duplicates=True
    )

    spikes, unit_ids = (
        case["table"] & {"spikesorting_merge_id": merge_id, "unit_id": 3}
    ).fetch_unit_spikes(return_unit_ids=True)

    assert 3 in namespace
    np.testing.assert_array_equal(spikes, [[3.1]])
    assert unit_ids == [{"spikesorting_merge_id": merge_id, "unit_id": 3}]


def test_fetch_refuses_id_missing_from_sorting(annotation_case):
    """A positional id with no NWB unit raises instead of returning spikes."""
    case = annotation_case
    with pytest.raises(ValueError, match="audit_positional_unit_ids"):
        (
            case["table"]
            & {"spikesorting_merge_id": case["sparse_id"], "unit_id": 0}
        ).fetch_unit_spikes()


def test_audit_lists_sparse_namespace_only(annotation_case):
    case = annotation_case

    audit = case["table"].audit_positional_unit_ids()

    assert audit.to_dict("records") == [
        {
            "spikesorting_merge_id": case["sparse_id"],
            "n_units": 4,
            "true_unit_ids": SPARSE_IDS,
            "stored_unit_ids": [0, 1, 2, 3],
        }
    ]


def test_dry_run_returns_mapping_without_writes(annotation_case):
    case = annotation_case
    table = case["table"]
    masters_before = _fetch_rows(table)
    annotations_before = _fetch_rows(table.Annotation)

    plan = table.migrate_positional_unit_ids([case["sparse_id"]])

    assert plan == {case["sparse_id"]: {0: 2, 1: 3, 2: 4, 3: 10}}
    assert _fetch_rows(table) == masters_before
    assert _fetch_rows(table.Annotation) == annotations_before


def test_apply_rewrites_ids_and_preserves_payload(annotation_case):
    case = annotation_case
    table = case["table"]
    payload_before = _payload(table, case["sparse_id"])

    plan = table.migrate_positional_unit_ids(
        [case["sparse_id"], case["dense_id"]], dry_run=False
    )

    assert plan == {case["sparse_id"]: {0: 2, 1: 3, 2: 4, 3: 10}}
    assert stored_unit_ids(table, case["sparse_id"]) == SPARSE_IDS
    assert stored_unit_ids(table, case["dense_id"]) == DENSE_IDS
    assert _payload(table, case["sparse_id"]) == payload_before
    # Annotation "annotation-1" was on position 1, which is NWB unit 3.
    sparse = {"spikesorting_merge_id": case["sparse_id"]}
    unit_id = (
        table.Annotation & sparse & {"annotation": "annotation-1"}
    ).fetch1("unit_id")
    spikes = (table & sparse & {"unit_id": unit_id}).fetch_unit_spikes()
    np.testing.assert_array_equal(spikes, [[3.1]])


def test_invalid_positions_abort_and_are_named_together(
    annotation_case, monkeypatch
):
    """One error names every merge whose ids are not positions; no writes."""
    import spyglass.spikesorting.analysis.v1.unit_annotation as module

    case = annotation_case
    table = case["table"]
    bad_ids = [uuid4(), uuid4()]
    payloads = {
        **case["payloads"],
        **{bad_id: {"object_id": _units([2, 5, 9])} for bad_id in bad_ids},
    }
    monkeypatch.setattr(
        module, "SpikeSortingOutput", FakeSpikeSortingOutput(payloads)
    )
    table.insert(
        [{"spikesorting_merge_id": bad_id, "unit_id": 9} for bad_id in bad_ids]
    )
    masters_before = _fetch_rows(table)
    annotations_before = _fetch_rows(table.Annotation)

    with pytest.raises(ValueError, match="not positions") as excinfo:
        table.migrate_positional_unit_ids(
            [case["sparse_id"], *bad_ids], dry_run=False
        )

    assert all(str(bad_id) in str(excinfo.value) for bad_id in bad_ids)
    assert _fetch_rows(table) == masters_before
    assert _fetch_rows(table.Annotation) == annotations_before
