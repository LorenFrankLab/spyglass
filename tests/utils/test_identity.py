"""Tests for the content-addressed identity helpers in spyglass.utils.identity.

Derived primary keys rest on these helpers, so the pinned values below fail
on any change to the canonical form, not only on a changed pipeline result.
"""

import hashlib
import math
import uuid

import numpy as np
import pytest

from spyglass.utils.identity import (
    canonical_json,
    canonical_scalar,
    deterministic_id,
    parse_uuid,
    sha256_json,
)

pytestmark = pytest.mark.unit

NAMESPACE = uuid.UUID("12345678-1234-5678-1234-567812345678")
SORTING = "0b1f6a3e-6f3a-4a8e-9a37-2c5e0d4c1b2a"


# parse_uuid


@pytest.mark.parametrize(
    "value, expected",
    [
        (SORTING, uuid.UUID(SORTING)),
        (SORTING.upper(), uuid.UUID(SORTING)),
        ("not-a-uuid", None),
        (None, None),
        (12, None),
    ],
)
def test_parse_uuid(value, expected):
    assert parse_uuid(value) == expected


# canonical_scalar


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, None),
        (uuid.UUID(SORTING), SORTING),
        (SORTING.upper(), SORTING),
        ("tetrode_1", "tetrode_1"),
        (7, 7),
        (np.int64(7), 7),
        (np.uint8(7), 7),
        (True, True),
        (False, False),
    ],
)
def test_canonical_scalar(value, expected):
    got = canonical_scalar(value)
    assert got == expected
    assert type(got) is type(expected)


@pytest.mark.parametrize(
    "value", [2.5, np.float64(2.0), {"nested": 1}, [1, 2], b"bytes"]
)
def test_canonical_scalar_rejects_non_identity_values(value):
    with pytest.raises(TypeError, match="identity values must be"):
        canonical_scalar(value)


# canonical_json


def test_canonical_json_is_order_and_form_independent():
    as_objects = {
        "unit_id": np.int32(7),
        "sorting_id": uuid.UUID(SORTING),
        "is_member": False,
    }
    as_plain = {"is_member": False, "sorting_id": SORTING.upper(), "unit_id": 7}
    expected = f'{{"is_member":false,"sorting_id":"{SORTING}","unit_id":7}}'
    assert canonical_json(as_objects) == canonical_json(as_plain) == expected


def test_canonical_json_keeps_bool_distinct_from_int():
    assert canonical_json({"flag": True}) != canonical_json({"flag": 1})


def test_canonical_json_rejects_nested_values():
    with pytest.raises(TypeError, match="identity values must be"):
        canonical_json({"params": {"threshold": 1}})


# deterministic_id


def test_deterministic_id_matches_pinned_value():
    payload = {
        "sorting_id": uuid.UUID(SORTING),
        "unit_id": np.int64(7),
        "is_member": False,
        "name": "tetrode_1",
    }
    canonical = (
        f'curation:{{"is_member":false,"name":"tetrode_1",'
        f'"sorting_id":"{SORTING}","unit_id":7}}'
    )
    got = deterministic_id(NAMESPACE, "curation", payload)
    assert got == uuid.uuid5(NAMESPACE, canonical)
    assert got == uuid.UUID("d47e391b-8e89-5834-b66f-12731a694cce")


def test_deterministic_id_separates_kind_and_namespace():
    payload = {"sorting_id": SORTING}
    base = deterministic_id(NAMESPACE, "curation", payload)
    assert deterministic_id(NAMESPACE, "sorting", payload) != base
    assert deterministic_id(uuid.NAMESPACE_URL, "curation", payload) != base


# sha256_json

NESTED = {"b": [1, 2.5, None], "a": {"y": True, "x": "s"}}


def test_sha256_json_matches_pinned_digest():
    compact = '{"a":{"x":"s","y":true},"b":[1,2.5,null]}'
    expected = hashlib.sha256(compact.encode("utf-8")).hexdigest()
    assert sha256_json(NESTED) == expected
    assert expected == (
        "6b8eea2bb4c176af0f46ffcdfba4242171e6c6277b7c0839bf3014d3a95988ec"
    )


def test_sha256_json_sorts_nested_keys():
    reordered = {"a": {"x": "s", "y": True}, "b": [1, 2.5, None]}
    assert sha256_json(reordered) == sha256_json(NESTED)


def test_sha256_json_separators_change_the_digest():
    spaced = sha256_json(NESTED, separators=(", ", ": "))
    assert spaced != sha256_json(NESTED)
    assert spaced == (
        "9595bb7ad117ceece1fb23224364e857337c9d8a02697f50bc434fcb174c23b6"
    )


def test_sha256_json_nan_handling():
    expected = hashlib.sha256(b'{"x":NaN}').hexdigest()
    assert sha256_json({"x": math.nan}) == expected
    with pytest.raises(ValueError):
        sha256_json({"x": math.nan}, allow_nan=False)
