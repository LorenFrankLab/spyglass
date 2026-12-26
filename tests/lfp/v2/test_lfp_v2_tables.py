"""Tables that make LFP v2."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

DEFAULT = "lowpass_400_1khz"


@pytest.fixture(scope="module")
def tables(lfp):
    """Tables under test, with the shipped parameters."""
    from spyglass.lfp.v2.lfp import LFPParams

    LFPParams.insert_default()
    return SimpleNamespace(params=LFPParams)


# ------------------------------- Parameters --------------------------------


def _params(name, **changes):
    row = dict(
        lfp_params_name=name,
        pass_hz=100.0,
        stop_hz=1000 / 7,  # needs every digit of a double
        target_sampling_rate=500.0,
        min_segment_s=0.0,
    )
    return {**row, **changes}


def test_shipped_params(tables):
    rows = tables.params.fetch(as_dict=True, order_by="KEY")
    shipped = {r.pop("lfp_params_name"): tuple(r.values()) for r in rows}
    assert shipped[DEFAULT] == (400, 500, 1000, 1)
    assert shipped["v1_400_425_1khz"] == (400, 425, 1000, 1)
    tables.params.insert_default()
    assert len(tables.params()) == len(rows)


def test_shipped_params_do_not_replace_a_stored_row(tables, monkeypatch):
    """A lab that already uses a shipped name keeps its own values."""
    tables.params.insert1(_params("mine"))
    monkeypatch.setattr(
        tables.params, "_default_rows", [("mine", 1.0, 2.0, 10.0, 0.0)]
    )
    tables.params.insert_default()
    assert (tables.params & {"lfp_params_name": "mine"}).fetch1(
        "pass_hz"
    ) == 100


def test_params_name_is_used_once(tables):
    row = _params("once")
    tables.params.insert1(row)
    tables.params.insert1(row)
    tables.params.insert([row, tuple(row.values())])
    tables.params.insert(pd.DataFrame([row]))
    tables.params.insert(pd.DataFrame([row]).to_records(index=False))
    tables.params.insert1({**row, "note": 1}, ignore_extra_fields=True)
    stored = tables.params & {"lfp_params_name": "once"}
    assert stored.fetch1() == row

    changed = {**row, "stop_hz": 150}
    for insert in (
        lambda: tables.params.insert1(changed),
        lambda: tables.params.insert1(changed, skip_duplicates=True),
        lambda: tables.params.insert1(changed, replace=True),
        lambda: tables.params.insert([_params("twice"), changed]),
        lambda: tables.params.insert(pd.DataFrame([changed])),
    ):
        with pytest.raises(ValueError, match="once.*already used.*new name"):
            insert()
    with pytest.raises(ValueError, match="already used"):
        tables.params.insert([_params("twice"), _params("twice", pass_hz=1)])
    with pytest.raises(NotImplementedError, match="new name"):
        tables.params.update1(changed)
    assert stored.fetch1() == row
    assert not tables.params & {"lfp_params_name": "twice"}


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"pass_hz": 200}, "increasing"),
        ({"pass_hz": -1}, "positive"),
        ({"stop_hz": np.nan}, "positive"),
        ({"stop_hz": None}, "number"),
        ({"target_sampling_rate": 0}, "target_sampling_rate"),
        ({"min_segment_s": -1}, "min_segment_s"),
        ({"stop_khz": 1}, r"unknown \['stop_khz'\]"),
    ],
)
def test_bad_params(tables, changes, message):
    """Checked for one row, several rows and rows without column names."""
    bad = _params("bad", **changes)
    for insert in (
        lambda: tables.params.insert1(bad),
        lambda: tables.params.insert([_params("good"), bad]),
    ):
        with pytest.raises(ValueError, match=message):
            insert()
    with pytest.raises(ValueError):
        tables.params.insert([tuple(bad.values())], skip_duplicates=True)
    assert not tables.params & "lfp_params_name in ('good', 'bad')"


def test_params_need_every_column(tables):
    row = _params("short")
    del row["min_segment_s"]
    with pytest.raises(ValueError, match=r"lacks \['min_segment_s'\]"):
        tables.params.insert1(row)
