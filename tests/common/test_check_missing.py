"""Tests for the check_missing declarations and tracking tables.

1. PathScanner: state per on-disk condition
2. TrackedPath: declaration validation
3. check_one: findings, exclusions, coverage
4. run_all, refresh_all, summary: orchestration
5. MissingPath: lost, unreadable, refresh_one, last_covered_run
"""

import os
import shutil

import datajoint as dj
import pytest

pytestmark = pytest.mark.order("last")


@pytest.fixture(scope="module")
def cm_mod(dj_conn):
    """Return the check_missing module."""
    import spyglass.common.check_missing as mod

    yield mod


@pytest.fixture(scope="module")
def scan(cm_mod):
    """Return a scan helper taking the path and its declaration."""

    def _scan(path, kind="dir", markers=()):
        tracked = cm_mod.TrackedPath(
            "`test_check_missing`.`path_holder`",
            "p",
            kind=kind,
            markers=markers,
        )
        return cm_mod.PathScanner(tracked).scan(str(path))

    yield _scan


@pytest.fixture(scope="module")
def tracking_tables(dj_conn):
    """Return the tracking tables."""
    from spyglass.common.common_file_tracking import (
        CheckMissingRun,
        MissingPath,
    )

    yield CheckMissingRun, MissingPath


@pytest.fixture(scope="module")
def tracked_table(dj_conn, teardown):
    """Declare a plain table holding one directory path.

    No mixin: a declaration names the table, and a scan reaches it through
    `dj.FreeTable`.
    """
    from spyglass.utils import SpyglassMixin

    schema = dj.schema("test_check_missing")

    @schema
    class PathHolder(SpyglassMixin, dj.Manual):
        definition = """
        holder_id: int
        ---
        some_path: varchar(1000)
        """

    @schema
    class Intended(SpyglassMixin, dj.Manual):
        definition = """
        # Entries whose path is deliberately absent, the exclusion's source
        -> PathHolder
        ---
        pruned=0: tinyint
        """

    yield PathHolder()

    if teardown:
        schema.drop(force=True)


@pytest.fixture(scope="module")
def tracked(cm_mod, tracked_table):
    """Return the declaration naming the fixture table."""
    yield cm_mod.TrackedPath(
        tracked_table.full_table_name,
        "some_path",
        kind="dir",
        markers=("flag",),
    )


@pytest.fixture(scope="module")
def check(cm_mod, tracking_tables):
    """Return a helper scanning one declaration under its own run."""
    CheckMissingRun, _ = tracking_tables

    def _check(tracked):
        run_id = CheckMissingRun().open()
        try:
            n_missing = cm_mod.check_one(tracked, run_id=run_id, verbose=False)
        finally:
            CheckMissingRun().close(run_id)
        return n_missing

    yield _check


# ============================== PathScanner ==================================


def test_scan_ok_dir(scan, tmp_path):
    """A directory holding its marker is ok."""
    (tmp_path / "flag").write_text("x")
    found = scan(tmp_path, markers=("flag",))
    assert found["state"] == "ok"
    assert found["n_files"] == 1


def test_scan_partial_dir(scan, tmp_path):
    """A directory holding files but no marker is partial."""
    (tmp_path / "other").write_text("x")
    assert scan(tmp_path, markers=("flag",))["state"] == "partial"


def test_scan_empty_dir(scan, tmp_path):
    """An emptied directory is distinguished from an absent one."""
    found = scan(tmp_path, markers=("flag",))
    assert found["state"] == "empty"
    assert found["mtime"] is not None


def test_scan_missing(scan, tmp_path):
    """An absent path whose parent survives is missing."""
    found = scan(tmp_path / "gone")
    assert found["state"] == "missing"
    assert found["mtime"] is None


def test_scan_parent_missing(scan, tmp_path):
    """An absent path whose parent is also absent is parent_missing."""
    assert scan(tmp_path / "gone" / "deeper")["state"] == "parent_missing"


def test_scan_broken_link(scan, tmp_path):
    """A symlink outliving its target is broken_link, not ok."""
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "nope")
    assert scan(link)["state"] == "broken_link"


def test_scan_not_a_dir(scan, tmp_path):
    """A file where a directory is declared is not_a_dir."""
    target = tmp_path / "f"
    target.write_text("x")
    assert scan(target)["state"] == "not_a_dir"


def test_scan_file_kind(scan, tmp_path):
    """A declared file is ok when present, missing when not."""
    target = tmp_path / "f.json"
    target.write_text("xy")
    found = scan(target, kind="file")
    assert (found["state"], found["size_bytes"]) == ("ok", 2)
    assert scan(tmp_path / "no.json", kind="file")["state"] == "missing"


def test_scan_denied(scan, cm_mod, tmp_path):
    """An unreadable directory is denied, which is not a loss."""
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "inner").mkdir()
    os.chmod(blocked, 0o000)
    try:
        assert scan(blocked / "inner")["state"] == "denied"
        assert "denied" not in cm_mod.LOST_STATES
    finally:
        os.chmod(blocked, 0o755)


def test_scan_unlistable_dir_is_denied(scan, tmp_path):
    """A directory that cannot be listed is denied, not empty."""
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "flag").write_text("x")
    os.chmod(blocked, 0o000)
    try:
        assert scan(blocked, markers=("flag",))["state"] == "denied"
    finally:
        os.chmod(blocked, 0o755)


def test_scan_not_a_file(scan, cm_mod, tmp_path):
    """A directory where a file is declared is not_a_file, and a loss."""
    target = tmp_path / "d"
    target.mkdir()
    assert scan(target, kind="file")["state"] == "not_a_file"
    assert "not_a_file" in cm_mod.LOST_STATES


# ============================== TrackedPath ==================================


def test_tracked_path_rejects_bad_kind(cm_mod):
    """kind must be 'dir' or 'file'."""
    with pytest.raises(ValueError, match="kind must be"):
        cm_mod.TrackedPath("`a`.`b`", "some_path", kind="folder")


def test_tracked_path_rejects_markers_on_file(cm_mod):
    """Markers describe a directory, so a file may not carry them."""
    with pytest.raises(ValueError, match="markers need"):
        cm_mod.TrackedPath(
            "`a`.`b`", "some_path", kind="file", markers=("flag",)
        )


def test_tracked_path_rejects_unquoted_name(cm_mod):
    """An unquoted name would break a hyphenated or reserved identifier."""
    with pytest.raises(ValueError, match="must be quoted"):
        cm_mod.TrackedPath("a.b", "some_path")


def test_declarations_are_well_formed(cm_mod):
    """Every shipped declaration names a quoted table and a known kind."""
    assert cm_mod.TRACKED, "no declarations shipped"
    for tracked in cm_mod.TRACKED:
        assert tracked.full_table_name.startswith("`")
        assert tracked.kind in ("dir", "file")
        assert tracked.label.endswith(tracked.attr)


def test_declarations_filters_by_name(cm_mod):
    """`only` selects by label or table name, and may select nothing."""
    first = cm_mod.TRACKED[0]
    assert cm_mod.declarations([first.attr]) == [
        t for t in cm_mod.TRACKED if t.attr == first.attr
    ]
    assert cm_mod.declarations(["NotATable"]) == []
    assert cm_mod.declarations() == list(cm_mod.TRACKED)


def test_declaration_reaches_its_table(tracked, cm_mod):
    """A declaration resolves to a FreeTable without an import."""
    assert tracked.reachable
    assert tracked.table.primary_key == ["holder_id"]
    assert not cm_mod.TrackedPath("`nosuch`.`table`", "p").reachable


# ============================== check_one ====================================


def test_check_missing_records_only_findings(
    tracked_table, tracked, tracking_tables, check, tmp_path
):
    """A whole path yields no row; an absent one yields a finding."""
    _, MissingPath = tracking_tables
    whole = tmp_path / "whole"
    whole.mkdir()
    (whole / "flag").write_text("x")

    tracked_table.insert(
        [
            dict(holder_id=1, some_path=str(whole)),
            dict(holder_id=2, some_path=str(tmp_path / "absent")),
        ]
    )
    try:
        assert check(tracked) == 1

        found = MissingPath() & {
            "full_table_name": tracked_table.full_table_name
        }
        assert len(found) == 1
        entry = found.fetch1()
        assert entry["state"] == "missing"
        assert entry["source_key"] == {"holder_id": 2}
    finally:
        (
            MissingPath() & {"full_table_name": tracked_table.full_table_name}
        ).delete_quick()
        tracked_table.delete_quick()


def test_check_missing_honours_exclusion(
    tracked_table, cm_mod, tracking_tables, check, tmp_path
):
    """An excluded key is not reported, even when its path is absent."""
    CheckMissingRun, _ = tracking_tables
    intended = dj.FreeTable(dj.conn(), "`test_check_missing`.`intended`")

    excluded = cm_mod.TrackedPath(
        tracked_table.full_table_name,
        "some_path",
        kind="dir",
        exclude=(intended.full_table_name, "pruned=1"),
    )

    tracked_table.insert1(dict(holder_id=2, some_path=str(tmp_path / "gone")))
    intended.insert1(dict(holder_id=2, pruned=1))
    try:
        assert check(excluded) == 0

        # Coverage separates 'nothing absent' from 'nothing looked at'
        row = (
            CheckMissingRun.Coverage
            & {"full_table_name": tracked_table.full_table_name}
        ).fetch(order_by="run_id DESC", as_dict=True)[0]
        assert (row["n_checked"], row["n_excluded"]) == (0, 1)
    finally:
        intended.delete_quick()
        tracked_table.delete_quick()


def test_exclusion_failure_costs_no_run(
    tracked_table, cm_mod, tracking_tables, check, tmp_path
):
    """An unreadable exclusion source reports none rather than failing."""
    _, MissingPath = tracking_tables
    unreadable = cm_mod.TrackedPath(
        tracked_table.full_table_name,
        "some_path",
        kind="dir",
        exclude=("`nosuch`.`table`", "pruned=1"),
    )

    tracked_table.insert1(dict(holder_id=11, some_path=str(tmp_path / "gone")))
    try:
        assert check(unreadable) == 1
    finally:
        (
            MissingPath() & {"full_table_name": tracked_table.full_table_name}
        ).delete_quick()
        tracked_table.delete_quick()


def test_check_missing_records_coverage(
    tracked_table, tracked, tracking_tables, check, tmp_path
):
    """Coverage names what the run reached, so a skipped attr is visible."""
    CheckMissingRun, MissingPath = tracking_tables

    tracked_table.insert1(dict(holder_id=3, some_path=str(tmp_path / "gone")))
    try:
        check(tracked)
        coverage = CheckMissingRun.Coverage & {
            "full_table_name": tracked_table.full_table_name,
            "attr": "some_path",
        }
        assert len(coverage) >= 1
        row = coverage.fetch(order_by="run_id DESC", as_dict=True)[0]
        assert (row["n_checked"], row["n_missing"]) == (1, 1)
        assert row["completed"] == 1
    finally:
        (
            MissingPath() & {"full_table_name": tracked_table.full_table_name}
        ).delete_quick()
        tracked_table.delete_quick()


def test_state_change_updates_the_finding(
    tracked_table, tracked, tracking_tables, check, tmp_path
):
    """A finding's state follows the path; its run_id names the first notice."""
    _, MissingPath = tracking_tables
    gone = tmp_path / "gone"

    tracked_table.insert1(dict(holder_id=9, some_path=str(gone)))
    restr = {"full_table_name": tracked_table.full_table_name}
    try:
        check(tracked)  # absent
        first = (MissingPath() & restr).fetch1()
        assert first["state"] == "missing"

        gone.mkdir()  # present, but holding neither files nor its marker
        check(tracked)

        second = (MissingPath() & restr).fetch1()
        assert second["state"] == "empty"
        assert second["run_id"] == first["run_id"]
    finally:
        (MissingPath() & restr).delete_quick()
        tracked_table.delete_quick()


def test_last_covered_run_bounds_the_loss(
    tracked_table, tracked, tracking_tables, check, tmp_path
):
    """last_covered_run names the run before the one that flagged it."""
    _, MissingPath = tracking_tables
    present = tmp_path / "present"
    present.mkdir()
    (present / "flag").write_text("x")

    tracked_table.insert1(dict(holder_id=4, some_path=str(present)))
    try:
        check(tracked)  # run A: path whole, no finding
        shutil.rmtree(present)
        check(tracked)  # run B: path gone, finding

        entry = (
            MissingPath() & {"full_table_name": tracked_table.full_table_name}
        ).fetch1("KEY")
        seen = MissingPath().last_covered_run(entry)
        flagged = (MissingPath() & entry).fetch1("run_id")
        assert seen is not None and seen < flagged
    finally:
        (
            MissingPath() & {"full_table_name": tracked_table.full_table_name}
        ).delete_quick()
        tracked_table.delete_quick()


def test_last_covered_run_bounds_the_attr_not_the_row(
    tracked_table, tracked, tracking_tables, check, tmp_path
):
    """The bound is the attribute's coverage, not the row's lifetime.

    Coverage is recorded per attribute, so a row inserted after a completed
    run still resolves to that run even though it did not exist then. The
    bound is therefore an upper bound, vacuous for a row newer than it.
    """
    _, MissingPath = tracking_tables

    tracked_table.insert1(dict(holder_id=5, some_path=str(tmp_path / "never")))
    try:
        check(tracked)
        entry = (
            MissingPath() & {"full_table_name": tracked_table.full_table_name}
        ).fetch1("KEY")
        # Earlier tests banked completed coverage for this attribute
        assert MissingPath().last_covered_run(entry) is not None
    finally:
        (
            MissingPath() & {"full_table_name": tracked_table.full_table_name}
        ).delete_quick()
        tracked_table.delete_quick()


def test_refresh_drops_recovered_paths(
    tracked_table, tracked, cm_mod, tracking_tables, check, tmp_path
):
    """refresh_one drops a restored path, so `lost` self-heals.

    A second loss gets a fresh row naming the run that found it, so the
    bound describes the current absence rather than the first.
    """
    _, MissingPath = tracking_tables
    target = tmp_path / "comes_back"
    tracked_table.insert1(dict(holder_id=6, some_path=str(target)))
    mine = {"full_table_name": tracked_table.full_table_name}

    try:
        check(tracked)
        first_run = (MissingPath() & mine).fetch1("run_id")

        target.mkdir()
        (target / "flag").write_text("x")
        assert cm_mod.refresh_one(tracked, verbose=False) == 1
        assert len(MissingPath() & mine) == 0

        shutil.rmtree(target)
        check(tracked)
        assert (MissingPath() & mine).fetch1("run_id") > first_run
    finally:
        (MissingPath() & mine).delete_quick()
        tracked_table.delete_quick()


# =============================== run_all =====================================


def test_run_all_covers_every_declaration(
    tracked_table, tracked, cm_mod, tracking_tables, tmp_path, monkeypatch
):
    """One run_all covers every declaration under a single run_id.

    One run across declarations is what lets `last_covered_run` compare
    like with like.
    """
    CheckMissingRun, MissingPath = tracking_tables
    monkeypatch.setattr(cm_mod, "TRACKED", (tracked,))

    tracked_table.insert1(dict(holder_id=7, some_path=str(tmp_path / "gone")))
    mine = {"full_table_name": tracked_table.full_table_name}

    try:
        run_id = CheckMissingRun().run_all(verbose=False)
        assert run_id is not None

        covered = CheckMissingRun.Coverage & {"run_id": run_id}
        assert len(covered & mine) == 1
        # Closed in a finally, so the run is stamped either way
        assert (CheckMissingRun & {"run_id": run_id}).fetch1("finished")
    finally:
        (MissingPath() & mine).delete_quick()
        tracked_table.delete_quick()


def test_run_all_only_filters_by_name(tracking_tables):
    """`only` naming no declaration records nothing and says so."""
    CheckMissingRun, _ = tracking_tables
    before = len(CheckMissingRun())

    assert CheckMissingRun().run_all(only=["NotATable"], verbose=False) is None
    assert len(CheckMissingRun()) == before  # no run opened


def test_scheduled_skips_an_absent_table(cm_mod, tracked, tracking_tables):
    """A declaration whose table does not exist here is skipped, not fatal.

    A site that never ran a pipeline has no schema for it.
    """
    CheckMissingRun, _ = tracking_tables
    absent = cm_mod.TrackedPath("`nosuch`.`table`", "some_path")

    scheduled = CheckMissingRun()._scheduled()

    assert absent not in scheduled
    assert all(t.reachable for t in scheduled)


def test_run_all_survives_a_failing_declaration(
    tracked_table, tracked, cm_mod, tracking_tables, monkeypatch
):
    """A declaration that raises leaves its coverage absent, not the run dead.

    Absent coverage is how a partial run stays visible to
    `last_covered_run`, rather than passing as clean.
    """
    CheckMissingRun, _ = tracking_tables
    monkeypatch.setattr(cm_mod, "TRACKED", (tracked,))

    def boom(*args, **kwargs):
        raise RuntimeError("scan exploded")

    monkeypatch.setattr("spyglass.common.common_file_tracking.check_one", boom)

    run_id = CheckMissingRun().run_all(verbose=False)

    assert run_id is not None  # the run still completed and closed
    gap = CheckMissingRun.Coverage & {
        "run_id": run_id,
        "full_table_name": tracked_table.full_table_name,
    }
    assert len(gap) == 0


def test_summary_returns_coverage_for_a_run(
    tracked_table, tracked, cm_mod, tracking_tables, tmp_path, monkeypatch
):
    """summary() hands the report a frame, defaulting to the latest run."""
    CheckMissingRun, MissingPath = tracking_tables
    monkeypatch.setattr(cm_mod, "TRACKED", (tracked,))

    tracked_table.insert1(dict(holder_id=8, some_path=str(tmp_path / "gone")))
    mine = {"full_table_name": tracked_table.full_table_name}

    try:
        run_id = CheckMissingRun().run_all(verbose=False)
        frame = CheckMissingRun().summary(run_id)

        assert not frame.empty
        assert set(frame.columns) >= {"attr", "n_checked", "n_missing"}
        assert CheckMissingRun().summary().equals(frame)  # latest by default
    finally:
        (MissingPath() & mine).delete_quick()
        tracked_table.delete_quick()


def test_lost_excludes_unreadable(tracking_tables, cm_mod):
    """`lost` is the restore list, so it must not include denied paths."""
    _, MissingPath = tracking_tables
    assert "denied" not in cm_mod.LOST_STATES
    assert "ok" not in cm_mod.LOST_STATES
    assert set(MissingPath().lost.fetch("state")).isdisjoint({"denied"})
