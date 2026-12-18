"""Staged-output cleanup around DataJoint's tri-part ``_populate1``.

A stand-in table runs DataJoint's real ``_populate1`` against a fake
connection, so these tests need no database. The one exception removes a real
``AnalysisNwbfile`` file.
"""

from pathlib import Path
from typing import NamedTuple

import pytest


class _Connection:
    """Transaction bookkeeping DataJoint's ``_populate1`` calls."""

    def __init__(self):
        self.in_transaction = False

    def start_transaction(self):
        self.in_transaction = True

    def cancel_transaction(self):
        self.in_transaction = False

    def commit_transaction(self):
        self.in_transaction = False


class _Owner:
    """A staging owner: ``close`` discards a folder."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.closed = 0
        self.close_error = None

    def close(self):
        self.closed += 1
        if self.close_error is not None:
            raise self.close_error
        if self.folder.exists():
            self.folder.rmdir()


@pytest.fixture
def analysis_files(tmp_path, monkeypatch):
    """Resolve analysis file names under ``tmp_path`` without a schema."""
    import sys
    from types import ModuleType

    class AnalysisNwbfile:
        registered = set()  # names that have a table row

        def __and__(self, key):
            return key["analysis_file_name"] in self.registered

        @staticmethod
        def get_abs_path(name):
            return str(tmp_path / name)

    module = ModuleType("spyglass.common.common_nwbfile")
    module.AnalysisNwbfile = AnalysisNwbfile
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return AnalysisNwbfile


# The stand-in table's outputs: every output its compute staged.
STAGED = {
    "analysis_file_names": ("analysis_file_name",),
    "paths": ("results_path", "bundle"),
    "owners": ("owner",),
}


def _table_class(tmp_path, *, fetch=None, insert_error=None, hook=True):
    """Build a stand-in tri-part table.

    Its compute stages an analysis file, an owner with its folder, a results
    file and a bundle folder.

    ``hook=False`` leaves ``_staged_outputs`` for a subclass to define.
    """
    from datajoint.autopopulate import AutoPopulate

    from spyglass.utils.mixins.populate import PopulateMixin

    class Computed(NamedTuple):
        analysis_file_name: str
        owner: _Owner
        results_path: str
        bundle: str

    class Table(PopulateMixin, AutoPopulate):
        table_name = "stand_in"
        full_table_name = "`test`.`stand_in`"

        def __init__(self):
            self.connection = _Connection()
            self.registered = []
            self.fetch_calls = 0
            self.owners = {}

        @property
        def target(self):
            return self

        def __contains__(self, key):
            return f"{key['id']}.nwb" in self.registered

        def make_fetch(self, key):
            self.fetch_calls += 1
            if fetch is not None:
                return fetch(self.fetch_calls)
            return ("parent", key["id"])

        def make_compute(self, key, *fetched):
            name = f"{key['id']}.nwb"
            (tmp_path / name).write_text("staged")
            folder = tmp_path / f"{key['id']}.build"
            folder.mkdir()
            self.owners[name] = _Owner(folder)
            results = tmp_path / f"{key['id']}.nc"
            results.write_text("staged")
            bundle = tmp_path / f"{key['id']}.bundle"
            bundle.mkdir()
            (bundle / "index.html").write_text("staged")
            return Computed(name, self.owners[name], str(results), str(bundle))

        def make_insert(self, key, analysis_file_name, *args):
            if insert_error is not None:
                raise insert_error
            self.registered.append(analysis_file_name)

        if hook:
            _staged_outputs = STAGED

    return Table


def _populate1(table, key, *, jobs=None, suppress_errors=False):
    return table._populate1(
        key,
        jobs,
        suppress_errors=suppress_errors,
        return_exception_objects=False,
    )


def _changed_second_fetch(call):
    return ("parent", "relabelled" if call == 2 else "original")


def _staged(tmp_path, key_id):
    """Which of a key's staged outputs are still on disk."""
    return {
        suffix: (tmp_path / f"{key_id}{suffix}").exists()
        for suffix in (".nwb", ".build", ".nc", ".bundle")
    }


def _none_left(tmp_path, key_id):
    return not any(_staged(tmp_path, key_id).values())


def test_success_keeps_registered_outputs(tmp_path, analysis_files):
    """A committed insert keeps its outputs; nothing stays recorded."""
    table = _table_class(tmp_path)()

    assert _populate1(table, {"id": "a"}) is True

    assert table.registered == ["a.nwb"]
    assert all(_staged(tmp_path, "a").values())
    assert table.owners["a.nwb"].closed == 0
    assert table._staged_output_scopes == []


def test_changed_second_fetch_removes_staged_outputs(tmp_path, analysis_files):
    """DataJoint's refused insert (changed fetch) removes what compute staged."""
    from datajoint.errors import DataJointError

    table = _table_class(tmp_path, fetch=_changed_second_fetch)()

    with pytest.raises(DataJointError, match="Referential integrity"):
        _populate1(table, {"id": "a"})

    assert table.fetch_calls == 2
    assert table.registered == []
    assert _none_left(tmp_path, "a")
    assert table.owners["a.nwb"].closed == 1
    assert table._staged_output_scopes == []


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_failing_second_fetch_removes_staged_outputs(
    tmp_path, analysis_files, error
):
    """A second fetch that raises removes the outputs and re-raises as is."""

    def fetch(call):
        if call == 2:
            raise error("parent gone")
        return ("parent",)

    table = _table_class(tmp_path, fetch=fetch)()

    with pytest.raises(error, match="parent gone"):
        _populate1(table, {"id": "a"})

    assert _none_left(tmp_path, "a")
    assert table.owners["a.nwb"].closed == 1


def test_suppressed_error_removes_staged_outputs(tmp_path, analysis_files):
    """Under ``suppress_errors`` the failure is returned, outputs removed."""
    table = _table_class(tmp_path, fetch=_changed_second_fetch)()

    key, message = _populate1(table, {"id": "a"}, suppress_errors=True)

    assert key == {"id": "a"}
    assert "Referential integrity" in message
    assert _none_left(tmp_path, "a")


def test_failed_insert_removes_staged_outputs(tmp_path, analysis_files):
    """A ``make_insert`` failure (rolled back) leaves nothing on disk."""
    table = _table_class(tmp_path, insert_error=RuntimeError("duplicate"))()

    with pytest.raises(RuntimeError, match="duplicate"):
        _populate1(table, {"id": "a"})

    assert _none_left(tmp_path, "a")
    assert table.owners["a.nwb"].closed == 1


def test_failure_after_insert_leaves_registered_outputs(
    tmp_path, analysis_files
):
    """A failure after ``make_insert`` returns removes nothing."""

    class Jobs:
        def reserve(self, table_name, key):
            return True

        def complete(self, table_name, key):
            raise ConnectionError("jobs table unreachable")

    table = _table_class(tmp_path)()

    with pytest.raises(ConnectionError):
        _populate1(table, {"id": "a"}, jobs=Jobs())

    assert table.registered == ["a.nwb"]
    assert all(_staged(tmp_path, "a").values())
    assert table.owners["a.nwb"].closed == 0


def test_skipped_key_computes_and_removes_nothing(tmp_path, analysis_files):
    """A key DataJoint skips (already populated) never records outputs."""
    table = _table_class(tmp_path)()
    table.registered.append("a.nwb")
    (tmp_path / "a.nwb").write_text("committed")

    assert _populate1(table, {"id": "a"}) is False

    assert table.fetch_calls == 0
    assert (tmp_path / "a.nwb").read_text() == "committed"


def test_each_key_is_cleaned_independently(tmp_path, analysis_files):
    """A failed key's outputs are removed; the next key's are kept."""

    def fetch(call):
        # Key "a" is fetched on calls 1-2 (changed), key "b" on 3-4.
        return ("parent", "changed" if call == 2 else "same")

    table = _table_class(tmp_path, fetch=fetch)()

    key_a, _ = _populate1(table, {"id": "a"}, suppress_errors=True)
    assert _populate1(table, {"id": "b"}) is True

    assert key_a == {"id": "a"}
    assert _none_left(tmp_path, "a")
    assert all(_staged(tmp_path, "b").values())
    assert table.registered == ["b.nwb"]
    assert table._staged_output_scopes == []


@pytest.mark.parametrize("outer_fails", [False, True])
def test_nested_populate_removes_only_its_own_outputs(
    tmp_path, analysis_files, outer_fails
):
    """A nested populate on the same instance removes only its own outputs."""
    from datajoint.errors import DataJointError

    seen = {}

    class Nested(_table_class(tmp_path)):
        def make_fetch(self, key):
            self.fetch_calls += 1
            if key["id"] == "inner":
                # The inner key's second fetch differs, so it is refused.
                return ("parent", self.fetch_calls)
            if self.fetch_calls == 2:
                # The outer key's in-transaction fetch runs a nested populate
                # after the outer compute has staged its outputs.
                seen["inner"] = _populate1(
                    self, {"id": "inner"}, suppress_errors=True
                )
                seen["outer_staged"] = (tmp_path / "outer.nwb").exists()
                seen["inner_staged"] = (tmp_path / "inner.nwb").exists()
                if outer_fails:
                    return ("parent", "changed")
            return ("parent", "same")

    table = Nested()

    if outer_fails:
        with pytest.raises(DataJointError, match="Referential integrity"):
            _populate1(table, {"id": "outer"})
    else:
        assert _populate1(table, {"id": "outer"}) is True

    assert seen["inner"][0] == {"id": "inner"}
    assert seen["inner_staged"] is False
    assert seen["outer_staged"] is True
    assert _none_left(tmp_path, "outer") is outer_fails
    assert table.owners["outer.nwb"].closed == int(outer_fails)
    assert table.owners["inner.nwb"].closed == 1
    assert table._staged_output_scopes == []


def test_earlier_success_survives_a_later_failure(tmp_path, analysis_files):
    """A failed key removes nothing an earlier key registered."""

    def fetch(call):
        # Key "a" is fetched on calls 1-2, key "b" on 3-4 (changed).
        return ("parent", "changed" if call == 4 else "same")

    table = _table_class(tmp_path, fetch=fetch)()

    assert _populate1(table, {"id": "a"}) is True
    key_b, _ = _populate1(table, {"id": "b"}, suppress_errors=True)

    assert key_b == {"id": "b"}
    assert all(_staged(tmp_path, "a").values())
    assert table.owners["a.nwb"].closed == 0
    assert _none_left(tmp_path, "b")


def test_make_outside_populate_records_nothing(tmp_path, analysis_files):
    """``make`` driven by hand, after a populate, records and removes nothing."""
    table = _table_class(tmp_path)()
    assert _populate1(table, {"id": "a"}) is True

    make = table.make({"id": "b"})
    next(make)  # make_fetch
    next(make)  # make_compute
    make.close()

    assert table._staged_output_scopes == []
    assert all(_staged(tmp_path, "b").values())


def test_table_without_hook_populates(tmp_path):
    """A table that does not set ``_staged_outputs`` populates as before."""
    table = _table_class(tmp_path, hook=False)()

    assert _populate1(table, {"id": "a"}) is True

    assert table.registered == ["a.nwb"]
    assert all(_staged(tmp_path, "a").values())


@pytest.mark.parametrize(
    "staged, match",
    [
        ({"path": ("results_path",)}, "keys must be"),
        ({"paths": ("result_path",)}, "no field or key 'result_path'"),
    ],
)
def test_misnamed_outputs_are_refused_when_recorded(tmp_path, staged, match):
    """A misnamed field fails the populate before the insert."""

    class Table(_table_class(tmp_path, hook=False)):
        _staged_outputs = staged

    table = Table()

    with pytest.raises(KeyError, match=match):
        _populate1(table, {"id": "a"})

    assert table.registered == []
    assert all(_staged(tmp_path, "a").values())


def test_dict_result_and_none_value(tmp_path):
    """Names are read from a dict in a list result; a None value is skipped."""
    from spyglass.utils.mixins.populate import PopulateMixin, StagedOutputs

    class Table(PopulateMixin):
        _staged_outputs = {"paths": ("results_path", "classifier_path")}

    computed = [{"results_path": "a.nc", "classifier_path": None}]

    assert Table()._recorded_outputs(computed) == StagedOutputs(paths=("a.nc",))


def test_hook_on_subclass_removes_outputs(tmp_path, analysis_files):
    """A subclass that only adds the hook still gets its outputs removed."""
    parent = _table_class(
        tmp_path, insert_error=RuntimeError("duplicate"), hook=False
    )

    class Child(parent):
        _staged_outputs = STAGED

    with pytest.raises(RuntimeError, match="duplicate"):
        _populate1(Child(), {"id": "a"})

    assert _none_left(tmp_path, "a")


@pytest.mark.parametrize("child_fails", [True, False])
def test_insert_failing_after_super_removes_outputs(
    tmp_path, analysis_files, child_fails
):
    """A ``make_insert`` that raises after ``super().make_insert`` removes them."""

    class Child(_table_class(tmp_path)):
        def make_insert(self, key, *args):
            super().make_insert(key, *args)
            if child_fails:
                raise RuntimeError("part insert failed")

    table = Child()

    if child_fails:
        with pytest.raises(RuntimeError, match="part insert failed"):
            _populate1(table, {"id": "a"})
    else:
        assert _populate1(table, {"id": "a"}) is True

    assert _none_left(tmp_path, "a") is child_fails
    assert table.owners["a.nwb"].closed == int(child_fails)


def test_table_without_hook_removes_nothing(tmp_path):
    """A table that does not set ``_staged_outputs`` keeps its files."""
    table = _table_class(
        tmp_path, insert_error=RuntimeError("duplicate"), hook=False
    )()

    with pytest.raises(RuntimeError, match="duplicate"):
        _populate1(table, {"id": "a"})

    assert all(_staged(tmp_path, "a").values())
    assert "_staged_output_scopes" not in vars(table)


@pytest.mark.parametrize("present", [False, True])
def test_staged_analysis_cleanup_is_idempotent(
    tmp_path, analysis_files, present
):
    """Removing a staged analysis file twice, or a missing one, is safe."""
    from spyglass.utils.mixins.populate import unlink_staged_analysis_file

    staged = tmp_path / "attempt.nwb"
    if present:
        staged.write_bytes(b"unregistered attempt")

    unlink_staged_analysis_file(staged.name, context="writer failed")
    unlink_staged_analysis_file(staged.name, context="writer failed")

    assert not staged.exists()


def test_registered_analysis_file_is_kept(tmp_path, analysis_files, caplog):
    """A staged name that has a table row is logged and not removed."""
    from spyglass.utils.mixins.populate import unlink_staged_analysis_file

    registered = tmp_path / "registered.nwb"
    registered.write_bytes(b"has a row")
    analysis_files.registered.add(registered.name)

    unlink_staged_analysis_file(registered.name, context="writer failed")

    assert registered.exists()
    assert "registered.nwb" in caplog.text


def test_remove_staged_path_handles_each_kind_of_path(tmp_path, caplog):
    """Files and folders go; a link's target stays; a bad entry is logged."""
    from spyglass.utils.mixins.populate import remove_staged_path

    file = tmp_path / "results.nc"
    file.write_text("staged")
    folder = tmp_path / "bundle"
    folder.mkdir()
    (folder / "index.html").write_text("staged")
    target = tmp_path / "shared"
    target.mkdir()
    (target / "keep.txt").write_text("not staged")
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)

    for path in (file, str(folder), link, tmp_path / "missing", None):
        remove_staged_path(path, context="test")

    assert not file.exists()
    assert not folder.exists()
    assert not link.is_symlink()
    assert (target / "keep.txt").exists()
    assert "failed to remove staged None" in caplog.text


@pytest.mark.parametrize("failure", ["lookup", "unlink", "owner", "path"])
def test_cleanup_failure_preserves_populate_error(
    tmp_path, monkeypatch, analysis_files, caplog, failure
):
    """Cleanup failure is logged while the populate's original error escapes."""
    cleanup_error = PermissionError(f"{failure} denied")
    # Which output the failing step leaves on disk.
    left = {
        "lookup": ".nwb",
        "unlink": ".nwb",
        "owner": ".build",
        "path": ".nc",
    }[failure]
    original_error = RuntimeError("insert failed")
    table_cls = _table_class(tmp_path, insert_error=original_error)

    if failure == "lookup":

        def deny_lookup(name):
            raise cleanup_error

        monkeypatch.setattr(analysis_files, "get_abs_path", deny_lookup)
    elif failure == "owner":
        make_compute = table_cls.make_compute

        def compute(self, key, *fetched):
            computed = make_compute(self, key, *fetched)
            computed.owner.close_error = cleanup_error
            return computed

        monkeypatch.setattr(table_cls, "make_compute", compute)
    else:
        unlink = Path.unlink

        def deny_unlink(path, *args, **kwargs):
            if path == tmp_path / f"a{left}":
                raise cleanup_error
            return unlink(path, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", deny_unlink)

    with pytest.raises(RuntimeError, match="insert failed") as error:
        _populate1(table_cls(), {"id": "a"})

    assert error.value is original_error
    assert _staged(tmp_path, "a") == {
        suffix: suffix == left
        for suffix in (".nwb", ".build", ".nc", ".bundle")
    }
    assert "Table.populate" in caplog.text
    assert f"{failure} denied" in caplog.text


def test_real_analysis_nwbfile_removed_only_while_unregistered(
    common, mini_insert, mini_dict
):
    """With the real table: an unregistered file goes, a registered one stays."""
    from spyglass.utils.mixins.populate import unlink_staged_analysis_file

    _ = mini_insert
    analysis_nwbfile = common.AnalysisNwbfile()
    name = analysis_nwbfile.create(mini_dict["nwb_file_name"])
    path = Path(analysis_nwbfile.get_abs_path(name))
    assert path.exists()
    assert not analysis_nwbfile & {"analysis_file_name": name}

    unlink_staged_analysis_file(name, context="test")

    assert not path.exists()

    registered = analysis_nwbfile.create(mini_dict["nwb_file_name"])
    analysis_nwbfile.add(mini_dict["nwb_file_name"], registered)
    registered_path = Path(analysis_nwbfile.get_abs_path(registered))

    unlink_staged_analysis_file(registered, context="test")

    assert registered_path.exists()


# Fingerprints of DataJoint's AutoPopulate methods that PopulateMixin
# overrides, as released in 0.14.5 through 0.14.10 (make changed in 0.14.7).
DATAJOINT_FINGERPRINTS = {
    "_populate1": {"88f3ffb936d483c9"},
    "make": {"a93e3b30b98f088f", "2285991f50529b5c"},
}


def _fingerprint(function) -> str:
    """Hash a function's syntax tree, ignoring formatting and its docstring."""
    import ast
    import hashlib
    import inspect
    import textwrap

    node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    node = ast.parse(ast.unparse(node)).body[0]
    if ast.get_docstring(node) is not None:
        node.body = node.body[1:]
    return hashlib.sha256(ast.dump(node).encode()).hexdigest()[:16]


@pytest.mark.parametrize("method", sorted(DATAJOINT_FINGERPRINTS))
def test_datajoint_methods_match_reviewed_versions(method):
    """Fail if DataJoint changes a method PopulateMixin overrides.

    The overrides of ``_populate1`` and the tri-part ``make`` rely on the
    step order of these exact versions. If this fails, re-check them against
    the installed DataJoint, then add its fingerprint.
    """
    import datajoint as dj
    from datajoint.autopopulate import AutoPopulate

    fingerprint = _fingerprint(getattr(AutoPopulate, method))

    assert fingerprint in DATAJOINT_FINGERPRINTS[method], (
        f"datajoint {dj.__version__} changed AutoPopulate.{method} "
        f"(fingerprint {fingerprint}); re-check PopulateMixin's override"
    )
