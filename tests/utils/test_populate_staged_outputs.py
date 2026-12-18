"""Staged-output cleanup around DataJoint's ``_populate1``.

A stand-in table runs DataJoint's real ``_populate1`` against a fake
connection, so these tests need no database. The one exception removes a real
``AnalysisNwbfile`` file.
"""

from pathlib import Path

import pytest

SUFFIXES = (".nwb", ".nc", ".bundle")


class _Connection:
    """Transaction bookkeeping DataJoint's ``_populate1`` calls."""

    def start_transaction(self):
        pass

    def cancel_transaction(self):
        pass

    def commit_transaction(self):
        pass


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


def _write_outputs(tmp_path, key_id, fail_after=None):
    """Stage and write a key's analysis file, results file and bundle folder.

    Raises after writing the output with suffix ``fail_after``.
    """
    from spyglass.utils.mixins.populate import stage_analysis_file, stage_path

    name = f"{key_id}.nwb"
    stage_analysis_file(name)
    (tmp_path / name).write_text("staged")
    if fail_after == ".nwb":
        raise RuntimeError("compute failed")
    results = tmp_path / f"{key_id}.nc"
    stage_path(results)
    results.write_text("staged")
    bundle = tmp_path / f"{key_id}.bundle"
    stage_path(str(bundle))
    bundle.mkdir()
    (bundle / "index.html").write_text("staged")
    return name


def _table_class(tmp_path, *, fetch=None, fail=None):
    """Build a stand-in tri-part table whose compute writes three outputs.

    ``fail`` is ``"compute"`` (raise after the first file) or ``"insert"``.
    """
    from datajoint.autopopulate import AutoPopulate

    from spyglass.utils.mixins.populate import PopulateMixin

    class Table(PopulateMixin, AutoPopulate):
        table_name = "stand_in"
        full_table_name = "`test`.`stand_in`"

        def __init__(self):
            self.connection = _Connection()
            self.registered = []
            self.fetch_calls = 0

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
            fail_after = ".nwb" if fail == "compute" else None
            return (_write_outputs(tmp_path, key["id"], fail_after),)

        def make_insert(self, key, analysis_file_name):
            if fail == "insert":
                raise RuntimeError("insert failed")
            self.registered.append(analysis_file_name)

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


def _left(tmp_path, key_id):
    """The suffixes of a key's staged outputs still on disk."""
    return {s for s in SUFFIXES if (tmp_path / f"{key_id}{s}").exists()}


def test_success_keeps_staged_outputs(tmp_path, analysis_files):
    """A committed insert keeps every output it staged."""
    table = _table_class(tmp_path)()

    assert _populate1(table, {"id": "a"}) is True

    assert table.registered == ["a.nwb"]
    assert _left(tmp_path, "a") == set(SUFFIXES)


@pytest.mark.parametrize(
    "fail, fetch, error, match",
    [
        ("compute", None, RuntimeError, "compute failed"),
        ("insert", None, RuntimeError, "insert failed"),
        (None, _changed_second_fetch, Exception, "Referential integrity"),
    ],
    ids=["compute", "insert", "changed-fetch"],
)
def test_failure_removes_staged_outputs(
    tmp_path, analysis_files, fail, fetch, error, match
):
    """Outputs staged before a failure are removed; the error escapes."""
    table = _table_class(tmp_path, fetch=fetch, fail=fail)()

    with pytest.raises(error, match=match):
        _populate1(table, {"id": "a"})

    assert table.registered == []
    assert _left(tmp_path, "a") == set()


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_interrupt_removes_staged_outputs(tmp_path, analysis_files, error):
    """An interrupt in the in-transaction fetch removes the outputs too."""

    def fetch(call):
        if call == 2:
            raise error("stopped")
        return ("parent",)

    with pytest.raises(error):
        _populate1(_table_class(tmp_path, fetch=fetch)(), {"id": "a"})

    assert _left(tmp_path, "a") == set()


def test_suppressed_error_removes_staged_outputs(tmp_path, analysis_files):
    """Under ``suppress_errors`` the failure is returned, outputs removed."""
    table = _table_class(tmp_path, fetch=_changed_second_fetch)()

    key, message = _populate1(table, {"id": "a"}, suppress_errors=True)

    assert key == {"id": "a"}
    assert "Referential integrity" in message
    assert _left(tmp_path, "a") == set()


def test_single_make_failure_removes_staged_outputs(tmp_path, analysis_files):
    """A table with its own ``make`` gets the same cleanup."""

    class Table(_table_class(tmp_path)):
        def make(self, key):
            _write_outputs(tmp_path, key["id"])
            raise RuntimeError("part insert failed")

    with pytest.raises(RuntimeError, match="part insert failed"):
        _populate1(Table(), {"id": "a"})

    assert _left(tmp_path, "a") == set()


def test_failure_after_commit_keeps_outputs(tmp_path, analysis_files):
    """A failure after the commit keeps outputs that now have a row."""

    class Jobs:
        def reserve(self, table_name, key):
            return True

        def complete(self, table_name, key):
            raise ConnectionError("jobs table unreachable")

    table = _table_class(tmp_path)()

    with pytest.raises(ConnectionError):
        _populate1(table, {"id": "a"}, jobs=Jobs())

    assert table.registered == ["a.nwb"]
    assert _left(tmp_path, "a") == set(SUFFIXES)


def test_unknown_commit_state_keeps_outputs(tmp_path, analysis_files, caplog):
    """If the row cannot be looked up, the outputs are kept and logged."""

    class Table(_table_class(tmp_path, fail="insert")):
        lookups = 0

        def __contains__(self, key):
            # The first lookup is DataJoint's "already populated" check.
            type(self).lookups += 1
            if self.lookups > 1:
                raise ConnectionError("database unreachable")
            return False

    with pytest.raises(RuntimeError, match="insert failed"):
        _populate1(Table(), {"id": "a"})

    assert _left(tmp_path, "a") == set(SUFFIXES)
    assert "database unreachable" in caplog.text


def test_keys_are_cleaned_independently(tmp_path, analysis_files):
    """A failed key removes only its own outputs, not an earlier key's."""

    def fetch(call):
        # Key "a" is fetched on calls 1-2, key "b" on 3-4 (changed).
        return ("parent", "changed" if call == 4 else "same")

    table = _table_class(tmp_path, fetch=fetch)()

    assert _populate1(table, {"id": "a"}) is True
    key_b, _ = _populate1(table, {"id": "b"}, suppress_errors=True)

    assert key_b == {"id": "b"}
    assert _left(tmp_path, "a") == set(SUFFIXES)
    assert _left(tmp_path, "b") == set()


@pytest.mark.parametrize("outer_fails", [False, True])
def test_nested_populate_removes_only_its_own_outputs(
    tmp_path, analysis_files, outer_fails
):
    """A populate nested in another's make removes only its own outputs."""
    from datajoint.errors import DataJointError

    seen = {}

    class Nested(_table_class(tmp_path)):
        def make_fetch(self, key):
            self.fetch_calls += 1
            if key["id"] == "inner":
                # The inner key's second fetch differs, so it is refused.
                return ("parent", self.fetch_calls)
            if outer_fails and self.fetch_calls > 2:
                return ("parent", "changed")
            return ("parent", "same")

        def make_compute(self, key, *fetched):
            computed = super().make_compute(key, *fetched)
            if key["id"] == "outer":
                # A populate run from make_compute, outside any transaction.
                seen["inner"] = _populate1(
                    self, {"id": "inner"}, suppress_errors=True
                )
                seen["outer_left"] = _left(tmp_path, "outer")
            return computed

    table = Nested()

    if outer_fails:
        with pytest.raises(DataJointError, match="Referential integrity"):
            _populate1(table, {"id": "outer"})
    else:
        assert _populate1(table, {"id": "outer"}) is True

    assert seen["inner"][0] == {"id": "inner"}
    assert seen["outer_left"] == set(SUFFIXES)
    assert _left(tmp_path, "inner") == set()
    assert _left(tmp_path, "outer") == (set() if outer_fails else set(SUFFIXES))


def test_staging_outside_a_populate_does_nothing(tmp_path, analysis_files):
    """``make`` run by hand stages nothing, so nothing is ever removed."""
    table = _table_class(tmp_path)()
    assert _populate1(table, {"id": "a"}) is True

    _write_outputs(tmp_path, "b")

    assert _left(tmp_path, "b") == set(SUFFIXES)


@pytest.mark.parametrize("present", [False, True])
def test_staged_analysis_cleanup_is_idempotent(
    tmp_path, analysis_files, present
):
    """Removing a staged analysis file twice, or a missing one, is safe."""
    from spyglass.utils.mixins.populate import unlink_staged_analysis_file

    staged = tmp_path / "attempt.nwb"
    if present:
        staged.write_bytes(b"unregistered attempt")

    unlink_staged_analysis_file(staged.name)
    unlink_staged_analysis_file(staged.name)

    assert not staged.exists()


def test_registered_analysis_file_is_kept(tmp_path, analysis_files, caplog):
    """A staged name that has a table row is logged and not removed."""
    from spyglass.utils.mixins.populate import unlink_staged_analysis_file

    registered = tmp_path / "registered.nwb"
    registered.write_bytes(b"has a row")
    analysis_files.registered.add(registered.name)

    unlink_staged_analysis_file(registered.name)

    assert registered.exists()
    assert "registered.nwb" in caplog.text


def test_remove_staged_path_handles_each_kind_of_path(tmp_path):
    """Files and folders go; a link's target stays; a missing path is fine."""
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

    for path in (file, str(folder), link, tmp_path / "missing"):
        remove_staged_path(path)

    assert not file.exists()
    assert not folder.exists()
    assert not link.is_symlink()
    assert (target / "keep.txt").exists()


@pytest.mark.parametrize(
    "failure, left", [("lookup", ".nwb"), ("unlink", ".nc")]
)
def test_cleanup_failure_preserves_populate_error(
    tmp_path, monkeypatch, analysis_files, caplog, failure, left
):
    """A failed removal is logged; the populate's own error escapes."""
    cleanup_error = PermissionError(f"{failure} denied")
    original_error = RuntimeError("insert failed")
    table_cls = _table_class(tmp_path)

    def make_insert(self, key, analysis_file_name):
        raise original_error

    monkeypatch.setattr(table_cls, "make_insert", make_insert)
    if failure == "lookup":

        def deny_lookup(name):
            raise cleanup_error

        monkeypatch.setattr(analysis_files, "get_abs_path", deny_lookup)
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
    assert _left(tmp_path, "a") == {left}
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

    unlink_staged_analysis_file(name)

    assert not path.exists()

    registered = analysis_nwbfile.create(mini_dict["nwb_file_name"])
    analysis_nwbfile.add(mini_dict["nwb_file_name"], registered)
    registered_path = Path(analysis_nwbfile.get_abs_path(registered))

    unlink_staged_analysis_file(registered)

    assert registered_path.exists()


# Fingerprint of DataJoint's AutoPopulate._populate1, which PopulateMixin
# overrides, as released in 0.14.5 through 0.14.10.
DATAJOINT_FINGERPRINTS = {"_populate1": {"79085b7458722d36"}}


def _fingerprint(function) -> str:
    """Hash a function's normalized source, without formatting or docstring.

    ``ast.unparse`` output, unlike ``ast.dump``, is the same on Python 3.10
    through 3.13.
    """
    import ast
    import hashlib
    import inspect
    import textwrap

    node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    node = ast.parse(ast.unparse(node)).body[0]
    if ast.get_docstring(node) is not None:
        node.body = node.body[1:]
    return hashlib.sha256(ast.unparse(node).encode()).hexdigest()[:16]


@pytest.mark.parametrize("method", sorted(DATAJOINT_FINGERPRINTS))
def test_datajoint_methods_match_reviewed_versions(method):
    """Fail if DataJoint changes a method PopulateMixin overrides.

    The ``_populate1`` override relies on it returning ``True`` only after the
    commit. If this fails, re-check that against the installed DataJoint,
    then add its fingerprint.
    """
    import datajoint as dj
    from datajoint.autopopulate import AutoPopulate

    fingerprint = _fingerprint(getattr(AutoPopulate, method))

    assert fingerprint in DATAJOINT_FINGERPRINTS[method], (
        f"datajoint {dj.__version__} changed AutoPopulate.{method} "
        f"(fingerprint {fingerprint}); re-check PopulateMixin's override"
    )
