"""Integration tests for the FigPack curation tables.

Skipped unless the ``spikesorting-v2-curation`` extra is installed.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from tests.spikesorting.v2._required_data import skip_unless_fixtures_required

_FIGPACK_MISSING = (
    importlib.util.find_spec("figpack") is None
    or importlib.util.find_spec("figpack_spike_sorting") is None
)

pytestmark = pytest.mark.skipif(
    _FIGPACK_MISSING,
    reason="requires the spikesorting-v2-curation extra (figpack)",
)


def _figpack_rejected_files(bundle: Path) -> list[str]:
    """Return bundle files figpack.org refuses to upload.

    Mirrors ``validateFilePath`` in figpack's
    ``figpack-api-cf/src/handlers/uploadHandler.ts`` (18f05ff314).
    """
    import re

    exact = {
        "index.html",
        "manifest.json",
        "extension_manifest.json",
        "annotations.json",
    }
    zarr_meta = {".zattrs", ".zgroup", ".zarray", ".zmetadata"}
    rejected = []
    for file in sorted(p for p in bundle.rglob("*") if p.is_file()):
        path = file.relative_to(bundle).as_posix()
        name = path.rsplit("/", 1)[-1]
        accepted = (
            path in exact
            or path.endswith(".html")
            or (path.startswith("extension-") and path.endswith(".js"))
            or (
                path.startswith("assets/neurosift-logo")
                and path.endswith(".png")
            )
            or (path.startswith("assets/") and path.endswith((".js", ".css")))
            or (
                path.startswith("data.zarr/")
                and (
                    re.fullmatch(r"[0-9]+(\.[0-9]+)*", name) is not None
                    or name in zarr_meta
                    or re.fullmatch(r"_consolidated_[0-9]+\.dat", name)
                    is not None
                )
            )
        )
        if not accepted:
            rejected.append(path)
    return rejected


class _FakeFigpackOrg:
    """figpack.org for tests: its upload file rules, User-Agent block, expiry.

    ``expiration`` is epoch milliseconds, ``0`` for a pinned figure.
    """

    def __init__(self):
        self.files = {}
        self.expiration = 0
        self.n_uploads = 0
        self.upload_kwargs = None

    def install(self, monkeypatch):
        import urllib.request

        import figpack.core._upload_bundle as upload_module

        monkeypatch.setenv("FIGPACK_API_KEY", "test-key")
        monkeypatch.setattr(upload_module, "_upload_bundle", self.upload)
        monkeypatch.setattr(urllib.request, "urlopen", self.urlopen)

    def upload(self, tmpdir, **kwargs):
        bundle = Path(tmpdir)
        rejected = _figpack_rejected_files(bundle)
        if rejected:  # the message figpack.org returns
            raise Exception(
                f"Invalid file path {rejected[0]}. "
                "Must be a valid figpack file type."
            )
        self.n_uploads += 1
        self.upload_kwargs = kwargs
        base = f"https://figures.example.test/figures/{self.n_uploads}"
        for file in bundle.rglob("*"):
            if file.is_file():
                path = file.relative_to(bundle).as_posix()
                self.files[f"{base}/{path}"] = file.read_bytes()
        return f"{base}/index.html"

    def save_annotations(self, uri: str, annotations: dict) -> None:
        base = uri.removesuffix("/index.html")
        self.files[f"{base}/annotations.json"] = json.dumps(
            annotations
        ).encode()

    def remove(self, uri: str) -> None:
        base = uri.removesuffix("/index.html")
        for url in [u for u in self.files if u.startswith(base + "/")]:
            del self.files[url]

    def urlopen(self, request, timeout=None):
        import io
        import urllib.error

        url = getattr(request, "full_url", request)
        agent = getattr(request, "get_header", lambda *_: "")("User-agent", "")
        if not agent or agent.startswith("Python-urllib"):
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
        base = url.rsplit("/", 1)[0]
        if url.endswith("/figpack.json") and f"{base}/index.html" in self.files:
            body = json.dumps({"expiration": self.expiration}).encode()
        elif url in self.files:
            body = self.files[url]
        else:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return io.BytesIO(body)


def _units_table_column_keys(bundle: Path) -> list[list[str]]:
    """Return every FigPack UnitsTable's column keys from an offline bundle."""
    metadata = json.loads((bundle / "data.zarr" / ".zmetadata").read_text())
    tables: list[list[str]] = []
    for path, attrs in metadata.get("metadata", {}).items():
        if not path.endswith(".zattrs"):
            continue
        if attrs.get("view_type") != "spike_sorting.UnitsTable":
            continue
        tables.append([column["key"] for column in attrs.get("columns", [])])
    return tables


def test_build_curation_view_offline_creates_bundle(
    populated_sorting_with_curation,
):
    """build_curation_view(upload=False) saves a real, openable static bundle."""
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration

    uri = FigPackCuration.build_curation_view(
        populated_sorting_with_curation, upload=False
    )
    bundle = Path(uri)
    assert bundle.is_dir()
    assert (bundle / "index.html").exists()
    assert (bundle / "data.zarr").exists()
    # A local bundle must also be uploadable.
    assert _figpack_rejected_files(bundle) == []


def test_displayed_unit_properties_render_in_bundle(
    populated_sorting_with_curation,
):
    """Explicit SI unit-table properties are written into the FigPack bundle."""
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration

    uri = FigPackCuration.build_curation_view(
        populated_sorting_with_curation,
        upload=False,
        displayed_unit_properties=["x", "y"],
    )
    tables = _units_table_column_keys(Path(uri))
    assert any({"x", "y"} <= set(columns) for columns in tables), tables


def test_displayed_unit_properties_reject_missing(
    populated_sorting_with_curation,
):
    """Explicit unavailable unit-table properties fail instead of disappearing."""
    from spyglass.spikesorting.v2.exceptions import (
        FigPackDisplayedUnitPropertyError,
    )
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration

    with pytest.raises(FigPackDisplayedUnitPropertyError, match="not_a_column"):
        FigPackCuration.build_curation_view(
            populated_sorting_with_curation,
            upload=False,
            displayed_unit_properties=["not_a_column"],
        )


def test_selection_and_view_are_idempotent(
    populated_sorting_with_curation, tmp_path
):
    """Identical config -> one selection id and one populated view."""
    from spyglass.spikesorting.v2.figpack_curation import (
        FigPackCuration,
        FigPackCurationSelection,
    )

    first = FigPackCurationSelection.insert_selection(
        populated_sorting_with_curation
    )
    second = FigPackCurationSelection.insert_selection(
        populated_sorting_with_curation
    )
    assert first == second

    first_build = FigPackCuration.build_curation_view_result(
        populated_sorting_with_curation, upload=False
    )
    second_build = FigPackCuration.build_curation_view_result(
        populated_sorting_with_curation, upload=False
    )
    assert not first_build.reused
    assert second_build.reused
    assert first_build.uri == second_build.uri
    assert len(FigPackCuration & first) == 1

    # A database row whose local artifact disappeared is rebuilt, not reused.
    import shutil

    shutil.rmtree(second_build.uri)
    message = FigPackCuration.drop_unavailable_view(first)
    assert second_build.uri in message and "Draft labels" in message
    assert not (FigPackCuration & first)
    assert FigPackCurationSelection & first
    assert FigPackCuration.drop_unavailable_view(first) is None

    rebuilt = FigPackCuration.build_curation_view_result(
        populated_sorting_with_curation, upload=False
    )
    assert Path(rebuilt.uri).is_dir()
    shutil.rmtree(rebuilt.uri)
    rebuilt = FigPackCuration.build_curation_view_result(
        populated_sorting_with_curation, upload=False
    )
    assert not rebuilt.reused
    assert Path(rebuilt.uri).is_dir()

    # A bundle under another machine's FigPack folder may still exist there:
    # its row is kept and only a warning is returned.
    shutil.rmtree(rebuilt.uri)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "spyglass.settings.figpack_dir", str(tmp_path / "elsewhere")
        )
        message = FigPackCuration.drop_unavailable_view(first)
        assert "outside this machine's FigPack folder" in message
        assert (FigPackCuration & first).fetch1("figpack_uri") == rebuilt.uri
    # Back under its own folder, the missing bundle is dropped and rebuilt.
    assert "Draft labels" in FigPackCuration.drop_unavailable_view(first)
    restored = FigPackCuration.build_curation_view_result(
        populated_sorting_with_curation, upload=False
    )
    assert Path(restored.uri).is_dir()


def test_populate_rebuilds_reclaimed_inventoried_analyzer(
    populated_sorting_with_curation,
):
    """A reclaimed display analyzer with an inventory row still builds a view.

    Rebuilding the display analyzer re-inventories it through
    ``SortingAnalyzerVersions.populate``, which DataJoint refuses inside a
    transaction. The view's populate must therefore resolve (and self-heal)
    the analyzer before its insert transaction opens.
    """
    import shutil

    from spyglass.spikesorting.v2._storage.analyzer_cache import analyzer_path
    from spyglass.spikesorting.v2.figpack_curation import (
        FigPackCuration,
        FigPackCurationSelection,
    )
    from spyglass.spikesorting.v2.recompute import SortingAnalyzerVersions
    from spyglass.spikesorting.v2.sorting import Sorting

    sorting_id = populated_sorting_with_curation["sorting_id"]
    recipe = (Sorting & {"sorting_id": sorting_id}).fetch1(
        "display_waveform_params_name"
    )
    inventory_key = {"sorting_id": sorting_id, "waveform_params_name": recipe}
    SortingAnalyzerVersions.populate(inventory_key, reserve_jobs=False)
    assert SortingAnalyzerVersions & inventory_key

    selection = FigPackCurationSelection.insert_selection(
        populated_sorting_with_curation
    )
    (FigPackCuration & selection).delete(safemode=False)
    folder = analyzer_path(sorting_id, recipe)
    shutil.rmtree(folder)

    FigPackCuration.populate(selection, reserve_jobs=False)

    assert Path((FigPackCuration & selection).fetch1("figpack_uri")).is_dir()
    assert folder.is_dir()
    assert SortingAnalyzerVersions & inventory_key


def test_make_compute_touches_no_database(
    populated_sorting_with_curation, monkeypatch
):
    """The view build and publish run on fetched inputs with no DB access."""
    from spyglass.spikesorting.v2.figpack_curation import (
        FigPackCuration,
        FigPackCurationSelection,
    )
    from tests.spikesorting.v2._tripart_helpers import forbid_db_queries

    selection = FigPackCurationSelection.insert_selection(
        populated_sorting_with_curation, displayed_unit_properties=["x", "y"]
    )
    table = FigPackCuration()
    fetched = table.make_fetch(selection)
    with forbid_db_queries(monkeypatch, "FigPackCuration.make_compute"):
        computed = table.make_compute(selection, *fetched)

    # The offline bundle is staged privately; make_insert moves it to the URI.
    staged = Path(computed.staged_bundle)
    try:
        assert staged.parent == Path(computed.figpack_uri).parent
        assert staged.is_dir()
        assert (staged / "annotations.json").exists()
    finally:
        import shutil

        shutil.rmtree(staged, ignore_errors=True)


def test_changed_second_fetch_leaves_bundles_untouched(
    populated_sorting_with_curation, monkeypatch
):
    """A view populate DataJoint refuses after compute leaves no bundle.

    The bundle is saved in ``make_compute``, outside the transaction. If
    DataJoint refuses before ``make_insert``, the staged bundle is removed and
    the durable path (a concurrent committed bundle) is left alone.
    """
    from datajoint.errors import DataJointError

    from spyglass.spikesorting.v2.figpack_curation import (
        FigPackCuration,
        FigPackCurationSelection,
        figpack_bundle_path,
    )
    from tests.spikesorting.v2._tripart_helpers import change_second_fetch

    selection = FigPackCurationSelection.insert_selection(
        populated_sorting_with_curation
    )
    (FigPackCuration & selection).delete(safemode=False)
    bundle = figpack_bundle_path(selection["figpack_curation_id"])
    if bundle.exists():
        import shutil

        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)
    (bundle / "sentinel.txt").write_text("committed elsewhere")

    with monkeypatch.context() as patch:
        change_second_fetch(patch, FigPackCuration)
        with pytest.raises(DataJointError, match="Referential integrity"):
            FigPackCuration.populate(selection, reserve_jobs=False)
    assert not (FigPackCuration & selection)
    assert (bundle / "sentinel.txt").read_text() == "committed elsewhere"
    assert not list(bundle.parent.glob(f".{bundle.name}.build-*"))

    FigPackCuration.populate(selection, reserve_jobs=False)
    assert (FigPackCuration & selection).fetch1("figpack_uri") == str(bundle)
    assert (bundle / "index.html").exists()
    assert not (bundle / "sentinel.txt").exists()
    assert not list(bundle.parent.glob(f".{bundle.name}.*"))


def test_bundle_install_keeps_old_bundle_when_replace_fails(
    dj_conn, tmp_path, monkeypatch
):
    """A failed install restores the previous bundle; a good one replaces it."""
    import os

    from spyglass.spikesorting.v2._storage.analyzer_cache import (
        install_staged_folder,
    )

    def _folder(name, text):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "index.html").write_text(text)
        return folder

    bundle = _folder("figure", "old")
    staged = _folder(".figure.build-1", "new")
    real_replace = os.replace
    calls = []

    def _fail_install(src, dst):
        calls.append((src, dst))
        if Path(src) == staged:
            raise OSError("simulated rename failure")
        return real_replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", _fail_install)
        with pytest.raises(OSError, match="simulated rename failure"):
            install_staged_folder(str(staged), str(bundle))
    assert len(calls) == 3  # move aside, failed install, restore
    assert (bundle / "index.html").read_text() == "old"
    assert (staged / "index.html").read_text() == "new"
    assert not list(tmp_path.glob(".figure.trash-*"))

    install_staged_folder(str(staged), str(bundle))
    assert (bundle / "index.html").read_text() == "new"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["figure"]


def test_edited_curation_round_trips(populated_sorting_with_curation):
    """A user's edited annotations.json round-trips to (labels, merge_groups)."""
    from spyglass.spikesorting.v2._review.annotations import (
        labels_and_merges_to_annotations,
    )
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration

    uri = FigPackCuration.build_curation_view(
        populated_sorting_with_curation, upload=False
    )

    # Simulate a curator editing in the browser and saving: overwrite the
    # figure's annotations.json with a known state.
    edited_labels = {0: ["noise"], 1: ["accept"]}
    edited_merges = [[0, 1]]
    (Path(uri) / "annotations.json").write_text(
        json.dumps(
            labels_and_merges_to_annotations(edited_labels, edited_merges)
        )
    )

    labels, merge_groups = FigPackCuration.fetch_curation_from_uri(uri)
    assert labels == edited_labels
    assert merge_groups == edited_merges


def test_pristine_view_round_trips_to_empty(populated_sorting_with_curation):
    """A never-edited figure fetches empty and will not import by accident."""
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration

    uri = FigPackCuration.build_curation_view(
        populated_sorting_with_curation, upload=False
    )
    # The root curation has no labels/merges, so the seeded state is empty.
    assert FigPackCuration.fetch_curation_from_uri(uri) == ({}, [])
    with pytest.raises(ValueError, match="no edited labels or merge groups"):
        FigPackCuration.save_curation_from_uri(
            uri, populated_sorting_with_curation
        )


def test_save_curation_from_uri_commits_browser_edits(
    populated_sorting_with_curation,
):
    """The user workflow: browser edits import as a child curation."""
    from spyglass.spikesorting.v2._review.annotations import (
        labels_and_merges_to_annotations,
    )
    from spyglass.spikesorting.v2.curation import CurationV2
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration

    root = populated_sorting_with_curation
    unit_ids = sorted(int(u) for u in (CurationV2.Unit & root).fetch("unit_id"))
    if not unit_ids:
        skip_unless_fixtures_required("need >=1 curated unit to label")
    labeled = unit_ids[0]

    uri = FigPackCuration.build_curation_view(root, upload=False)
    # Simulate a curator labeling one unit 'noise' in the browser and saving.
    edited_labels = {labeled: ["noise"]}
    (Path(uri) / "annotations.json").write_text(
        json.dumps(labels_and_merges_to_annotations(edited_labels, []))
    )

    # Return path: the helper reads the edited state and saves a child curation.
    labels, merge_groups = FigPackCuration.fetch_curation_from_uri(uri)
    assert labels == edited_labels
    child = FigPackCuration.save_curation_from_uri(
        uri,
        root,
        description="curator=alice; curated in FigPack",
    )

    assert child["curation_id"] != root["curation_id"]
    assert (CurationV2 & child).fetch1("curation_source") == "figpack"
    from spyglass.spikesorting.v2.figpack_curation import (
        FigPackCurationCommit,
        _figure_base,
    )

    committed_from = (FigPackCurationCommit * FigPackCuration & child).fetch(
        "figpack_uri"
    )
    assert [_figure_base(u) for u in committed_from] == [_figure_base(uri)]
    assert (CurationV2 & child).fetch1("description") == (
        "curator=alice; curated in FigPack"
    )
    stored = {
        (int(r["unit_id"]), r["curation_label"])
        for r in (CurationV2.UnitLabel & child).fetch(as_dict=True)
    }
    assert stored == {(labeled, "noise")}


def test_verified_save_refuses_reused_numeric_curation_id(
    planted_two_unit_sort,
):
    """An old figure cannot attach after its numeric parent id is reused."""
    from tests.spikesorting.v2._ingest_helpers import (
        clear_curations_for,
        reuse_curation_number,
    )

    from spyglass.spikesorting.v2.curation import CurationV2
    from spyglass.spikesorting.v2.exceptions import FigPackIdentityError
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration

    clear_curations_for(planted_two_unit_sort)
    try:
        original = CurationV2.create_initial_curation(planted_two_unit_sort)
        uri = FigPackCuration.build_curation_view(original, upload=False)
        original_uuid = (CurationV2 & original).fetch1("curation_uuid")
        (CurationV2 & original).delete(safemode=False)
        reuse_curation_number(original)
        replacement = CurationV2.create_initial_curation(planted_two_unit_sort)
        assert replacement["curation_id"] == original["curation_id"]
        assert (CurationV2 & replacement).fetch1("curation_uuid") != (
            original_uuid
        )
        with pytest.raises(FigPackIdentityError, match="not a FigPack figure"):
            FigPackCuration.save_curation_from_uri(
                uri, replacement, allow_empty=True
            )
    finally:
        clear_curations_for(planted_two_unit_sort)


def test_identityless_figure_is_rejected_without_creating_a_child(
    planted_two_unit_sort, tmp_path
):
    """An annotation-only figure cannot attach edits to an asserted parent."""
    from tests.spikesorting.v2._ingest_helpers import clear_curations_for

    from spyglass.spikesorting.v2._review.annotations import (
        labels_and_merges_to_annotations,
    )
    from spyglass.spikesorting.v2.curation import CurationV2
    from spyglass.spikesorting.v2.exceptions import FigPackIdentityError
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration
    from spyglass.spikesorting.v2.sorting import Sorting

    clear_curations_for(planted_two_unit_sort)
    try:
        root = CurationV2.create_initial_curation(planted_two_unit_sort)
        unit_id = int(
            sorted((Sorting.Unit & planted_two_unit_sort).fetch("unit_id"))[0]
        )
        bundle = tmp_path / "identityless-figure"
        bundle.mkdir()
        (bundle / "annotations.json").write_text(
            json.dumps(
                labels_and_merges_to_annotations({unit_id: ["noise"]}, [])
            )
        )
        before = len(CurationV2 & planted_two_unit_sort)
        for allow_empty in (False, True):
            with pytest.raises(
                FigPackIdentityError, match="not a FigPack figure"
            ):
                FigPackCuration.save_curation_from_uri(
                    str(bundle), root, allow_empty=allow_empty
                )
        assert len(CurationV2 & planted_two_unit_sort) == before
    finally:
        clear_curations_for(planted_two_unit_sort)


@pytest.mark.db_unit
def test_upload_without_api_key_raises(dj_conn, monkeypatch):
    """upload=True without FIGPACK_API_KEY raises a clear, typed error."""
    from spyglass.spikesorting.v2.exceptions import FigPackUploadError
    from spyglass.spikesorting.v2.figpack_curation import _publish_view

    monkeypatch.delenv("FIGPACK_API_KEY", raising=False)
    with pytest.raises(FigPackUploadError):
        # The credential gate fires before the view is ever shown, so a dummy
        # view object never gets touched.
        _publish_view(
            view=object(),
            upload=True,
            ephemeral=False,
            title="x",
            figpack_curation_id="x",
            annotations={},
        )


@pytest.mark.db_unit
def test_fetch_from_unreachable_uri_fails_closed(dj_conn):
    """An unreachable figure raises, not silently look like 'no edits'."""
    from spyglass.spikesorting.v2.exceptions import FigPackRetrievalError
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration

    # Port 9 (discard) refuses the connection -> URLError, not a 404.
    with pytest.raises(FigPackRetrievalError):
        FigPackCuration.fetch_curation_from_uri("http://127.0.0.1:9/figure")


def test_ephemeral_normalized_when_offline(populated_sorting_with_curation):
    """ephemeral is inert offline -> normalized away (one identity, stored 0)."""
    from spyglass.spikesorting.v2.figpack_curation import (
        FigPackCurationSelection,
    )

    with_ephemeral = FigPackCurationSelection.insert_selection(
        populated_sorting_with_curation, upload=False, ephemeral=True
    )
    without_ephemeral = FigPackCurationSelection.insert_selection(
        populated_sorting_with_curation, upload=False, ephemeral=False
    )
    assert with_ephemeral == without_ephemeral
    assert (
        int((FigPackCurationSelection & with_ephemeral).fetch1("ephemeral"))
        == 0
    )


def test_merged_curation_opens(planted_two_unit_sort):
    """A merged curation builds from its own analyzer and unit namespace."""
    from tests.spikesorting.v2._ingest_helpers import clear_curations_for

    from spyglass.spikesorting.v2.curation import CurationV2
    from spyglass.spikesorting.v2.figpack_curation import (
        FigPackCuration,
        FigPackCurationSelection,
    )
    from spyglass.spikesorting.v2.sorting import Sorting

    clear_curations_for(planted_two_unit_sort)  # package-scoped sort is shared
    unit_ids = sorted(
        int(u) for u in (Sorting.Unit & planted_two_unit_sort).fetch("unit_id")
    )
    merged = CurationV2.insert_curation(
        sorting_key=planted_two_unit_sort,
        merge_groups=[unit_ids[:2]],
        apply_merge=True,
    )
    try:
        selection = FigPackCurationSelection.insert_selection(merged)
        uri = FigPackCuration.build_curation_view(merged, upload=False)
        assert Path(uri).is_dir()
        assert FigPackCuration & selection
        assert len(CurationV2.Unit & merged) == len(unit_ids) - 1
    finally:
        clear_curations_for(planted_two_unit_sort)


def test_upload_of_labeled_curation_is_seeded(
    planted_two_unit_sort, monkeypatch
):
    """Hosted publishing uploads seeded annotations that read back."""
    from tests.spikesorting.v2._ingest_helpers import clear_curations_for

    from spyglass.spikesorting.v2.curation import CurationV2
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration
    from spyglass.spikesorting.v2.sorting import Sorting

    clear_curations_for(planted_two_unit_sort)  # package-scoped sort is shared
    unit_ids = sorted(
        int(u) for u in (Sorting.Unit & planted_two_unit_sort).fetch("unit_id")
    )
    labeled = CurationV2.insert_curation(
        sorting_key=planted_two_unit_sort, labels={unit_ids[0]: ["noise"]}
    )
    host = _FakeFigpackOrg()
    host.install(monkeypatch)
    try:
        uri = FigPackCuration.build_curation_view(labeled, upload=True)
        assert host.upload_kwargs["use_consolidated_metadata_only"] is True
        labels, merges = FigPackCuration.fetch_curation_from_uri(uri)
        assert labels == {unit_ids[0]: ["noise"]}
        assert merges == []
        # A live hosted figure is reused without re-uploading.
        again = FigPackCuration.build_curation_view_result(labeled, upload=True)
        assert again.reused and again.uri == uri
        assert host.n_uploads == 1
    finally:
        clear_curations_for(planted_two_unit_sort)


def test_expired_hosted_figure_is_rebuilt_unless_it_has_edits(
    planted_two_unit_sort, monkeypatch
):
    """An expired or removed hosted figure is rebuilt; unimported edits raise."""
    from tests.spikesorting.v2._ingest_helpers import clear_curations_for

    from spyglass.spikesorting.v2._review.annotations import (
        default_label_options,
        labels_and_merges_to_annotations,
    )
    from spyglass.spikesorting.v2.curation import CurationV2
    from spyglass.spikesorting.v2.exceptions import FigPackRetrievalError
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration
    from spyglass.spikesorting.v2.sorting import Sorting

    clear_curations_for(planted_two_unit_sort)  # package-scoped sort is shared
    unit_ids = sorted(
        int(u) for u in (Sorting.Unit & planted_two_unit_sort).fetch("unit_id")
    )
    root = CurationV2.create_initial_curation(planted_two_unit_sort)
    host = _FakeFigpackOrg()
    host.install(monkeypatch)
    try:
        first = FigPackCuration.build_curation_view(root, upload=True)
        host.expiration = 1  # expired, still served
        second = FigPackCuration.build_curation_view_result(root, upload=True)
        assert not second.reused and second.uri != first
        host.save_annotations(
            second.uri,
            labels_and_merges_to_annotations(
                {unit_ids[0]: ["noise"]},
                [],
                label_options=default_label_options(),
            ),
        )
        with pytest.raises(FigPackRetrievalError, match="not imported"):
            FigPackCuration.build_curation_view(root, upload=True)
        host.remove(second.uri)
        with pytest.raises(FigPackRetrievalError, match="HTTP 404"):
            FigPackCuration.fetch_curation_from_uri(second.uri)
        third = FigPackCuration.build_curation_view_result(root, upload=True)
        assert not third.reused and host.n_uploads == 3
    finally:
        clear_curations_for(planted_two_unit_sort)


@pytest.mark.db_unit
def test_fetch_from_nonexistent_local_path_fails_closed(dj_conn):
    """A missing/typoed local figure path raises, not look like 'no edits'."""
    from spyglass.spikesorting.v2.exceptions import FigPackRetrievalError
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration

    with pytest.raises(FigPackRetrievalError):
        FigPackCuration.fetch_curation_from_uri(
            "/tmp/figpack_does_not_exist_xyz/figure"
        )


def test_displayed_unit_properties_public_but_metrics_not_public(dj_conn):
    """Expose SI-native unit properties, not v1's narrower metrics name.

    Importing the table classes activates DataJoint schemas, so depend on the
    DB fixture even though this assertion only inspects public signatures.
    """
    import inspect

    from spyglass.spikesorting.v2.figpack_curation import (
        FigPackCuration,
        FigPackCurationSelection,
    )

    selection_params = inspect.signature(
        FigPackCurationSelection.insert_selection
    ).parameters
    build_params = inspect.signature(
        FigPackCuration.build_curation_view
    ).parameters
    assert "displayed_unit_properties" in selection_params
    assert "displayed_unit_properties" in build_params
    assert "metrics" not in selection_params
    assert "metrics" not in build_params
    assert (
        "parent_curation_key"
        in inspect.signature(FigPackCuration.save_curation_from_uri).parameters
    )
    assert (
        "allow_empty"
        in inspect.signature(FigPackCuration.save_curation_from_uri).parameters
    )


def test_make_rejects_tampered_config_hash(populated_sorting_with_curation):
    """A bypassed selection whose config hash != its fields is refused."""
    from spyglass.spikesorting.v2._review.annotations import (
        default_label_options,
        pack_display_config,
    )
    from spyglass.spikesorting.v2._core.selection_identity import (
        deterministic_id,
    )
    from spyglass.spikesorting.v2.exceptions import SchemaBypassError
    from spyglass.spikesorting.v2.figpack_curation import (
        FigPackCuration,
        FigPackCurationSelection,
    )

    label_options = default_label_options()
    # A config hash that does NOT match the row's own fields; pair it with the
    # id derived from that same wrong hash so the hash recheck (not the id
    # recheck) is what fires.
    wrong_hash = "0" * 64
    identity = {
        **populated_sorting_with_curation,
        "figpack_params_hash": wrong_hash,
    }
    figpack_id = deterministic_id("figpack_curation", identity)
    FigPackCurationSelection.insert1(
        {
            **identity,
            "figpack_curation_id": figpack_id,
            "label_options": label_options,
            "displayed_unit_properties": pack_display_config(None),
            "upload": False,
            "ephemeral": False,
        },
        allow_direct_insert=True,
    )
    with pytest.raises(SchemaBypassError):
        FigPackCuration.populate({"figpack_curation_id": figpack_id})


def test_make_rejects_offline_ephemeral_bypass(populated_sorting_with_curation):
    """A bypassed upload=False + ephemeral=True row is refused (inert flag)."""
    from spyglass.spikesorting.v2._review.annotations import (
        default_label_options,
        pack_display_config,
        figpack_params_hash,
    )
    from spyglass.spikesorting.v2._core.selection_identity import (
        deterministic_id,
    )
    from spyglass.spikesorting.v2.curation import CurationV2
    from spyglass.spikesorting.v2.exceptions import SchemaBypassError
    from spyglass.spikesorting.v2.figpack_curation import (
        FigPackCuration,
        FigPackCurationSelection,
    )

    label_options = default_label_options()
    # Hash/id computed FOR the offline+ephemeral combo, so the hash/id rechecks
    # pass and the offline-ephemeral invariant is what fires.
    config_hash = figpack_params_hash(
        sorting_id=populated_sorting_with_curation["sorting_id"],
        curation_id=populated_sorting_with_curation["curation_id"],
        curation_uuid=(CurationV2 & populated_sorting_with_curation).fetch1(
            "curation_uuid"
        ),
        label_options=label_options,
        displayed_unit_properties=None,
        upload=False,
        ephemeral=True,
    )
    identity = {
        **populated_sorting_with_curation,
        "figpack_params_hash": config_hash,
    }
    figpack_id = deterministic_id("figpack_curation", identity)
    FigPackCurationSelection.insert1(
        {
            **identity,
            "figpack_curation_id": figpack_id,
            "label_options": label_options,
            "displayed_unit_properties": pack_display_config(None),
            "upload": False,
            "ephemeral": True,
        },
        allow_direct_insert=True,
    )
    with pytest.raises(
        SchemaBypassError, match="upload=False with ephemeral=True"
    ):
        FigPackCuration.populate({"figpack_curation_id": figpack_id})


def test_make_revalidates_preview_bypassed_selection(planted_two_unit_sort):
    """A preview bypassing insert_selection is refused at populate time."""
    from tests.spikesorting.v2._ingest_helpers import clear_curations_for

    from spyglass.spikesorting.v2._review.annotations import (
        default_label_options,
        pack_display_config,
        figpack_params_hash,
    )
    from spyglass.spikesorting.v2._core.selection_identity import (
        deterministic_id,
    )
    from spyglass.spikesorting.v2.curation import CurationV2
    from spyglass.spikesorting.v2.figpack_curation import (
        FigPackCuration,
        FigPackCurationSelection,
    )
    from spyglass.spikesorting.v2.sorting import Sorting

    clear_curations_for(planted_two_unit_sort)
    unit_ids = sorted(
        int(u) for u in (Sorting.Unit & planted_two_unit_sort).fetch("unit_id")
    )
    preview = CurationV2.insert_curation(
        sorting_key=planted_two_unit_sort,
        merge_groups=[unit_ids[:2]],
        apply_merge=False,
    )
    label_options = default_label_options()
    config_hash = figpack_params_hash(
        sorting_id=preview["sorting_id"],
        curation_id=preview["curation_id"],
        curation_uuid=(CurationV2 & preview).fetch1("curation_uuid"),
        label_options=label_options,
        displayed_unit_properties=None,
        upload=False,
        ephemeral=False,
    )
    identity = {**preview, "figpack_params_hash": config_hash}
    figpack_id = deterministic_id("figpack_curation", identity)
    # Bypass insert_selection's guard via the documented escape hatch.
    FigPackCurationSelection.insert1(
        {
            **identity,
            "figpack_curation_id": figpack_id,
            "label_options": label_options,
            "displayed_unit_properties": pack_display_config(None),
            "upload": False,
            "ephemeral": False,
        },
        allow_direct_insert=True,
    )
    with pytest.raises(ValueError, match="preview/draft"):
        FigPackCuration.populate({"figpack_curation_id": figpack_id})
    clear_curations_for(planted_two_unit_sort)


def test_deleting_a_view_removes_its_local_bundle(
    populated_sorting_with_curation,
):
    """A deleted view's local bundle is removed with it; the selection's own
    delete does the same."""
    from spyglass.spikesorting.v2.figpack_curation import (
        FigPackCuration,
        FigPackCurationSelection,
    )

    built = FigPackCuration.build_curation_view_result(
        populated_sorting_with_curation, upload=False
    )
    key = {"figpack_curation_id": built.figpack_curation_id}
    assert Path(built.uri).is_dir()
    (FigPackCuration & key).delete(safemode=False)
    assert not Path(built.uri).exists()
    assert FigPackCurationSelection & key

    rebuilt = FigPackCuration.build_curation_view_result(
        populated_sorting_with_curation, upload=False
    )
    assert Path(rebuilt.uri).is_dir()
    (FigPackCurationSelection & key).delete(safemode=False)
    assert not (FigPackCuration & key)
    assert not Path(rebuilt.uri).exists()


def test_curation_delete_removes_its_review_bundles(
    populated_sorting_with_curation,
):
    """Deleting a curation cascades past the FigPack delete override, so
    the curation delete itself removes its views' local bundles."""
    from spyglass.spikesorting.v2.curation import CurationV2
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration

    uri = FigPackCuration.build_curation_view(
        populated_sorting_with_curation, upload=False
    )
    assert Path(uri).is_dir()
    (CurationV2 & populated_sorting_with_curation).delete(safemode=False)
    assert not Path(uri).exists()


def test_bundle_outside_the_cache_root_or_in_use_is_kept(
    populated_sorting_with_curation, tmp_path
):
    """Only a bundle in this machine's FigPack folder with no running review
    operation is removed; anything else is left in place."""
    import shutil

    from spyglass.spikesorting.v2._review.operations import (
        _acquire_operation_lock,
    )
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration

    built = FigPackCuration.build_curation_view_result(
        populated_sorting_with_curation, upload=False
    )
    key = {"figpack_curation_id": built.figpack_curation_id}
    try:
        with _acquire_operation_lock(built.uri):
            (FigPackCuration & key).delete(safemode=False)
        assert not (FigPackCuration & key)
        assert Path(built.uri).is_dir()

        orphans = FigPackCuration.find_orphaned_bundles()
        assert built.uri in orphans["disk_side"]
        assert Path(built.uri).is_dir()
        assert (
            built.uri
            in FigPackCuration.find_orphaned_bundles(dry_run=False)["disk_side"]
        )
        assert not Path(built.uri).exists()

        moved = FigPackCuration.build_curation_view_result(
            populated_sorting_with_curation, upload=False
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                "spyglass.settings.figpack_dir", str(tmp_path / "elsewhere")
            )
            (FigPackCuration & key).delete(safemode=False)
        assert Path(moved.uri).is_dir()
    finally:
        shutil.rmtree(built.uri, ignore_errors=True)
