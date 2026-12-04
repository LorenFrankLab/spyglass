"""Browser-first, identity-verified curation review facade.

The durable state is deliberately limited to existing immutable rows: a review
profile, evaluation, content-addressed FigPack selection, and figure bundle.
These value objects reconstruct progress from those rows and never add mutable
workflow-status schema.
"""

from __future__ import annotations

import uuid
import webbrowser
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import datajoint as dj
import pandas as pd

from spyglass.spikesorting.v2._curation.transforms import (
    allocate_merged_unit_ids,
    validate_merge_groups,
)
from spyglass.spikesorting.v2._review.annotations import (
    annotations_payload_hash,
    curation_annotations_to_labels_and_merges,
    unpack_display_config,
)
from spyglass.spikesorting.v2._core.lookup_validation import lossless_int
from spyglass.spikesorting.v2._review.profile import ReviewDisplayOptions
from spyglass.spikesorting.v2.curation_api import (
    CurationRef,
    EvaluationResult,
    EvaluationSpec,
    _uuid,
)
from spyglass.spikesorting.v2.exceptions import (
    FigPackIdentityError,
    ReviewChangedSincePreviewError,
    UnresolvedMergeLabelConflictError,
)
from spyglass.spikesorting.v2._review.delivery import with_focus_units
from spyglass.spikesorting.v2._review.inspection import (
    add_trace_inspection,
    inspection_view,
)
from spyglass.spikesorting.v2._review.operations import (
    ReviewOperationService,
    committed_review_result,
)
from spyglass.spikesorting.v2._review.unit_properties import (
    review_unit_properties,
)

if TYPE_CHECKING:
    from spyglass.spikesorting.v2._review.notebook import ReviewCommitPanel

ReviewStageState = Literal["computed", "reused", "complete"]


def _label_snapshot(
    labels: Mapping[int, Sequence[str]],
) -> Mapping[int, tuple[str, ...]]:
    """Return a stable, read-only labels mapping with empty values omitted."""
    return MappingProxyType(
        {
            int(unit_id): tuple(sorted(map(str, unit_labels)))
            for unit_id, unit_labels in sorted(labels.items())
            if unit_labels
        }
    )


def _profile_snapshot(ref: "ReviewProfileRef") -> dict:
    return {
        "review_profile_name": ref.review_profile_name,
        "profile_params_hash": ref.profile_params_hash,
        "evaluation_spec": {
            "metric_params_name": ref.evaluation_spec.metric_params_name,
            "auto_curation_rules_name": (
                ref.evaluation_spec.auto_curation_rules_name
            ),
        },
        "displayed_unit_properties": list(ref.displayed_unit_properties),
        "label_options": list(ref.label_options),
        "label_import_mode": ref.label_import_mode,
    }


@dataclass(frozen=True)
class ReviewProfileRef:
    """Resolved immutable browser-review profile."""

    review_profile_name: str
    profile_params_hash: str
    evaluation_spec: EvaluationSpec
    displayed_unit_properties: tuple[str, ...]
    label_options: tuple[str, ...]
    label_import_mode: Literal["replace", "overlay"]

    @classmethod
    def resolve(cls, profile: str | "ReviewProfileRef") -> "ReviewProfileRef":
        """Resolve and recheck a persisted profile by name.

        Parameters
        ----------
        profile : str or ReviewProfileRef
            A ``CurationReviewProfile`` name, or a reference to recheck.

        Returns
        -------
        ReviewProfileRef

        Raises
        ------
        ValueError
            If the name is not stored; the message lists the stored ones.
        """
        from spyglass.spikesorting.v2.review_profile import (
            FRANKLAB_REVIEW_PROFILE,
            CurationReviewProfile,
        )

        name = (
            profile.review_profile_name
            if isinstance(profile, cls)
            else str(profile)
        )
        rows = (CurationReviewProfile & {"review_profile_name": name}).fetch(
            as_dict=True
        )
        if len(rows) != 1:
            available = sorted(
                CurationReviewProfile.fetch("review_profile_name")
            )
            raise ValueError(
                f"Review profile {name!r} is not in CurationReviewProfile. "
                f"Available profiles: {available}. Call "
                "describe_review_profiles() to compare them; if none are "
                "listed, run initialize_v2_defaults() to install "
                f"{FRANKLAB_REVIEW_PROFILE!r}."
            )
        row = rows[0]
        resolved = cls(
            review_profile_name=str(row["review_profile_name"]),
            profile_params_hash=str(row["profile_params_hash"]),
            evaluation_spec=EvaluationSpec(
                metric_params_name=str(row["metric_params_name"]),
                auto_curation_rules_name=str(row["auto_curation_rules_name"]),
            ),
            displayed_unit_properties=tuple(
                map(str, row["displayed_unit_properties"])
            ),
            label_options=tuple(map(str, row["label_options"])),
            label_import_mode=str(row["label_import_mode"]),
        )
        if isinstance(profile, cls) and resolved != profile:
            raise ValueError(
                f"Review profile {name!r} no longer matches the pinned "
                f"profile_params_hash={profile.profile_params_hash}."
            )
        return resolved


def describe_review_profiles() -> pd.DataFrame:
    """Return a table of the stored review profiles and the presets they fit.

    A profile scores a curation with its own metric and rule recipes, so its
    verdicts match a run's auto-labels only when both recipe names match the
    run's pipeline preset.

    Returns
    -------
    pandas.DataFrame
        One row per ``CurationReviewProfile``, sorted by name, with columns
        ``review_profile_name``, ``metric_params_name``,
        ``auto_curation_rules_name``, ``matching_pipeline_presets`` (sorted
        preset names whose metric and rule recipes both match),
        ``displayed_unit_properties``, ``label_options`` and
        ``label_import_mode``. Empty with these columns when no profile is
        stored; ``initialize_v2_defaults()`` installs the Frank-lab one.
    """
    from spyglass.spikesorting.v2._orchestration.presets import (
        _all_pipeline_presets,
    )
    from spyglass.spikesorting.v2.review_profile import CurationReviewProfile

    columns = [
        "review_profile_name",
        "metric_params_name",
        "auto_curation_rules_name",
        "matching_pipeline_presets",
        "displayed_unit_properties",
        "label_options",
        "label_import_mode",
    ]
    presets = _all_pipeline_presets()
    rows = []
    for row in CurationReviewProfile.fetch(
        as_dict=True, order_by="review_profile_name"
    ):
        recipes = (row["metric_params_name"], row["auto_curation_rules_name"])
        rows.append(
            {
                "review_profile_name": row["review_profile_name"],
                "metric_params_name": row["metric_params_name"],
                "auto_curation_rules_name": row["auto_curation_rules_name"],
                "matching_pipeline_presets": sorted(
                    name
                    for name, preset in presets.items()
                    if (
                        preset.metric_params_name,
                        preset.auto_curation_rules_name,
                    )
                    == recipes
                ),
                "displayed_unit_properties": list(
                    row["displayed_unit_properties"]
                ),
                "label_options": list(row["label_options"]),
                "label_import_mode": row["label_import_mode"],
            }
        )
    return pd.DataFrame(rows, columns=columns)


@dataclass(frozen=True)
class ReviewStageStatus:
    """Named status derived from durable review rows.

    ``status`` is ``"computed"`` / ``"reused"`` when the call that produced
    this receipt classified its own work, or ``"complete"`` when it only
    attests that the step is done.
    """

    name: str
    status: ReviewStageState


@dataclass(frozen=True)
class MergeLabelConflict:
    """Incompatible contributor labels for one predicted merged unit."""

    merged_unit_id: int
    contributor_unit_ids: tuple[int, ...]
    contributor_labels: Mapping[int, tuple[str, ...]]

    def __post_init__(self):
        object.__setattr__(
            self,
            "contributor_labels",
            MappingProxyType(dict(self.contributor_labels)),
        )

    def inherited_labels(self) -> tuple[str, ...]:
        """Every contributor label, in contributor order (may repeat)."""
        return tuple(
            label
            for labels in self.contributor_labels.values()
            for label in labels
        )

    def resolution_choices(self, label_options: Sequence[str]) -> tuple:
        """Labels a reviewer may pick: the palette, then inherited labels.

        Deduplicated, keeping the first occurrence's order.
        """
        return tuple(dict.fromkeys([*label_options, *self.inherited_labels()]))


def _unknown_conflict_resolution_labels(
    values: Sequence[str],
    valid_labels: set[str],
    conflict: MergeLabelConflict,
) -> list[str]:
    """Return labels newly introduced by a merge-conflict resolution.

    Labels inherited from merged contributors are allowed even when absent
    from the profile palette.
    """
    return sorted(
        set(map(str, values)) - valid_labels - set(conflict.inherited_labels())
    )


@dataclass(frozen=True)
class FigPackReview:
    """Resumable handle for one profile-backed FigPack review."""

    review_id: uuid.UUID
    parent: CurationRef
    profile: ReviewProfileRef
    evaluation: EvaluationResult
    uri: str
    upload: bool
    ephemeral: bool
    stages: tuple[ReviewStageStatus, ...] = field(default_factory=tuple)
    display_options: ReviewDisplayOptions = field(
        default_factory=ReviewDisplayOptions
    )
    _started_sibling_uuids: tuple[uuid.UUID, ...] = field(
        default_factory=tuple, repr=False, compare=False
    )

    @property
    def is_hosted(self) -> bool:
        """Whether the review lives at a hosted (figpack.org) URL."""
        return self.uri.startswith(("http://", "https://"))

    def summary(self) -> str:
        """Identify displayed science, missing rule inputs, and the next action."""
        missing = self.evaluation.missing_qc_inputs()
        next_action = (
            "Use Curate Figure and Save Annotations, then run "
            "review.commit_panel() in the notebook. "
            if self.is_hosted
            else "Use Preview and commit in the browser; Save draft keeps "
            "unfinished edits. "
        )
        return (
            f"Review {self.review_id}: sorting {self.parent.sorting_id}, "
            f"curation {self.parent.curation_id} ({self.parent.curation_uuid}); "
            f"evaluation {self.evaluation.evaluation_id}.\n"
            f"QC: {int(missing.ne('').sum())}/{len(missing)} units have "
            "unavailable rule inputs (not a quality pass).\n"
            f"Display: {self.display_options.describe()}.\n"
            f"{next_action}"
            "Pending merges do not update these metrics."
        )

    def open(
        self,
        *,
        open_browser: bool = True,
        port: int | None = None,
        focus_unit_ids: Sequence[int] = (),
    ) -> str:
        """Deliver the review to a browser and return its URL.

        A hosted review opens its persisted URL. A local review serves the
        saved bundle (``self.uri``) over loopback from this process, so
        **Save draft** writes the ``annotations.json`` that
        :meth:`preview_import` reads. Repeated calls reuse the running server;
        after a kernel restart, ``resume()`` + ``open()`` serves it again.

        Local reviews: edit, **Save draft**, then **Preview and commit** in
        the browser. Hosted reviews: **Curate Figure**, **Save Annotations**,
        then ``review.commit_panel()`` in the notebook.

        Parameters
        ----------
        open_browser : bool, optional
            Launch the default browser (default). ``False`` only returns the
            URL. For a remote kernel, forward the port
            (``ssh -L <port>:localhost:<port> host``) and open the returned
            URL locally; editing requires a ``localhost`` origin.
        port : int, optional
            Loopback port for a local review's server (default: a free
            port). Ignored when this process already serves any review;
            inspections and child reviews share that server and port.
        focus_unit_ids : sequence of int, optional
            Units to select when the review opens, such as newly merged units.

        Returns
        -------
        str
            The URL that was (or can be) opened.
        """
        if self.is_hosted:
            url = self.uri
        else:
            from spyglass.spikesorting.v2._review.delivery import (
                serve_review_bundle,
            )

            url = serve_review_bundle(
                self.uri,
                port=port,
                operation_factory=lambda: ReviewOperationService.for_review(
                    self
                ),
            )

        url = with_focus_units(url, focus_unit_ids)
        if open_browser:
            webbrowser.open(url)
        return url

    def result(self) -> CurationRef:
        """Read the completed browser review's final, explicitly verified curation."""
        if self.is_hosted:
            raise ValueError(
                f"FigPackReview.result: review {self.review_id} is hosted "
                "(upload=True), so the browser cannot store a result. Commit "
                "it in Python: receipt = review.preview_import().commit(); "
                "receipt.curation is the result."
            )
        return committed_review_result(self)

    def inspect_units(
        self, unit_ids: Sequence[int], *, time_range=None, include_traces=False
    ):
        """Return a FigPack view of any units, including every selected CCG pair.

        Display with ``view.show(title="Selected units", upload=False,
        ephemeral=False)``. ``time_range=(start, stop)`` uses recording-relative
        seconds and shows every raster spike in that window.
        Without a window, the raster uses the review's overview budget. This
        inspection does not edit the draft or change evaluation settings.

        Parameters
        ----------
        unit_ids : sequence of int
            Units of this review's curation to show.
        time_range : tuple of (float, float), optional
            ``(start, stop)`` raster window in recording-relative seconds.
            Default ``None`` uses the overview budget.
        include_traces : bool, optional
            Also add a bounded spike-on-trace figure. Default ``False``.
        """
        from spyglass.spikesorting.v2._storage.observation_io import (
            cached_review_timeline,
            review_timeline,
        )
        from spyglass.spikesorting.v2._review.view import coerce_units_table_ids
        from spyglass.spikesorting.v2.figpack_curation import (
            FigPackCurationSelection,
            _curation_view_analyzer,
            _review_context_table,
        )

        stored = (
            FigPackCurationSelection & {"figpack_curation_id": self.review_id}
        ).fetch1("displayed_unit_properties")
        _, config = unpack_display_config(stored)
        table = _review_context_table(self.parent.as_key(), config)
        _, labels = _read_parent_units_and_labels(self.parent.as_key())
        table["committed_labels"] = [
            ", ".join(labels.get(int(unit), ())) for unit in table.index
        ]
        ids = [lossless_int(unit, "unit_id") for unit in unit_ids]
        if not ids:
            raise ValueError("Select at least one unit to inspect.")
        timeline = (
            review_timeline(self.parent.as_key())
            if self.is_hosted
            else cached_review_timeline(
                self.parent.as_key(),
                cache_path=Path(self.uri) / "spyglass_review_timeline.json",
                curation_uuid=self.parent.curation_uuid,
            )
        )
        with _curation_view_analyzer(self.parent) as analyzer:
            view = inspection_view(
                analyzer,
                self.display_options,
                unit_ids=ids,
                time_range=time_range,
                timeline=timeline,
                displayed_unit_properties=[],
                extra_unit_properties=review_unit_properties(
                    table, analyzer.unit_ids
                ),
            )
            if include_traces:
                add_trace_inspection(
                    analyzer, view, ids, time_range, timeline=timeline
                )
            coerce_units_table_ids(view)
        return view

    def commit_panel(self, *, open_browser: bool = True) -> ReviewCommitPanel:
        """Display a guided preview/commit action; return a panel with its receipt.

        Use ``panel = review.commit_panel()`` after saving the browser draft.
        Merge commits open the reevaluated child for verification. A no-change
        review has an explicit "Record reviewed" button.

        Parameters
        ----------
        open_browser : bool, optional
            Open the verification review of a merge commit in a browser.
            Default ``True``.
        """
        from spyglass.spikesorting.v2._review.notebook import ReviewCommitPanel

        return ReviewCommitPanel(self, open_browser=open_browser)

    def preview_import(self) -> "CurationChangeSet":
        """Read, verify, and diff browser edits without mutating state."""
        return _preview_review(self)

    @classmethod
    def find(
        cls, curation, *, profile: "str | ReviewProfileRef | None" = None
    ) -> tuple["FigPackReview", ...]:
        """Every built, profile-backed review of ``curation``, oldest first.

        A review's identity includes the parent's children when it started,
        so once the parent gains a child, ``start_review`` begins a new
        review. Use this to resume an earlier one. Expert (non-profile) views
        are not listed.

        Parameters
        ----------
        curation : CurationRef or mapping
            The reviewed parent.
        profile : str or ReviewProfileRef, optional
            Keep only reviews of this profile.

        Returns
        -------
        tuple of FigPackReview
            Ordered by the number of siblings that existed when each review
            started (a proxy for start order; the tables carry no timestamp).
        """
        from spyglass.spikesorting.v2.figpack_curation import (
            FigPackCuration,
            FigPackCurationSelection,
        )

        parent = CurationRef.from_key(curation)
        wanted = (
            None
            if profile is None
            else ReviewProfileRef.resolve(profile).review_profile_name
        )
        found = []
        for row in (FigPackCurationSelection & parent.as_key()).fetch(
            as_dict=True
        ):
            _, config = unpack_display_config(row["displayed_unit_properties"])
            if config is None or not (
                FigPackCuration
                & {"figpack_curation_id": row["figpack_curation_id"]}
            ):
                continue
            if wanted is not None and config["review_profile_name"] != wanted:
                continue
            found.append(cls.resume(row["figpack_curation_id"]))
        return tuple(sorted(found, key=lambda r: len(r._started_sibling_uuids)))

    @classmethod
    def resume(cls, review_id) -> "FigPackReview":
        """Reconstruct a review from its selection, bundle, and profile.

        Opens any reviewer's review, not only the current user's.

        Parameters
        ----------
        review_id : uuid.UUID or str
            The ``figpack_curation_id`` that ``start_review`` printed.

        Returns
        -------
        FigPackReview

        Raises
        ------
        LookupError
            If no review has this id, or its view was never built.
        """
        from spyglass.spikesorting.v2._review.view import require_figpack
        from spyglass.spikesorting.v2.figpack_curation import (
            FigPackCuration,
            FigPackCurationSelection,
            _assert_figure_identity,
            _assert_selection_identity,
        )

        require_figpack()
        key = {"figpack_curation_id": _uuid(review_id)}
        selections = (FigPackCurationSelection & key).fetch(as_dict=True)
        if len(selections) != 1:
            raise LookupError(
                f"FigPackReview.resume: no review with review_id={review_id} "
                "in this database. Use the ID printed by start_review, or "
                "list a curation's reviews with FigPackReview.find(curation)."
            )
        if not (FigPackCuration & key):
            raise LookupError(
                f"FigPackReview.resume: review {review_id} was selected but "
                "its view was never built (the build did not finish). Call "
                "start_review(...) again on the same curation to rebuild it."
            )
        selection = selections[0]
        _assert_selection_identity(selection, key)
        properties, config = unpack_display_config(
            selection["displayed_unit_properties"]
        )
        if config is None:
            raise FigPackIdentityError(
                f"FigPack selection {review_id} is an expert view, not a "
                "profile-backed resumable review."
            )
        parent = CurationRef.from_key(selection)
        uri = str((FigPackCuration & key).fetch1("figpack_uri"))
        _assert_figure_identity(
            uri,
            parent.as_key(),
            expected_config_hash=str(selection["figpack_params_hash"]),
        )
        profile = ReviewProfileRef.resolve(config["review_profile_name"])
        expected_profile = _profile_snapshot(profile)
        try:
            embedded_profile = {key: config[key] for key in expected_profile}
        except KeyError as exc:
            raise FigPackIdentityError(
                "Persisted FigPack review configuration is missing a profile "
                f"snapshot field: {exc.args[0]}."
            ) from exc
        if embedded_profile != expected_profile:
            raise FigPackIdentityError(
                "Persisted FigPack review configuration no longer matches its "
                "immutable CurationReviewProfile snapshot."
            )
        if list(properties or []) != list(profile.displayed_unit_properties):
            raise FigPackIdentityError(
                "FigPack selection display properties differ from its review "
                "profile snapshot."
            )
        evaluation = EvaluationResult.from_key(
            {"curation_evaluation_id": config["curation_evaluation_id"]}
        )
        if evaluation.curation != parent or evaluation.spec != (
            profile.evaluation_spec
        ):
            raise FigPackIdentityError(
                "FigPack review evaluation does not match its pinned parent "
                "and profile recipe."
            )
        delivery = config["delivery"]
        return cls(
            review_id=_uuid(review_id),
            parent=parent,
            profile=profile,
            evaluation=evaluation,
            uri=uri,
            upload=bool(delivery["upload"]),
            ephemeral=bool(delivery["ephemeral"]),
            stages=(
                ReviewStageStatus("identity_verified", "complete"),
                ReviewStageStatus("evaluation_populated", "reused"),
                ReviewStageStatus("verification_view_ready", "reused"),
            ),
            display_options=ReviewDisplayOptions.from_mapping(
                config.get("display")
            ),
            _started_sibling_uuids=tuple(
                _uuid(value)
                for value in config.get("sibling_uuids_at_start", [])
            ),
        )


@dataclass(frozen=True)
class CurationChangeSet:
    """Pure, identity-pinned preview of annotations waiting to import."""

    review: FigPackReview
    annotations_hash: str
    labels_before: Mapping[int, tuple[str, ...]]
    labels_after: Mapping[int, tuple[str, ...]]
    merge_groups: tuple[tuple[int, ...], ...]
    unit_count_before: int
    unit_count_after: int
    label_conflicts: tuple[MergeLabelConflict, ...]
    newer_sibling_curations: tuple[CurationRef, ...]
    reviewed_parent_created_at: Any
    reviewed_parent_created_by: str

    def merged_unit_ids(self) -> tuple[int, ...]:
        """Unit ids the merges will receive in the committed child.

        Reads the reviewed parent's unit ids from ``CurationV2.Unit`` and
        allocates as ``insert_curation`` does.
        """
        from spyglass.spikesorting.v2.curation import CurationV2

        source_ids = (CurationV2.Unit & self.review.parent.as_key()).fetch(
            "unit_id"
        )
        return tuple(allocate_merged_unit_ids(source_ids, self.merge_groups))

    @property
    def has_changes(self) -> bool:
        """Whether the browser edits differ from the committed parent."""
        return bool(self.merge_groups) or dict(self.labels_before) != dict(
            self.labels_after
        )

    def changed_units(self) -> "pd.DataFrame":
        """One row per unit whose labels changed or that joins a merge.

        Columns ``unit_id``, ``labels_before``, ``labels_after``,
        ``added``, ``removed`` (comma-joined) and ``merge_group`` (the
        proposed group the unit joins, or ``""``). Empty when nothing
        changed. Derived from the preview's fields; no database access.
        """
        group_of = {
            unit_id: ",".join(map(str, group))
            for group in self.merge_groups
            for unit_id in group
        }
        rows = []
        for unit_id in sorted(
            set(self.labels_before) | set(self.labels_after) | set(group_of)
        ):
            before = tuple(self.labels_before.get(unit_id, ()))
            after = tuple(self.labels_after.get(unit_id, ()))
            if before == after and unit_id not in group_of:
                continue
            rows.append(
                {
                    "unit_id": unit_id,
                    "labels_before": ",".join(before),
                    "labels_after": ",".join(after),
                    "added": ",".join(sorted(set(after) - set(before))),
                    "removed": ",".join(sorted(set(before) - set(after))),
                    "merge_group": group_of.get(unit_id, ""),
                }
            )
        return pd.DataFrame(
            rows,
            columns=[
                "unit_id",
                "labels_before",
                "labels_after",
                "added",
                "removed",
                "merge_group",
            ],
        )

    def next_step(self) -> str:
        """One line saying where this review stands and what to do next.

        Compares saved annotations with the reviewed parent only, so it
        cannot tell whether an identical diff was already committed.
        """
        hosted = self.review.is_hosted
        if self.has_changes:
            merges = len(self.merge_groups)
            action = (
                "inspect summary() and run commit() in Python "
                "(a diff committed earlier is reused)"
                if hosted
                else "use Preview and commit in the local browser"
            )
            conflicts = (
                " with conflict_resolutions for every listed conflict"
                if hosted
                else ", choosing the final labels for every listed conflict"
            )
            return (
                "Saved browser edits differ from the reviewed parent: "
                f"{len(self.changed_units())} changed unit(s), {merges} "
                f"proposed merge(s). Next: {action}"
                + (conflicts if self.label_conflicts else "")
                + "."
            )
        action = (
            "edit and Save Annotations in the hosted browser, or run "
            "commit(confirm_no_changes=True) in Python to record this curation as reviewed."
            if hosted
            else "edit and Save draft in the local browser, or use Preview and commit "
            "then the Record reviewed button (no changes)."
        )
        return (
            "No saved browser edits differ from curation "
            f"{self.review.parent.curation_id}. Next: {action}"
        )

    def summary(self) -> str:
        """A compact, human-readable account of the pending import."""
        parent = self.review.parent
        changed = self.changed_units()
        n_label_changes = int(
            ((changed["added"] != "") | (changed["removed"] != "")).sum()
        )
        lines = [
            f"Review {self.review.review_id} of curation "
            f"{parent.curation_id} (sorting {parent.sorting_id}, profile "
            f"{self.review.profile.review_profile_name!r}):",
            f"  units: {self.unit_count_before} -> {self.unit_count_after}",
            f"  label changes: {n_label_changes} unit(s)",
            "  proposed merges: "
            + (
                "; ".join(",".join(map(str, g)) for g in self.merge_groups)
                or "none"
            ),
        ]
        if self.label_conflicts:
            conflicts = ", ".join(
                f"merged unit {c.merged_unit_id} <- "
                + " | ".join(
                    f"{u}:{','.join(labels) or '-'}"
                    for u, labels in c.contributor_labels.items()
                )
                for c in self.label_conflicts
            )
            lines.append(f"  label conflicts (resolve on commit): {conflicts}")
        if self.newer_sibling_curations:
            siblings = ", ".join(
                str(ref.curation_id) for ref in self.newer_sibling_curations
            )
            lines.append(
                f"  note: newer sibling curation(s) of the same parent exist: "
                f"{siblings}"
            )
        if not self.has_changes:
            lines.append(
                "  no changes: commit(confirm_no_changes=True) records the "
                "review as verified"
            )
        return "\n".join(lines)

    def commit(
        self,
        *,
        conflict_resolutions: Mapping[int, tuple[str, ...]] | None = None,
        confirm_no_changes: bool = False,
        on_commit: Callable[[CurationRef], None] | None = None,
    ) -> "ReviewImportReceipt":
        """Commit exactly this preview after a UUID + annotation-hash recheck.

        Parameters
        ----------
        conflict_resolutions : dict, optional
            Merged ``unit_id`` to the labels it keeps; needs one entry per
            predicted merge label conflict.
        confirm_no_changes : bool, optional
            Record a review with no edits as an explicit reviewed child.
            Default ``False`` raises on an empty change set.
        on_commit : callable, optional
            Receives the durable child ``CurationRef`` before reevaluation.
            Connected delivery uses it to retain the child's identity if later
            work fails.

        Returns
        -------
        ReviewImportReceipt

        Raises
        ------
        ReviewChangedSincePreviewError
            If the bundle changed since this preview.
        UnresolvedMergeLabelConflictError
            If a merge label conflict has no resolution.
        ValueError
            If there are no changes and ``confirm_no_changes`` is False.
        """
        return _commit_change_set(
            self,
            conflict_resolutions=conflict_resolutions,
            confirm_no_changes=confirm_no_changes,
            on_commit=on_commit,
        )


@dataclass(frozen=True)
class ReviewImportReceipt:
    """Committed child, optional post-merge evaluation, and restart stages."""

    curation: CurationRef
    evaluation: EvaluationResult | None
    changes: CurationChangeSet
    warnings: tuple[str, ...]
    stages: tuple[ReviewStageStatus, ...]
    needs_merge_verification: bool

    def next_step(self) -> str:
        """One line saying whether the committed result is usable yet."""
        child = self.curation.curation_id
        if self.needs_merge_verification:
            return (
                f"Merged result (curation {child}) awaiting verification: "
                "continue_review().open(), inspect the merged units, then "
                "preview_import().commit(...) that look before using it."
            )
        return (
            f"Result available for analysis: curation {child}. Next: "
            "select_units_for_analysis(receipt.curation, policy=...)."
        )

    def continue_review(self) -> FigPackReview:
        """Open/reuse a verification review over the actual child."""
        return _start_review(
            self.curation,
            self.changes.review.profile,
            upload=self.changes.review.upload,
            ephemeral=self.changes.review.ephemeral,
            evaluation=self.evaluation,
            # A label-only commit has no child evaluation yet; evaluate the
            # child with the waveform windows the reviewer saw.
            metric_waveform_params_name=(
                self.changes.review.evaluation._metric_waveform_params_name()
            ),
            # Keep the reviewer's display budget.
            display_options=self.changes.review.display_options,
        )


def _review_config(
    parent: CurationRef,
    profile: ReviewProfileRef,
    evaluation: EvaluationResult,
    *,
    upload: bool,
    ephemeral: bool,
    display_options: ReviewDisplayOptions,
    reviewer: str,
) -> dict:
    """Return the immutable review snapshot hashed into the review id.

    ``reviewer`` (the DataJoint user) is part of the identity, so each
    reviewer of a curation gets their own bundle, draft and result. Another
    reviewer's review is opened deliberately with ``FigPackReview.resume``.
    """
    config = _profile_snapshot(profile)
    config.update(
        {
            "view_version": 4,
            "reviewer": reviewer,
            "curation_evaluation_id": str(evaluation.evaluation_id),
            "delivery": {
                "upload": bool(upload),
                "ephemeral": bool(ephemeral if upload else False),
            },
            # Display-only payload budget; part of the persisted review
            # identity so a rebuilt bundle shows the same sample.
            "display": display_options.as_dict(),
            "sibling_uuids_at_start": [
                str(child.curation_uuid) for child in parent.children
            ],
        }
    )
    return config


def _start_review(
    parent: CurationRef,
    profile: str | ReviewProfileRef,
    *,
    upload: bool = False,
    ephemeral: bool = False,
    evaluation: EvaluationResult | None = None,
    metric_waveform_params_name: str | None = None,
    display_options: ReviewDisplayOptions | Mapping | None = None,
) -> FigPackReview:
    """Evaluate one pinned curation and build/reuse its seeded review view.

    The shared body of the ``start_review`` methods; see
    :meth:`CurationRef.start_review` for the parameters. ``evaluation``, when
    given, must cover ``parent`` with the profile's exact recipe names (and
    ``metric_waveform_params_name``, if given) and be populated.
    """
    resolved_display = ReviewDisplayOptions.from_mapping(display_options)
    from spyglass.spikesorting.v2._review.view import require_figpack
    from spyglass.spikesorting.v2.figpack_curation import FigPackCuration
    from spyglass.spikesorting.v2.metric_curation import (
        CurationEvaluation,
        CurationEvaluationSelection,
    )

    require_figpack()
    if not isinstance(parent, CurationRef):
        raise TypeError(
            "start_review requires parent=CurationRef; resolve a key with "
            "CurationRef.from_key first."
        )
    parent.as_key()
    resolved_profile = ReviewProfileRef.resolve(profile)
    spec = resolved_profile.evaluation_spec
    # A supplied evaluation must already be populated (checked below).
    evaluation_existed = evaluation is not None
    if evaluation is None:
        # The exact selection ``parent.evaluate`` uses, so an evaluation under
        # another metric waveform recipe does not count as this one.
        selection = {
            **parent.as_key(),
            "metric_params_name": spec.metric_params_name,
            "auto_curation_rules_name": spec.auto_curation_rules_name,
        }
        if metric_waveform_params_name is not None:
            selection["metric_waveform_params_name"] = (
                metric_waveform_params_name
            )
        selection_key = CurationEvaluationSelection.insert_selection(selection)
        evaluation_existed = bool(CurationEvaluation & selection_key)
        evaluation = parent.evaluate(
            metric_params_name=spec.metric_params_name,
            auto_curation_rules_name=spec.auto_curation_rules_name,
            metric_waveform_params_name=metric_waveform_params_name,
        )
    elif (
        evaluation.curation != parent
        or evaluation.spec != spec
        or metric_waveform_params_name
        not in (None, evaluation._metric_waveform_params_name())
    ):
        raise ValueError(
            "EvaluationResult.start_review requires an evaluation over this "
            "same curation using the chosen profile's exact recipe names "
            "and the requested metric waveform recipe."
        )
    evaluation_populated = bool(
        CurationEvaluation
        & {"curation_evaluation_id": evaluation.evaluation_id}
    )
    if not evaluation_populated:
        raise LookupError(
            "start_review requires a populated CurationEvaluation."
        )

    config = _review_config(
        parent,
        resolved_profile,
        evaluation,
        upload=upload,
        ephemeral=ephemeral,
        display_options=resolved_display,
        reviewer=str(dj.config["database.user"]),
    )
    view_result = FigPackCuration.build_curation_view_result(
        parent.as_key(),
        label_options=list(resolved_profile.label_options),
        displayed_unit_properties=list(
            resolved_profile.displayed_unit_properties
        ),
        upload=upload,
        ephemeral=ephemeral,
        review_config=config,
    )
    review = FigPackReview.resume(view_result.figpack_curation_id)
    return replace(
        review,
        uri=view_result.uri,
        stages=(
            ReviewStageStatus("identity_verified", "complete"),
            ReviewStageStatus(
                "evaluation_populated",
                "reused" if evaluation_existed else "computed",
            ),
            ReviewStageStatus(
                "verification_view_ready",
                "reused" if view_result.reused else "computed",
            ),
        ),
    )


def _read_parent_units_and_labels(parent_key):
    """Read the unit namespace and labels after the caller validates identity."""
    from spyglass.spikesorting.v2.curation import CurationV2

    unit_ids = {
        int(value) for value in (CurationV2.Unit & parent_key).fetch("unit_id")
    }
    return unit_ids, _label_snapshot(CurationV2._labels_by_unit(parent_key))


def _normalize_review_edits(
    profile: ReviewProfileRef,
    labels: dict,
    merge_groups: list,
    *,
    unit_ids: set[int],
    labels_before: Mapping[int, tuple[str, ...]],
) -> tuple[
    Mapping[int, tuple[str, ...]],
    tuple[tuple[int, ...], ...],
    tuple[MergeLabelConflict, ...],
    int,
]:
    """Validate edits against fetched parent state without database access."""
    edited: dict[int, tuple[str, ...]] = {}
    valid_labels = set(profile.label_options)
    for unit_id, unit_labels in labels.items():
        uid = int(unit_id)
        values = tuple(sorted(map(str, unit_labels)))
        if len(values) != len(set(values)):
            raise ValueError(
                f"FigPack annotations for unit {uid} contain duplicate labels."
            )
        # FigPack seeds parent labels even outside the palette; allow them on
        # their original unit only.
        inherited_labels = set(labels_before.get(uid, ()))
        unknown_labels = sorted(set(values) - valid_labels - inherited_labels)
        if unknown_labels:
            raise ValueError(
                f"FigPack annotations for unit {uid} contain new labels "
                "outside the review profile palette: "
                f"{unknown_labels}."
            )
        edited[uid] = values

    normalized_groups = [
        tuple(sorted(map(int, group))) for group in merge_groups
    ]
    validate_merge_groups(normalized_groups, prefix="FigPack annotations: ")
    seen = {unit_id for group in normalized_groups for unit_id in group}
    normalized_groups.sort(key=min)
    referenced = set(edited) | seen
    unknown_units = sorted(referenced - unit_ids)
    if unknown_units:
        raise ValueError(
            "FigPack annotations reference units absent from the pinned "
            f"curation: {unknown_units}. Available units: {sorted(unit_ids)}."
        )

    if profile.label_import_mode == "replace":
        after = {uid: values for uid, values in edited.items() if values}
    else:
        after = dict(labels_before)
        for uid, values in edited.items():
            if values:
                after[uid] = values
            else:
                after.pop(uid, None)

    conflicts = []
    for merged_id, group in allocate_merged_unit_ids(
        unit_ids, normalized_groups
    ).items():
        contributor_labels = {uid: after.get(uid, ()) for uid in group}
        if len(set(contributor_labels.values())) > 1:
            conflicts.append(
                MergeLabelConflict(
                    merged_unit_id=merged_id,
                    contributor_unit_ids=tuple(group),
                    contributor_labels=contributor_labels,
                )
            )
    unit_count_after = len(unit_ids) - sum(
        len(group) - 1 for group in normalized_groups
    )
    return (
        MappingProxyType(dict(sorted(after.items()))),
        tuple(normalized_groups),
        tuple(conflicts),
        unit_count_after,
    )


def _load_review_edits(
    review: FigPackReview,
    parent_key: dict,
    *,
    expected_annotations_hash: str | None = None,
) -> tuple[
    str,
    set[int],
    Mapping[int, tuple[str, ...]],
    tuple[
        Mapping[int, tuple[str, ...]],
        tuple[tuple[int, ...], ...],
        tuple[MergeLabelConflict, ...],
        int,
    ],
]:
    """Verify the review figure and normalize its edits against the parent.

    Parameters
    ----------
    review : FigPackReview
        Review whose FigPack annotations are read.
    parent_key : dict
        Primary key of the reviewed parent curation.
    expected_annotations_hash : str, optional
        When given, raise before validating edits if the annotations no
        longer hash to this value, so a changed figure reports as changed
        rather than as whatever validation error its new edits trigger.

    Returns
    -------
    annotations_hash : str
        Hash of the loaded annotations payload.
    parent_units : set of int
        Unit ids of the parent curation.
    labels_before : Mapping[int, tuple of str]
        Parent labels before the review edits.
    normalized : tuple
        ``(labels_after, merge_groups, label_conflicts, unit_count_after)``
        from ``_normalize_review_edits``.

    Raises
    ------
    ReviewChangedSincePreviewError
        If ``expected_annotations_hash`` is given and does not match.
    """
    from spyglass.spikesorting.v2.figpack_curation import (
        FigPackCurationSelection,
        _assert_figure_identity,
        _load_annotations_json,
    )

    config_hash = (
        FigPackCurationSelection & {"figpack_curation_id": review.review_id}
    ).fetch1("figpack_params_hash")
    _assert_figure_identity(
        review.uri,
        parent_key,
        expected_config_hash=str(config_hash),
    )
    annotations = _load_annotations_json(review.uri)
    annotations_hash = annotations_payload_hash(annotations)
    if (
        expected_annotations_hash is not None
        and annotations_hash != expected_annotations_hash
    ):
        raise ReviewChangedSincePreviewError(
            "FigPack annotations changed after preview for review_id="
            f"{review.review_id}. Run preview_import() again before "
            "committing."
        )
    labels, groups = curation_annotations_to_labels_and_merges(annotations)
    parent_units, before = _read_parent_units_and_labels(parent_key)
    normalized = _normalize_review_edits(
        review.profile,
        labels,
        groups,
        unit_ids=parent_units,
        labels_before=before,
    )
    return annotations_hash, parent_units, before, normalized


def _preview_review(review: FigPackReview) -> CurationChangeSet:
    parent_row = review.parent._current_row()
    parent_key = review.parent._unchecked_key()
    annotations_hash, parent_units, before, normalized = _load_review_edits(
        review, parent_key
    )
    labels_after, groups, conflicts, count_after = normalized
    current_siblings = {
        child.curation_uuid: child for child in review.parent.children
    }
    newer = tuple(
        current_siblings[value]
        for value in sorted(current_siblings, key=str)
        if value not in set(review._started_sibling_uuids)
    )
    return CurationChangeSet(
        review=review,
        annotations_hash=annotations_hash,
        labels_before=before,
        labels_after=labels_after,
        merge_groups=groups,
        unit_count_before=len(parent_units),
        unit_count_after=count_after,
        label_conflicts=conflicts,
        newer_sibling_curations=newer,
        reviewed_parent_created_at=parent_row["created_at"],
        reviewed_parent_created_by=str(parent_row["created_by"]),
    )


def _child_labels(
    changes: CurationChangeSet,
    resolutions: Mapping[int, tuple[str, ...]],
    *,
    parent_units: set[int],
) -> dict[int, list[str]]:
    """Translate effective parent labels into the committed child namespace."""
    absorbed = {unit_id for group in changes.merge_groups for unit_id in group}
    labels = {
        unit_id: list(values)
        for unit_id, values in changes.labels_after.items()
        if unit_id not in absorbed and values
    }
    conflicts = {
        conflict.merged_unit_id: conflict
        for conflict in changes.label_conflicts
    }
    for merged_id, group in allocate_merged_unit_ids(
        parent_units, changes.merge_groups
    ).items():
        if merged_id in conflicts:
            values = tuple(resolutions[merged_id])
        else:
            values = changes.labels_after.get(group[0], ())
        if values:
            labels[merged_id] = list(values)
    return labels


def _commit_change_set(
    changes: CurationChangeSet,
    *,
    conflict_resolutions: Mapping[int, tuple[str, ...]] | None,
    confirm_no_changes: bool,
    on_commit=None,
) -> ReviewImportReceipt:
    from spyglass.spikesorting.v2.curation import CurationV2
    from spyglass.spikesorting.v2.figpack_curation import (
        FigPackCurationCommit,
    )

    parent_key = changes.review.parent.as_key()
    if CurationV2.connection.in_transaction:
        raise RuntimeError(
            "CurationChangeSet.commit must be called outside an open DataJoint "
            "transaction; curation and evaluation manage their own writes."
        )
    _, parent_units, _, normalized = _load_review_edits(
        changes.review,
        parent_key,
        expected_annotations_hash=changes.annotations_hash,
    )
    current_after, current_groups, current_conflicts, _ = normalized
    if (
        dict(current_after) != dict(changes.labels_after)
        or current_groups != changes.merge_groups
        or current_conflicts != changes.label_conflicts
    ):
        raise ReviewChangedSincePreviewError(
            "FigPack review semantics changed after preview. Preview the "
            "annotations again before committing."
        )
    no_changes = (
        dict(changes.labels_before) == dict(changes.labels_after)
        and not changes.merge_groups
    )
    if no_changes and not confirm_no_changes:
        raise ValueError(
            "This review contains no label or merge changes. Pass "
            "confirm_no_changes=True to record an explicit reviewed/no-change "
            "child."
        )

    provided = {
        lossless_int(unit_id, "conflict resolution unit_id"): tuple(
            map(str, values)
        )
        for unit_id, values in (conflict_resolutions or {}).items()
    }
    required = {conflict.merged_unit_id for conflict in changes.label_conflicts}
    if set(provided) != required:
        missing = sorted(required - set(provided))
        unexpected = sorted(set(provided) - required)
        raise UnresolvedMergeLabelConflictError(
            "Merge contributors have incompatible labels. Provide exactly one "
            "conflict_resolutions entry per predicted merged unit; "
            f"missing={missing}, unexpected={unexpected}."
        )
    valid_labels = set(changes.review.profile.label_options)
    conflicts_by_unit = {
        conflict.merged_unit_id: conflict
        for conflict in changes.label_conflicts
    }
    for unit_id, values in provided.items():
        unknown = _unknown_conflict_resolution_labels(
            values, valid_labels, conflicts_by_unit[unit_id]
        )
        if unknown:
            raise ValueError(
                f"Conflict resolution for merged unit {unit_id} contains "
                "new labels outside the review profile palette: "
                f"{unknown}."
            )

    existing_children = {
        int(value)
        for value in (
            CurationV2
            & {
                "sorting_id": changes.review.parent.sorting_id,
                "parent_curation_id": changes.review.parent.curation_id,
            }
        ).fetch("curation_id")
    }
    child_labels = _child_labels(changes, provided, parent_units=parent_units)
    child_key = CurationV2.save_manual_curation(
        {"sorting_id": changes.review.parent.sorting_id},
        parent_curation_id=changes.review.parent.curation_id,
        labels=child_labels,
        merge_groups=[list(group) for group in changes.merge_groups],
        merge_action="commit",
        curation_source="figpack",
        description=(
            "FigPack reviewed: no changes"
            if no_changes
            else "curated in FigPack review"
        ),
        reuse_existing=True,
        label_policy="replace",
        # New labels were palette-checked above; inherited ones may be custom.
        allow_custom_labels=True,
    )
    FigPackCurationCommit.record(child_key, changes.review.review_id)
    child = CurationRef.from_key(child_key)
    if on_commit is not None:
        on_commit(child)
    child_status: ReviewStageState = (
        "reused" if child.curation_id in existing_children else "computed"
    )

    # No-op for ordinary sorts; concat-backed curations materialize one
    # session-scoped downstream merge row per frozen member.
    from spyglass.spikesorting.v2.concat_member_curation import (
        ConcatMemberCurationV2,
    )

    ConcatMemberCurationV2.populate(child.as_key(), reserve_jobs=False)

    evaluation = None
    stages = [
        ReviewStageStatus("identity_verified", "complete"),
        ReviewStageStatus("edits_loaded", "complete"),
        ReviewStageStatus("child_committed", child_status),
    ]
    if changes.merge_groups:
        # Evaluate the merged units with the waveform windows the reviewer saw.
        evaluation = child.evaluate(
            metric_params_name=(
                changes.review.profile.evaluation_spec.metric_params_name
            ),
            auto_curation_rules_name=(
                changes.review.profile.evaluation_spec.auto_curation_rules_name
            ),
            metric_waveform_params_name=(
                changes.review.evaluation._metric_waveform_params_name()
            ),
        )
        stages.extend(
            (
                ReviewStageStatus("merged_analyzer_built", "complete"),
                ReviewStageStatus("evaluation_populated", "complete"),
            )
        )
    return ReviewImportReceipt(
        curation=child,
        evaluation=evaluation,
        changes=changes,
        warnings=(),
        stages=tuple(stages),
        needs_merge_verification=bool(changes.merge_groups),
    )


__all__ = [
    "CurationChangeSet",
    "FigPackReview",
    "MergeLabelConflict",
    "ReviewImportReceipt",
    "ReviewProfileRef",
    "ReviewStageStatus",
]
