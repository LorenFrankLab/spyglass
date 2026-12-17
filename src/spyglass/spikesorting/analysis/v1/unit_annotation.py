from typing import Iterable, Optional, Union

import datajoint as dj
import numpy as np
import pandas as pd

from spyglass.spikesorting.analysis.v1._unit_annotation_helpers import (
    spikes_for_requested_units,
)
from spyglass.spikesorting.analysis.v1.group import (
    _get_nwb_unit_ids,
    _ids_are_positional,
    _get_spike_obj_name,
)
from spyglass.spikesorting.spikesorting_merge import SpikeSortingOutput
from spyglass.utils import logger
from spyglass.utils.dj_mixin import SpyglassMixin

schema = dj.schema("spikesorting_unit_annotation_v1")


@schema
class UnitAnnotation(SpyglassMixin, dj.Manual):
    definition = """
    -> SpikeSortingOutput.proj(spikesorting_merge_id='merge_id')
    unit_id: int
    """

    class Annotation(SpyglassMixin, dj.Part):
        definition = """
        -> master
        annotation: varchar(128) # the kind of annotation (e.g. a table name, "cell_type", "firing_rate", etc.)
        ---
        label = NULL: varchar(128) # text labels from analysis
        quantification = NULL: float # quantification label from analysis
        """

        def fetch_unit_spikes(self, return_unit_ids=False):
            """Fetch the spike times for a restricted set of units

            Parameters
            ----------
            return_unit_ids : bool, optional
                whether to return unit ids with spike times, by default False

            Returns
            -------
            list of np.ndarray
                list of spike times for each unit in the group,
                if return_unit_ids is False
            tuple of list of np.ndarray, list of str
                list of spike times for each unit in the group and the unit ids,
                if return_unit_ids is True
            """
            return (UnitAnnotation & self).fetch_unit_spikes(return_unit_ids)

    def add_annotation(self, key, **kwargs):
        """Add an annotation to a unit. Creates the unit if it does not exist.

        Parameters
        ----------
        key : dict
            dictionary with key for Annotation. ``unit_id`` is the NWB
            units-table id, as ``CurationV1`` numbers units.

        Raises
        ------
        ValueError
            if unit_id is not a unit id of the sorting
        """
        # validate new units
        unit_key = {
            k: v
            for k, v in key.items()
            if k in ["spikesorting_merge_id", "unit_id"]
        }
        if not self & unit_key:
            _ss_query = SpikeSortingOutput & {
                "merge_id": key["spikesorting_merge_id"]
            }
            nwb_file = _ss_query.fetch_nwb()[0]
            nwb_field_name = _get_spike_obj_name(nwb_file)
            nwb_unit_ids = _get_nwb_unit_ids(nwb_file, nwb_field_name)
            _ss_query.close_nwb()
            if int(key["unit_id"]) not in nwb_unit_ids and not self._test_mode:
                raise ValueError(
                    f"unit_id {key['unit_id']} is not a unit id of "
                    f"{key['spikesorting_merge_id']} (valid ids: "
                    f"{nwb_unit_ids})."
                )
            self.insert1(unit_key)
        # add annotation
        self.Annotation().insert1(key, **kwargs)

    @classmethod
    def audit_positional_unit_ids(
        cls, merge_ids: Optional[Iterable] = None
    ) -> pd.DataFrame:
        """List annotated merges whose NWB unit ids are not ``0..n-1``.

        Before #1716, ``unit_id`` was a position in the NWB units table. On
        these merges a position names a different unit, so annotations made
        before upgrading need :meth:`migrate_positional_unit_ids`. Rows made
        since are listed too: the stored ids cannot show which they are.
        Read-only; reads one NWB file per merge.

        Parameters
        ----------
        merge_ids : iterable, optional
            Audit only these merge ids. By default every annotated merge.

        Returns
        -------
        pandas.DataFrame
            Columns are ``spikesorting_merge_id``, ``n_units``,
            ``true_unit_ids``, and ``stored_unit_ids``.
        """
        annotated = cls()
        if merge_ids is not None:
            annotated &= [
                {"spikesorting_merge_id": merge_id} for merge_id in merge_ids
            ]
        stored_by_merge: dict = {}
        for merge_id, unit_id in zip(
            *annotated.fetch("spikesorting_merge_id", "unit_id")
        ):
            stored_by_merge.setdefault(merge_id, []).append(int(unit_id))
        rows = []
        for merge_id in sorted(stored_by_merge, key=str):
            merge_query = SpikeSortingOutput & {"merge_id": merge_id}
            nwb_file = merge_query.fetch_nwb()[0]
            name = _get_spike_obj_name(nwb_file, allow_empty=True)
            true_ids = _get_nwb_unit_ids(nwb_file, name) if name else []
            merge_query.close_nwb()
            if _ids_are_positional(true_ids):
                continue
            rows.append(
                {
                    "spikesorting_merge_id": merge_id,
                    "n_units": len(true_ids),
                    "true_unit_ids": true_ids,
                    "stored_unit_ids": sorted(stored_by_merge[merge_id]),
                }
            )
        return pd.DataFrame(
            rows,
            columns=[
                "spikesorting_merge_id",
                "n_units",
                "true_unit_ids",
                "stored_unit_ids",
            ],
        )

    @classmethod
    def migrate_positional_unit_ids(
        cls, merge_ids: Iterable, *, dry_run: bool = True
    ) -> dict:
        """Remap these merges' annotation ids from positions to NWB unit ids.

        Run once per merge, on annotations made before #1716: each stored id
        is read as a position, so a second run shifts the ids again. The plan
        is validated before any write, and the rewrite is one transaction.

        Parameters
        ----------
        merge_ids : iterable
            The merges to remap, from :meth:`audit_positional_unit_ids`.
        dry_run : bool, default True
            Return the mapping without modifying rows.

        Returns
        -------
        dict
            ``{merge_id: {old_unit_id: new_unit_id}}`` for changed ids.

        Raises
        ------
        ValueError
            If a stored id is not a position in its NWB units table. The
            error names every such merge, and no rows are changed.
        """
        audit = cls.audit_positional_unit_ids(merge_ids=merge_ids)
        plan, invalid_by_merge = {}, {}
        for row in audit.itertuples(index=False):
            true_ids = row.true_unit_ids
            invalid = [
                unit_id
                for unit_id in row.stored_unit_ids
                if not 0 <= unit_id < len(true_ids)
            ]
            if invalid:
                invalid_by_merge[row.spikesorting_merge_id] = invalid
                continue
            plan[row.spikesorting_merge_id] = {
                unit_id: true_ids[unit_id]
                for unit_id in row.stored_unit_ids
                if true_ids[unit_id] != unit_id
            }

        if invalid_by_merge:
            raise ValueError(
                "UnitAnnotation ids are not positions, so these merges may "
                f"already use NWB unit ids: {invalid_by_merge}. Leave them "
                "out of merge_ids, or correct them by hand."
            )
        if dry_run:
            return plan

        def _remap(row, mapping):
            return {
                **row,
                "unit_id": mapping.get(row["unit_id"], row["unit_id"]),
            }

        with cls._safe_context():
            for merge_id, mapping in plan.items():
                restriction = {"spikesorting_merge_id": merge_id}
                masters = (cls & restriction).fetch(as_dict=True)
                annotations = (cls.Annotation & restriction).fetch(as_dict=True)
                (cls.Annotation & restriction).delete_quick()
                (cls & restriction).delete_quick()
                cls.insert([_remap(row, mapping) for row in masters])
                cls.Annotation.insert(
                    [_remap(row, mapping) for row in annotations]
                )
        return plan

    def fetch_unit_spikes(
        self, return_unit_ids=False
    ) -> Union[list[np.ndarray], Optional[list[dict]]]:
        """Fetch the spike times for a restricted set of units

        Parameters
        ----------
        return_unit_ids : bool, optional
            whether to return unit ids with spike times, by default False

        Returns
        -------
        list of np.ndarray
            list of spike times for each unit in the group,
            if return_unit_ids is False
        tuple of list of np.ndarray, list of str
            list of spike times for each unit in the group and the unit ids,
            if return_unit_ids is True

        Raises
        ------
        ValueError
            If an annotated unit_id is not a unit id of its sorting.
        """
        if len(self) == len(UnitAnnotation()):
            logger.warning(
                "fetching all unit spikes if this is unintended, please call as"
                + ": (UnitAnnotation & key).fetch_unit_spikes()"
            )
        # get the set of nwb files to load
        merge_keys = [
            {"merge_id": merge_id}
            for merge_id in list(set(self.fetch("spikesorting_merge_id")))
        ]
        nwb_file_list, merge_ids = (SpikeSortingOutput & merge_keys).fetch_nwb(
            return_merge_ids=True
        )

        annotation_rows = self.fetch(
            "spikesorting_merge_id", "unit_id", as_dict=True
        )
        include_by_merge: dict = {}
        for row in annotation_rows:
            include_by_merge.setdefault(
                row["spikesorting_merge_id"], []
            ).append(int(row["unit_id"]))

        spikes = []
        unit_ids = []
        for nwb_file, merge_id in zip(nwb_file_list, merge_ids):
            nwb_field_name = _get_spike_obj_name(nwb_file)
            nwb_unit_ids = _get_nwb_unit_ids(nwb_file, nwb_field_name)
            # Key by NWB unit id; ids may be sparse.
            unit_id_to_spike_times = dict(
                zip(
                    nwb_unit_ids,
                    nwb_file[nwb_field_name]["spike_times"].to_list(),
                )
            )
            include_unit = sorted(set(include_by_merge.get(merge_id, [])))
            spikes.extend(
                spikes_for_requested_units(
                    unit_id_to_spike_times, include_unit, merge_id
                )
            )
            unit_ids.extend(
                {"spikesorting_merge_id": merge_id, "unit_id": unit_id}
                for unit_id in include_unit
            )

        if return_unit_ids:
            return spikes, unit_ids
        return spikes
