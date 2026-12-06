"""Shared scaffolding for the UnitAnnotation unit-id contract tests.

An isolated table carrying the production ``UnitAnnotation`` methods, a
throwaway migration-marker table, and a ``SpikeSortingOutput`` stand-in that
serves synthetic NWB payloads.
"""

import datajoint as dj


class FakeSpikeSortingOutput:
    """Minimal merge relation that returns synthetic NWB fetch payloads."""

    def __init__(self, payloads, merge_id=None):
        self.payloads = payloads
        self.merge_id = merge_id

    def __and__(self, restriction):
        if isinstance(restriction, list):
            return type(self)(
                self.payloads, [key["merge_id"] for key in restriction]
            )
        return type(self)(self.payloads, restriction["merge_id"])

    def _merge_ids(self):
        return (
            self.merge_id
            if isinstance(self.merge_id, list)
            else [self.merge_id]
        )

    def fetch(self, attribute):
        assert attribute == "source"
        return ["CurationV1"] * len(self._merge_ids())

    def fetch_nwb(self, *, return_merge_ids=False):
        merge_ids = self._merge_ids()
        payloads = [self.payloads[merge_id] for merge_id in merge_ids]
        return (payloads, merge_ids) if return_merge_ids else payloads

    def close_nwb(self, restriction=None):
        """No-op: the payloads are in memory, so no file is held."""


def make_annotation_tables(dj_conn, schema_name):
    """Create an isolated annotation table using the production methods.

    Parameters
    ----------
    dj_conn : datajoint.Connection
        Connection the throwaway schema is declared on.
    schema_name : str
        Name of the throwaway schema. Callers pass distinct names so two
        suites can run in one pytest session.

    Returns
    -------
    tuple
        ``(table, schema)``. ``table`` is the annotation table, bound to the
        production ``add_annotation``, ``fetch_unit_spikes``,
        ``audit_positional_unit_ids`` and ``migrate_positional_unit_ids``, with
        ``_migration_marker_table`` returning the test marker table.
        ``schema`` is handed to :func:`drop_annotation_tables` on teardown.
    """
    from spyglass.spikesorting.analysis.v1.unit_annotation import (
        UnitAnnotation,
    )
    from spyglass.utils import SpyglassMixin

    class MigrationUnitAnnotation(SpyglassMixin, dj.Manual):
        definition = """
        spikesorting_merge_id: uuid
        unit_id: int
        """

        class Annotation(SpyglassMixin, dj.Part):
            definition = """
            -> master
            annotation: varchar(128)
            ---
            label = NULL: varchar(128)
            quantification = NULL: float
            """

        add_annotation = UnitAnnotation.add_annotation
        fetch_unit_spikes = UnitAnnotation.fetch_unit_spikes

        @classmethod
        def _migration_marker_table(cls):
            return cls._positional_id_migration_table

        audit_positional_unit_ids = classmethod(
            UnitAnnotation.audit_positional_unit_ids.__func__
        )
        migrate_positional_unit_ids = classmethod(
            UnitAnnotation.migrate_positional_unit_ids.__func__
        )

    class MigrationMarker(SpyglassMixin, dj.Manual):
        definition = """
        spikesorting_merge_id: uuid
        ---
        migration_version: int unsigned
        migrated_at=CURRENT_TIMESTAMP: timestamp
        """

    context = {
        "MigrationUnitAnnotation": MigrationUnitAnnotation,
        "MigrationMarker": MigrationMarker,
    }
    schema = dj.Schema(schema_name, context=context, connection=dj_conn)
    schema(MigrationUnitAnnotation)
    schema(MigrationMarker)
    MigrationUnitAnnotation._positional_id_migration_table = MigrationMarker

    return MigrationUnitAnnotation, schema


def drop_annotation_tables(schema):
    """Drop a schema built by :func:`make_annotation_tables`, quietly."""
    previous_level = dj.logger.level
    dj.logger.setLevel("ERROR")
    schema.drop(force=True)
    dj.logger.setLevel(previous_level)


def clear_annotation_tables(table):
    """Delete every row of an annotation table, its part and its marker."""
    table._positional_id_migration_table.delete_quick()
    table.Annotation.delete_quick()
    table.delete_quick()


def stored_unit_ids(table, merge_id):
    """Return the stored unit ids of one merge, sorted."""
    return sorted(
        int(unit_id)
        for unit_id in (table & {"spikesorting_merge_id": merge_id}).fetch(
            "unit_id"
        )
    )
