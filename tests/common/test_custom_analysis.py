"""Tests for custom AnalysisNwbfile factory pattern (Issue #1434).

1. Table Declaration - SpyglassAnalysis enforcement
2. File Operations - create, add, add_nwb_object, add_units
3. Cleanup and Orphan Detection - AnalysisRegistry functionality
4. Integration Tests - fetch_nwb with custom tables and object_id fields

Test Coverage for fetch_nwb Refactoring:
- Custom AnalysisNwbfile table path resolution (via AnalysisRegistry)
- Object ID field automatic retrieval in fetch_nwb()
- fetch1_dataframe() integration with custom tables
"""

import random
from pathlib import Path

import datajoint as dj
import numpy as np
import pandas as pd
import pytest

# Mark all tests in this module to run after other tests
pytestmark = pytest.mark.order("last")


# ================================ FIXTURES ===================================
# Common fixtures are now in conftest.py


@pytest.fixture(scope="module")
def custom_analysis_tables(custom_config, dj_conn, common_nwbfile):
    """Create and return custom AnalysisNwbfile table with downstream table.

    This fixture extends the base custom_analysis_table fixture from conftest.py
    by adding a CustomDownstream table for testing FK relationships.
    """
    from spyglass.utils.dj_mixin import SpyglassAnalysis

    prefix = custom_config
    schema = dj.schema(f"{prefix}_nwbfile")

    # Make Nwbfile available in the schema context for foreign key resolution
    Nwbfile = common_nwbfile.Nwbfile  # noqa F401
    _ = common_nwbfile.AnalysisRegistry().unblock_new_inserts()

    @schema
    class AnalysisNwbfile(SpyglassAnalysis, dj.Manual):
        definition = """This definition is managed by SpyglassAnalysis"""

    @schema
    class CustomDownstream(dj.Manual):
        definition = """
        id: int auto_increment
        -> AnalysisNwbfile
        this_object_id: varchar(40)  # Object ID for NWB object retrieval
        """

        def insert_by_name(self, fname, object_id="SomeStr"):
            super().insert1(
                dict(analysis_file_name=fname, this_object_id=object_id)
            )

    yield AnalysisNwbfile(), CustomDownstream()


@pytest.fixture(scope="module")
def temp_analysis_file(mini_copy_name, custom_analysis_table, teardown):
    """Create a temporary analysis file for testing."""
    # Create the file
    analysis_file_name = custom_analysis_table.create(mini_copy_name)

    yield analysis_file_name

    # Cleanup
    if teardown:
        file_path = custom_analysis_table.get_abs_path(analysis_file_name)
        if Path(file_path).exists():
            Path(file_path).unlink()


# ========================= 1. TABLE DECLARATION TESTS =========================


class TestTableDeclaration:
    """Test table declaration and SpyglassAnalysis enforcement."""

    def test_custom_table_created(self, custom_analysis_table):
        """Test that custom AnalysisNwbfile table can be created."""
        assert custom_analysis_table is not None
        assert hasattr(custom_analysis_table, "create")
        assert hasattr(custom_analysis_table, "add")

    def test_schema_naming_convention(
        self, custom_analysis_table, custom_prefix
    ):
        """Test that schema follows {prefix}_nwbfile naming convention."""
        schema_name = custom_analysis_table.database
        assert schema_name == f"{custom_prefix}_nwbfile"

    def test_table_name_convention(self, custom_analysis_table):
        """Test that table name is 'AnalysisNwbfile'."""
        table_name = custom_analysis_table.table_name
        assert table_name == "analysis_nwbfile"

    def test_definition_enforcement(
        self, custom_analysis_table, master_analysis_table
    ):
        """Test that custom table has enforced definition matching master."""
        # Both tables should have the same primary keys
        custom_pks = set(custom_analysis_table.primary_key)
        master_pks = set(master_analysis_table.primary_key)
        assert custom_pks == master_pks

        # Both should have analysis_file_name as primary key
        assert "analysis_file_name" in custom_analysis_table.primary_key

        # Both should have analysis_file_abs_path attribute
        attrs = custom_analysis_table.heading.attributes
        assert "analysis_file_abs_path" in attrs

    def test_registry_insertion(self, custom_analysis_table, analysis_registry):
        """Test that table is registered in AnalysisRegistry."""
        full_name = custom_analysis_table.full_table_name
        registered = analysis_registry & {"full_table_name": full_name}
        assert len(registered) > 0, "Table not found in AnalysisRegistry"

    def test_invalid_schema_name_rejected(self, custom_config, dj_conn):
        """Test that invalid schema names are rejected."""
        from spyglass.utils.dj_mixin import SpyglassAnalysis

        # Try to create with wrong schema name
        bad_schema = dj.schema("bad_schema")

        with pytest.raises(
            ValueError, match=".*does not match.*|Analysis requires.*"
        ):

            @bad_schema
            class AnalysisNwbfile(SpyglassAnalysis, dj.Manual):
                definition = (
                    """This definition is managed by SpyglassAnalysis"""
                )

            _ = AnalysisNwbfile()

    def test_wrong_prefix_rejected(self, dj_conn):
        """Test that schema with wrong prefix is rejected."""
        from spyglass.utils.dj_mixin import SpyglassAnalysis

        wrong_schema = dj.schema("wrongprefix_nwbfile")

        with pytest.raises(ValueError, match="Schema prefix.*"):

            @wrong_schema
            class AnalysisNwbfile(SpyglassAnalysis, dj.Manual):
                definition = (
                    """This definition is managed by SpyglassAnalysis"""
                )

            _ = AnalysisNwbfile()


# ========================= 2. FILE OPERATIONS TESTS =========================


class TestFileOperations:
    """Test file operations: create, add, helper methods."""

    def test_create_analysis_file(self, custom_analysis_table, mini_copy_name):
        """Test creating an analysis file."""
        analysis_file_name = custom_analysis_table.create(mini_copy_name)

        assert analysis_file_name is not None
        assert analysis_file_name.endswith(".nwb")
        assert mini_copy_name.split(".")[0] in analysis_file_name

        # Verify file exists on disk
        file_path = custom_analysis_table.get_abs_path(analysis_file_name)
        assert Path(file_path).exists()

        # Cleanup
        Path(file_path).unlink()

    def test_get_abs_path(self, temp_analysis_file, custom_analysis_table):
        """Test getting absolute path for analysis file."""
        abs_path = custom_analysis_table.get_abs_path(temp_analysis_file)

        assert abs_path is not None
        assert Path(abs_path).exists()
        assert abs_path.endswith(".nwb")

    def test_add_to_database(
        self,
        mini_copy_name,
        temp_analysis_file,
        custom_analysis_table,
        teardown,
    ):
        """Test adding analysis file to database."""
        # Add to database
        custom_analysis_table.add(mini_copy_name, temp_analysis_file)

        # Verify entry exists
        entry = custom_analysis_table & {
            "analysis_file_name": temp_analysis_file
        }
        assert len(entry) == 1

        # Cleanup
        if teardown:
            entry.delete_quick()

    def test_add_nwb_object_dataframe(
        self, mini_copy_name, custom_analysis_table
    ):
        """Test adding DataFrame to analysis file using add_nwb_object."""
        # Create file
        analysis_file_name = custom_analysis_table.create(mini_copy_name)
        analysis_dict = dict(analysis_file_name=analysis_file_name)

        # Create test DataFrame
        test_df = pd.DataFrame(
            {"time": [1.0, 2.0, 3.0], "value": [0.1, 0.2, 0.3]}
        )

        # Add DataFrame to file BEFORE registering
        object_id = custom_analysis_table.add_nwb_object(
            analysis_file_name, test_df, table_name="test_data"
        )

        assert object_id is not None
        assert isinstance(object_id, str)

        # Now register the file
        custom_analysis_table.add(mini_copy_name, analysis_file_name)

        # Verify entry exists
        entry = custom_analysis_table & analysis_dict
        assert len(entry) == 1

    def test_add_nwb_object_array(self, mini_copy_name, custom_analysis_table):
        """Test adding numpy array to analysis file."""
        analysis_file_name = custom_analysis_table.create(mini_copy_name)

        # Create test array
        test_array = np.array([1, 2, 3, 4, 5])

        # Add array BEFORE registration
        object_id = custom_analysis_table.add_nwb_object(
            analysis_file_name, test_array, table_name="test_array"
        )

        assert object_id is not None

        # Register the file
        custom_analysis_table.add(mini_copy_name, analysis_file_name)

    def test_file_path_conflicts(
        self,
        mini_copy_name,
        custom_analysis_table,
        master_analysis_table,
        base_dir,
        teardown,
    ):
        """Test handling of file path conflicts across tables.

        When two tables try to use the same filename, files should be
        disambiguated by random suffixes. The __get_new_file_name method
        checks both the table and filesystem to ensure uniqueness.
        """
        fname = mini_copy_name
        cust_tbl = custom_analysis_table
        mast_tbl = master_analysis_table

        # Access the private method using name mangling
        # In Python, __method becomes _ClassName__method
        def get_new_file(tbl, name):
            return tbl._AnalysisMixin__get_new_file_name(name)

        # Test 1: Same seed generates different file bc file now exists
        random.seed(42)
        cust_file = get_new_file(cust_tbl, fname)

        random.seed(42)
        mast_file = get_new_file(mast_tbl, fname)

        assert cust_file != mast_file, "Same seed should not match"

        # Test 2: Grabbing a file name means it exists on disk as empty file
        file_dir = base_dir / "analysis" / fname.split("_")[0]
        file_dir.mkdir(parents=True, exist_ok=True)
        file_path = file_dir / cust_file

        assert file_path.exists(), "File created when got file name"

        if file_path.exists():
            file_path.unlink()

    def test_copy_analysis_file(
        self, mini_copy_name, custom_analysis_table, teardown
    ):
        """Test copying an existing analysis file."""
        # Create and register original file
        original_file = custom_analysis_table.create(mini_copy_name)
        custom_analysis_table.add(mini_copy_name, original_file)

        # Copy the file
        copied_file = custom_analysis_table.copy(original_file)

        assert copied_file is not None
        assert copied_file != original_file
        assert copied_file.endswith(".nwb")

        # Verify copy exists on disk
        copy_path = custom_analysis_table.get_abs_path(copied_file)
        assert Path(copy_path).exists()

        # Note: copied file is NOT automatically registered
        query = custom_analysis_table & {"analysis_file_name": copied_file}
        assert len(query) == 0

        if teardown:
            (
                custom_analysis_table & {"analysis_file_name": original_file}
            ).delete_quick()
            copy_path = custom_analysis_table.get_abs_path(copied_file)
            if Path(copy_path).exists():
                Path(copy_path).unlink()


# ==================== 4. CLEANUP AND ORPHAN DETECTION TESTS ===================


class TestCleanupAndRegistry:
    """Test cleanup and orphan detection via AnalysisRegistry."""

    def test_registry_get_class(self, analysis_registry, custom_analysis_table):
        """Test AnalysisRegistry.get_class() retrieves table class."""
        full_name = custom_analysis_table.full_table_name

        # Get class from registry
        retrieved_class = analysis_registry.get_class(full_name)

        assert retrieved_class is not None
        assert hasattr(retrieved_class, "create")
        assert hasattr(retrieved_class, "add")

    def test_registry_lists_all_tables(
        self, analysis_registry, custom_analysis_table, master_analysis_table
    ):
        """Test that AnalysisRegistry tracks all analysis tables."""
        registered_tables = analysis_registry.fetch("full_table_name")

        custom_name = custom_analysis_table.full_table_name
        assert custom_name in registered_tables, "Custom table not in registry"

    def test_registry_skips_unreachable_table(self, analysis_registry):
        """A registry entry whose table cannot be resolved is skipped.

        The registry outlives the table it names: a schema can be created
        without its analysis table, and a schema can be invisible to the
        account doing the lookup. Neither may break callers that iterate
        every registered table, such as check_all_files.
        """
        from spyglass.common.common_nwbfile import AnalysisRegistry

        unreachable = "`unreachableprefix_nwbfile`.`analysis_nwbfile`"
        analysis_registry.insert1(unreachable)
        AnalysisRegistry.clear_cache()

        try:
            assert analysis_registry.get_class(unreachable) is None

            resolved = [
                t.full_table_name for t in analysis_registry.all_classes
            ]
            assert unreachable not in resolved
        finally:
            (
                analysis_registry & {"full_table_name": unreachable}
            ).delete_quick()
            AnalysisRegistry.clear_cache()

    def test_block_inserts_skips_unreachable_table(
        self, analysis_registry, custom_analysis_table
    ):
        """An unreachable registry entry does not stop insert blocking.

        CREATE TRIGGER on an undeclared table errors, which would take the
        whole cleanup with it.
        """
        from spyglass.common.common_nwbfile import AnalysisRegistry

        unreachable = "`unreachableprefix_nwbfile`.`analysis_nwbfile`"
        analysis_registry.insert1(unreachable)
        AnalysisRegistry.clear_cache()

        try:
            analysis_registry.block_new_inserts()
            blocked = analysis_registry._block_exists(
                custom_analysis_table.full_table_name
            )
            assert blocked, "reachable table was not blocked"
            assert not analysis_registry._block_exists(unreachable)
        finally:
            analysis_registry.unblock_new_inserts()
            (
                analysis_registry & {"full_table_name": unreachable}
            ).delete_quick()
            AnalysisRegistry.clear_cache()

    def test_strict_classes_refuse_an_unresolved_entry(
        self, analysis_registry, custom_analysis_table
    ):
        """Strict resolution raises where the lenient property skips.

        An unresolved entry tracks no files, so cleanup would read its files
        as untracked. The failed lookup also stays out of the class cache,
        which would otherwise outlive the condition that caused it.
        """
        from spyglass.common.common_nwbfile import AnalysisRegistry

        unresolved = "`unresolvedpre_nwbfile`.`analysis_nwbfile`"
        analysis_registry.insert1(unresolved)
        AnalysisRegistry.clear_cache()

        try:
            with pytest.raises(RuntimeError, match="cannot be resolved"):
                analysis_registry.all_classes_strict()

            lenient = [t.full_table_name for t in analysis_registry.all_classes]
            assert unresolved not in lenient

            assert analysis_registry._get_tbl_from_name(unresolved) is None
            assert unresolved not in AnalysisRegistry._class_cache
        finally:
            (analysis_registry & {"full_table_name": unresolved}).delete_quick()
            AnalysisRegistry.clear_cache()

        resolved = [
            t.full_table_name for t in analysis_registry.all_classes_strict()
        ]
        assert custom_analysis_table.full_table_name in resolved

    def test_hyphenated_prefix_is_supported(
        self, analysis_registry, dj_conn, common, teardown
    ):
        """A prefix carrying a hyphen resolves, and blocks and unblocks.

        MySQL reads an unquoted `a-b.c` as arithmetic, so the trigger DDL is
        where such a prefix fails rather than at lookup.
        """
        from spyglass.utils.dj_mixin import SpyglassAnalysis

        Nwbfile = common.common_nwbfile.Nwbfile  # noqa: F841
        full_name = "`hyph-test_nwbfile`.`analysis_nwbfile`"
        # Another test may not have set it, so this does not assume a value
        original = dj.config["custom"].get("database.prefix")
        dj.config["custom"]["database.prefix"] = "hyph-test"
        schema = dj.schema("hyph-test_nwbfile")

        try:

            @schema
            class AnalysisNwbfile(SpyglassAnalysis, dj.Manual):
                definition = (
                    """This definition is managed by SpyglassAnalysis"""
                )

            assert AnalysisNwbfile.full_table_name == full_name

            # DataJoint skips declaration when the table already exists, and
            # with it the registration, so a reused container would otherwise
            # find no entry. insert1 returns the existing row unchanged.
            analysis_registry.insert1(full_name)
            assert analysis_registry.get_class(full_name) is not None

            analysis_registry.block_new_inserts()
            assert analysis_registry._block_exists(full_name)
            analysis_registry.unblock_new_inserts()
            assert not analysis_registry._block_exists(full_name)
        finally:
            if original is None:
                dj.config["custom"].pop("database.prefix", None)
            else:
                dj.config["custom"]["database.prefix"] = original
            if teardown:  # the row and the table retire together
                (
                    analysis_registry & {"full_table_name": full_name}
                ).delete_quick()
                schema.drop(force=True)

    @pytest.mark.slow
    def test_orphan_detection_across_tables(
        self,
        analysis_registry,
        custom_analysis_tables,
        mini_copy_name,
        base_dir,
        teardown,
        common,
        mock_create,
        monkeypatch,
        request,
    ):
        """Test orphan detection across all registered tables.

        Case 1: File is created, but not added to analysis table (null).
        Case 2: File is created and added, but no downstream fk-ref (orphan).
        Case 3: File is created, added, and has downstream fk-ref (valid).
        Case 4: Valid file is copied to master table without downstream fk-ref
               (export master-orphan, but custom valid).

        This test verifies that the cleanup system can identify orphaned files
        even when they're tracked in different AnalysisNwbfile tables.

        Case 4 is relevant for ExportSelection.File usecase
        """

        master_table = common.common_nwbfile.AnalysisNwbfile()
        custom_table, downstream = custom_analysis_tables
        created_paths = {}

        def _cleanup_created_files():
            if not teardown:
                return
            for path in created_paths.values():
                if path.exists():
                    path.unlink()

        request.addfinalizer(_cleanup_created_files)

        # Use mock_create fixture for fast file creation
        mock_create(custom_table)

        # Case 1: Create null file
        null_file = custom_table.create(mini_copy_name)
        null_fp = custom_table.get_abs_path(null_file)

        # Case 2: Create orphan file
        orph_file = custom_table.create(mini_copy_name)
        orph_fp = custom_table.get_abs_path(orph_file)
        custom_table.add(mini_copy_name, orph_file)

        # Case 3: Create valid file with downstream reference
        valid_file = custom_table.create(mini_copy_name)
        valid_fp = custom_table.get_abs_path(valid_file)
        custom_table.add(mini_copy_name, valid_file)
        downstream.insert_by_name(valid_file)

        # Case 4: Create valid file, copy to master table without downstream
        export_file = custom_table.create(mini_copy_name)
        export_fp = custom_table.get_abs_path(export_file)
        custom_table.add(mini_copy_name, export_file)
        downstream.insert_by_name(export_file)
        custom_table._copy_to_common(export_file)

        created_paths = {
            "null": Path(null_fp).resolve(),
            "orphan": Path(orph_fp).resolve(),
            "valid": Path(valid_fp).resolve(),
            "export": Path(export_fp).resolve(),
        }

        # This integration test exercises cleanup against the database rows
        # above, not the filesystem walk itself (covered in test_nwbfile.py).
        # Restrict discovery to files owned by this test so a concurrent pytest
        # session sharing the analysis directory cannot have its unregistered
        # files mistaken for this session's cleanup candidates.
        discovered_paths = tuple(sorted(created_paths.values()))

        # cleanup() discovers files via CleanupPlan.walk_analysis_files; patch
        # that static method (signature: analysis_dir, logger) so discovery is
        # restricted to this test's own files.
        def _walk_created_analysis_files(analysis_dir, logger):
            yield from discovered_paths

        monkeypatch.setattr(
            common.common_nwbfile.CleanupPlan,
            "walk_analysis_files",
            staticmethod(_walk_created_analysis_files),
        )

        expected_deleted_paths = {
            created_paths["null"],
            created_paths["orphan"],
        }

        def _relative_paths(paths):
            return [
                (
                    str(path.relative_to(base_dir))
                    if path.is_relative_to(base_dir)
                    else str(path)
                )
                for path in sorted(paths)
            ]

        before_cleanup = {
            path for path in created_paths.values() if path.exists()
        }
        missing_before_cleanup = set(created_paths.values()) - before_cleanup
        assert not missing_before_cleanup, (
            "AnalysisNwbfile.cleanup test setup did not create expected files: "
            f"{_relative_paths(missing_before_cleanup)}"
        )

        def _snapshot():
            """Files, contents, rows, and externals, across BOTH tables.

            Snapshotting only the common table would miss exactly the rows
            cleanup touches first -- the custom table's -- so a regression
            there would go unnoticed.
            """
            files = {
                path: path.read_bytes()
                for path in created_paths.values()
                if path.exists()
            }
            rows = {
                "common": set(master_table.fetch("analysis_file_name")),
                "custom": set(custom_table.fetch("analysis_file_name")),
            }
            externals = {
                "common": {
                    str(fp[1])
                    for fp in master_table._ext_tbl.fetch_external_paths()
                },
                "custom": {
                    str(fp[1])
                    for fp in custom_table._ext_tbl.fetch_external_paths()
                },
            }
            return files, rows, externals

        # Snapshot BEFORE the dry run and compare immediately after. An
        # after-only snapshot cannot distinguish a correct dry run from one
        # that deleted everything before the destructive call ran.
        before_dry_run = _snapshot()

        # min_file_age_hours=0 on BOTH calls: these files were created
        # seconds ago, so the 24-hour default would defer them and the dry
        # run would preview a different, empty candidate set from the
        # destructive run that follows.
        immediate_cleanup = dict(min_file_age_hours=0)

        master_table.cleanup(dry_run=True, **immediate_cleanup)

        after_dry_run = _snapshot()
        assert (
            after_dry_run[0] == before_dry_run[0]
        ), "dry_run=True changed analysis files on disk"
        assert (
            after_dry_run[1] == before_dry_run[1]
        ), "dry_run=True changed analysis rows in common or custom table"
        assert (
            after_dry_run[2] == before_dry_run[2]
        ), "dry_run=True changed external table entries"

        master_table.cleanup(**immediate_cleanup)

        after_cleanup = {
            path for path in created_paths.values() if path.exists()
        }
        deleted_paths = before_cleanup - after_cleanup
        missing_deleted_paths = expected_deleted_paths - deleted_paths
        unexpected_deleted_paths = deleted_paths - expected_deleted_paths
        assert not unexpected_deleted_paths, (
            "AnalysisNwbfile.cleanup deleted .nwb files not created as "
            "expected cleanup targets by this test: "
            f"{_relative_paths(unexpected_deleted_paths)}"
        )
        assert not missing_deleted_paths, (
            "AnalysisNwbfile.cleanup did not delete expected cleanup targets: "
            f"{_relative_paths(missing_deleted_paths)}"
        )

        assert not Path(null_fp).exists(), "Null file should be deleted"

        has_orph = custom_table.file_like(orph_file)
        assert not bool(has_orph), "Orphan should be detected"
        assert not Path(orph_fp).exists(), "Orphan file should be deleted"
        assert Path(valid_fp).exists(), "Valid file should remain"
        assert Path(export_fp).exists(), "Exported valid file should remain"

    def test_registry_entry_has_metadata(
        self, analysis_registry, custom_analysis_table
    ):
        """Test that registry entries include metadata."""
        full_name = custom_analysis_table.full_table_name
        entry = (analysis_registry & {"full_table_name": full_name}).fetch1()

        assert "created_at" in entry
        assert "created_by" in entry
        assert entry["created_by"] is not None

    def test_get_externals(
        self, analysis_registry, custom_analysis_table, master_analysis_table
    ):
        """Test AnalysisRegistry.get_externals() returns ExternalTable objects.

        Verifies that get_externals() can:
        1. Discover all registered analysis schemas
        2. Create ExternalTable objects for each schema
        3. Return valid ExternalTable instances with correct database names
        """
        # Get external tables for all registered schemas
        externals = analysis_registry.get_externals()

        # Should return a list
        assert isinstance(externals, list)

        # Should have at least one external (for custom table schema)
        assert len(externals) > 0

        # Each item should be an ExternalTable instance
        for ext in externals:
            assert isinstance(ext, dj.external.ExternalTable)
            # Should have a database attribute
            assert hasattr(ext, "database")
            # Database should end with _nwbfile
            assert ext.database.endswith("_nwbfile")

        # Get database names from externals
        external_dbs = {ext.database for ext in externals}

        # Extract database from custom table
        custom_db = custom_analysis_table.database

        # Custom table's database should have an external
        assert custom_db in external_dbs


# ========================== INTEGRATION TESTS ================================


@pytest.mark.integration
class TestIntegration:
    """Integration tests combining multiple features."""

    def test_full_workflow(
        self, mini_copy_name, custom_analysis_table, analysis_registry, teardown
    ):
        """Test complete workflow: create -> populate -> register -> fetch."""
        # 1. Create file
        analysis_file_name = custom_analysis_table.create(mini_copy_name)
        assert Path(
            custom_analysis_table.get_abs_path(analysis_file_name)
        ).exists()

        # 2. Populate with data
        test_data = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
        obj_id = custom_analysis_table.add_nwb_object(
            analysis_file_name, test_data, table_name="test"
        )
        assert obj_id is not None

        # 3. Register in database
        custom_analysis_table.add(mini_copy_name, analysis_file_name)
        entry = custom_analysis_table & {
            "analysis_file_name": analysis_file_name
        }
        assert len(entry) == 1

        # 4. Verify in registry
        full_name = custom_analysis_table.full_table_name
        assert len(analysis_registry & {"full_table_name": full_name}) > 0

        # 5. Fetch and verify
        fetched = entry.fetch1()
        assert fetched["analysis_file_name"] == analysis_file_name
        assert fetched["nwb_file_name"] == mini_copy_name

        # Cleanup
        if teardown:
            entry.delete_quick()
            file_path = Path(
                custom_analysis_table.get_abs_path(analysis_file_name)
            )
            if file_path.exists():
                file_path.unlink()

    def test_multiple_tables_isolation(
        self,
        mini_copy_name,
        custom_config,
        dj_conn,
        teardown,
        common,
        mock_create,
    ):
        """Test that multiple custom tables can coexist without conflicts.

        This test verifies that the factory pattern allows multiple teams
        to have their own isolated AnalysisNwbfile tables without conflicts.
        """
        from spyglass.utils.dj_mixin import SpyglassAnalysis

        # For foreign key resolution
        Nwbfile = common.common_nwbfile.Nwbfile  # noqa F401

        # Create two different custom schemas
        schema1 = dj.schema(f"{custom_config}_nwbfile")

        # Save original config before creating any tables
        original = dj.config["custom"]["database.prefix"]

        @schema1
        class AnalysisNwbfile1(SpyglassAnalysis, dj.Manual):
            definition = """This definition is managed by SpyglassAnalysis"""

        # Set config for second table (must match schema name prefix)
        dj.config["custom"]["database.prefix"] = "anothertest"
        schema2 = dj.schema("anothertest_nwbfile")

        @schema2
        class AnalysisNwbfile2(SpyglassAnalysis, dj.Manual):
            definition = """This definition is managed by SpyglassAnalysis"""

        # Use mock_create for fast file creation
        mock_create(AnalysisNwbfile1())
        mock_create(AnalysisNwbfile2())

        # Create files in both tables
        file1 = AnalysisNwbfile1().create(mini_copy_name)
        file2 = AnalysisNwbfile2().create(mini_copy_name)

        # Files should be independent
        assert file1 != file2

        # Register both
        AnalysisNwbfile1().add(mini_copy_name, file1)
        AnalysisNwbfile2().add(mini_copy_name, file2)

        # Both should be in their respective tables
        f_dict1 = {"analysis_file_name": file1}
        f_dict2 = {"analysis_file_name": file2}
        assert len(AnalysisNwbfile1() & f_dict1) == 1
        assert len(AnalysisNwbfile2() & f_dict2) == 1

        # Should not be in each other's tables
        assert len(AnalysisNwbfile1() & f_dict2) == 0
        assert len(AnalysisNwbfile2() & f_dict1) == 0

        # Always cleanup registry entries (even if teardown=False)
        from spyglass.common.common_nwbfile import AnalysisRegistry

        names = tuple(
            (AnalysisNwbfile1.full_table_name, AnalysisNwbfile2.full_table_name)
        )
        (AnalysisRegistry & f"full_table_name IN {names}").delete_quick()

        # Restore original config
        dj.config["custom"]["database.prefix"] = original

        AnalysisNwbfile1().delete_quick()
        AnalysisNwbfile2().delete_quick()

    def test_custom_table_with_object_id_and_fetch_nwb(
        self,
        mini_copy_name,
        custom_config,
        dj_conn,
        teardown,
        common,
    ):
        """Test custom table with object_id field using fetch_nwb().

        This test verifies the complete integration:
        1. Custom AnalysisNwbfile table (not common)
        2. Downstream table with object_id field
        3. fetch_nwb() automatically retrieves NWB object using object_id
        4. fetch1_dataframe() works with custom table

        This covers the refactored path resolution and object retrieval.
        """
        from spyglass.utils.dj_mixin import SpyglassAnalysis, SpyglassMixin

        # For foreign key resolution

        # Create custom AnalysisNwbfile schema
        schema = dj.schema(f"{custom_config}_nwbfile")

        @schema
        class AnalysisNwbfile(SpyglassAnalysis, dj.Manual):
            definition = """This definition is managed by SpyglassAnalysis"""

        # Create downstream table with object_id field
        # Must inherit from SpyglassMixin to get fetch_nwb()
        @schema
        class TestDataTable(SpyglassMixin, dj.Manual):
            definition = """
            test_id: int auto_increment
            -> AnalysisNwbfile
            ---
            test_object_id: varchar(40)  # Object ID for NWB object retrieval
            description='': varchar(200)
            """

            def fetch1_dataframe(self):
                """Fetch DataFrame from NWB object."""
                nwb_data = self.fetch_nwb()[0]
                # Object should be accessible as 'test' (without '_object_id')
                test_data = nwb_data["test"]
                # If it's already a DataFrame, return it; otherwise convert
                return (
                    test_data
                    if isinstance(test_data, pd.DataFrame)
                    else test_data.to_dataframe()
                )

        # Create real NWB file (not using mock_create since we need to add objects)
        analysis_table = AnalysisNwbfile()

        # 1. Create analysis file (creates a real NWB copy)
        analysis_file_name = analysis_table.create(mini_copy_name)

        # 2. Populate with test data
        test_df = pd.DataFrame(
            {
                "time": [1.0, 2.0, 3.0, 4.0, 5.0],
                "value": [0.1, 0.2, 0.3, 0.4, 0.5],
                "label": ["a", "b", "c", "d", "e"],
            }
        )

        # Add DataFrame and get object_id
        object_id = analysis_table.add_nwb_object(
            analysis_file_name, test_df, table_name="test"
        )

        assert object_id is not None
        assert isinstance(object_id, str)
        assert len(object_id) > 0

        # 3. Register analysis file
        analysis_table.add(mini_copy_name, analysis_file_name)

        # 4. Insert into downstream table with object_id
        TestDataTable().insert1(
            {
                "analysis_file_name": analysis_file_name,
                "test_object_id": object_id,
                "description": "Test data for fetch_nwb integration",
            }
        )

        # 5. Test fetch_nwb() retrieves the object
        # This tests the path resolution for custom tables AND object_id handling
        fetched = (TestDataTable() & {"test_id": 1}).fetch_nwb()

        assert len(fetched) == 1
        nwb_data = fetched[0]

        # Verify object_id field is present in fetched data
        # (before conversion to object)
        assert "test_object_id" in nwb_data or "test" in nwb_data

        # The object should be accessible as 'test' (not 'test_object_id')
        assert "test" in nwb_data, (
            "Object not found with stripped name. "
            f"Available keys: {list(nwb_data.keys())}"
        )

        # Verify it's either a DataFrame or DynamicTable
        from hdmf.common import DynamicTable

        assert isinstance(
            nwb_data["test"], (pd.DataFrame, DynamicTable)
        ), f"Expected DataFrame or DynamicTable, got {type(nwb_data['test'])}"

        # 6. Test fetch1_dataframe() works
        result_df = (TestDataTable() & {"test_id": 1}).fetch1_dataframe()

        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) == 5
        assert "time" in result_df.columns or result_df.index.name == "time"
        assert "value" in result_df.columns
        assert "label" in result_df.columns

        # Verify data integrity
        if "time" in result_df.columns:
            assert result_df["time"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
        assert result_df["value"].tolist() == [0.1, 0.2, 0.3, 0.4, 0.5]
