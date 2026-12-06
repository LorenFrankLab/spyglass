"""
Shared fixtures for spikesorting tests (both v0 and v1).

This file contains common fixtures used across v0 and v1 spikesorting tests,
reducing duplication and maintenance burden.
"""

import pytest


@pytest.fixture(scope="session")
def burst_params_key_shared():
    """Shared burst parameters key for both v0 and v1.

    This fixture is identical in v0 and v1, so we consolidate it here.
    Both v0 and v1 conftest files can import this to avoid duplication.
    """
    yield dict(burst_params_name="default")


@pytest.fixture(scope="module")
def annotation_table(request, dj_conn):
    """Isolated annotation table using the production UnitAnnotation methods.

    Each test module gets its own schema, named after the module.
    """
    from tests.spikesorting._annotation_fixtures import (
        drop_annotation_tables,
        make_annotation_tables,
    )

    table, schema = make_annotation_tables(
        dj_conn, request.module.__name__.rsplit(".", 1)[-1]
    )

    yield table

    drop_annotation_tables(schema)
