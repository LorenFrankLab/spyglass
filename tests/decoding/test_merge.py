from uuid import uuid4

import pytest


@pytest.fixture(scope="session")
def decode_merge_key(decode_merge, clusterless_pop):
    _ = clusterless_pop  # ensure population is created
    return decode_merge.fetch("KEY")[0]


@pytest.fixture(scope="session")
def decode_merge_class():
    from spyglass.decoding.decoding_merge import DecodingOutput

    return DecodingOutput


@pytest.fixture(scope="session")
def decode_merge_restr(decode_merge, decode_merge_key):
    return decode_merge & decode_merge_key


def test_decode_merge_fetch_results(
    decode_merge_restr, decode_merge_key, result_coordinates
):

    results = decode_merge_restr.fetch_results(decode_merge_key)
    assert result_coordinates.issubset(
        results.coords._names
    ), "Incorrect coordinates in results"


def test_decode_merge_fetch_model(decode_merge_restr, decode_merge_key):
    from non_local_detector.models.base import ClusterlessDetector

    assert isinstance(
        decode_merge_restr.fetch_model(decode_merge_key), ClusterlessDetector
    ), "Model is not ClusterlessDetector"


def test_decode_merge_fetch_env(decode_merge_restr, decode_merge_key):
    from non_local_detector.environment import Environment

    env = decode_merge_restr.fetch_environments(decode_merge_key)[0]

    assert isinstance(env, Environment), "Fetched obj not Environment type"


def test_decode_merge_fetch_pos(decode_merge_restr, decode_merge_key):
    ret = decode_merge_restr.fetch_position_info(decode_merge_key)[0]
    cols = set(ret.columns)
    assert cols == {
        "position_x",
        "velocity_x",
        "orientation",
        "position_y",
        "speed",
        "velocity_y",
    }, "Incorrect columns in position info"


def test_decode_linear_position(decode_merge_restr, decode_merge_key):

    ret = decode_merge_restr.fetch_linear_position_info(decode_merge_key)
    cols = set(ret.columns)
    assert cols == {
        "projected_y_position",
        "speed",
        "velocity_x",
        "orientation",
        "linear_position",
        "position_x",
        "velocity_y",
        "position_y",
        "track_segment_id",
        "projected_x_position",
    }


# @pytest.mark.skip("Errors on unpacking mult from fetch")
def test_decode_view(decode_merge_restr, decode_merge_key):
    ret = decode_merge_restr.create_decoding_view(decode_merge_key)
    assert ret is not None, "Failed to create decoding view"


@pytest.mark.parametrize("attr", ["results_path", "classifier_path"])
def test_registered_paths_ignore_restriction(decode_merge, attr):
    """cleanup must see every registered path, whatever the instance selects.

    cleanup removes each file in the analysis directory whose path is absent
    from this list, so a list narrowed by the instance restriction makes the
    unselected rows' files look like orphans. DecodingOutput holds one row in
    these fixtures, so a restriction matching nothing is what exposes it.
    """
    every = set(decode_merge._fetch_registered_paths(attr))
    assert every, f"Test setup: the table registers at least one {attr}."

    none_match = decode_merge & {"merge_id": uuid4()}
    assert len(none_match) == 0, "Test setup: the restriction matches no row."

    assert set(none_match._fetch_registered_paths(attr)) == every, (
        f"A restriction matching no row listed no {attr}, so cleanup would "
        "treat every file in the analysis directory as an orphan and delete "
        "it."
    )


def test_cleanup_restricted_dry_run(decode_merge_restr):
    """cleanup on a restricted instance runs and removes nothing."""
    decode_merge_restr.cleanup(dry_run=True)
