import pytest
from spikeinterface import BaseSorting
from spikeinterface.extractors.nwbextractors import NwbRecordingExtractor


def test_merge_get_restr(
    spike_merge, pop_spike_merge, pop_curation_metric, frequent_imports
):
    _ = frequent_imports

    restr_id = spike_merge.get_restricted_merge_ids(
        pop_curation_metric, sources=["v1"]
    )[0]
    assert restr_id == (spike_merge >> pop_curation_metric).fetch1(
        "merge_id"
    ), "SpikeSortingOutput merge_id mismatch"

    non_artifact = spike_merge.get_restricted_merge_ids(
        pop_curation_metric, sources=["v1"], restrict_by_artifact=False
    )[0]
    assert restr_id == non_artifact, "SpikeSortingOutput merge_id mismatch"


def test_merge_fetch_nwb_upstream_attribute_warns(
    spike_merge, pop_spike_merge, mini_dict, caplog
):
    """An attribute of a table upstream of a source does not select its rows.

    ``CurationV1`` has no ``nwb_file_name``, so its rows are not returned,
    and the warning names it.
    """
    import logging

    with caplog.at_level(logging.WARNING, logger="spyglass"):
        files, merge_ids = spike_merge.fetch_nwb(
            {"nwb_file_name": mini_dict["nwb_file_name"]},
            multi_source=True,
            return_merge_ids=True,
        )
    assert pop_spike_merge["merge_id"] not in merge_ids
    assert any(
        "source CurationV1" in record.getMessage()
        and "['nwb_file_name']" in record.getMessage()
        for record in caplog.records
    )

    files = spike_merge.fetch_nwb(pop_spike_merge)
    assert len(files) == 1, "fetch by merge id returns the sorting"
    spike_merge.close_nwb(pop_spike_merge)


def test_merge_get_recording(spike_merge, pop_spike_merge):
    rec = spike_merge.get_recording(pop_spike_merge)
    assert isinstance(
        rec, NwbRecordingExtractor
    ), "SpikeSortingOutput.get_recording failed to return a RecordingExtractor"


@pytest.mark.slow
def test_merge_get_sorting(spike_merge, pop_spike_merge):
    sort = spike_merge.get_sorting(pop_spike_merge)
    assert isinstance(
        sort, BaseSorting
    ), "SpikeSortingOutput.get_sorting failed to return a BaseSorting"


def test_merge_get_sort_group_info(spike_merge, pop_spike_merge):
    # one row per electrode since #1678; this row is the group's electrode 0
    sort_info = (
        spike_merge.get_sort_group_info(pop_spike_merge) & {"electrode_id": 0}
    ).fetch1()
    expected = {
        "bad_channel": "False",
        "contacts": "",
        "electrode_group_name": "0",
        "electrode_id": 0,
        "filtering": "None",
        "impedance": 0.0,
        "merges_applied": 0,
        "name": "0",
        "nwb_file_name": "minirec20230622_.nwb",
        "original_reference_electrode": 0,
        "parent_curation_id": 0,
        "probe_electrode": 0,
        "probe_id": "tetrode_12.5",
        "probe_shank": 0,
        "region_id": 1,
        "sort_group_id": 0,
        "subregion_name": None,
        "subsubregion_name": None,
        "x": 0.0,
        "x_warped": 0.0,
        "y": 0.0,
        "y_warped": 0.0,
        "z": 0.0,
        "z_warped": 0.0,
    }

    for k in expected:
        assert (
            sort_info[k] == expected[k]
        ), f"SpikeSortingOutput.get_sort_group_info unexpected value: {k}"


@pytest.fixture(scope="session")
def merge_times(spike_merge, pop_spike_merge):
    yield spike_merge.get_spike_times(pop_spike_merge)[0]


def assert_shape(df, expected: tuple, msg: str = None):
    assert df.shape == expected, f"Unexpected shape: {msg}"


@pytest.mark.skip(reason="JAX issues")
def test_merge_get_spike_times(merge_times):
    assert_shape(merge_times, (243,), "SpikeSortingOutput.get_spike_times")


@pytest.mark.skip(reason="JAX issues")
def test_merge_get_spike_indicators(spike_merge, pop_spike_merge, merge_times):
    ret = spike_merge.get_spike_indicator(pop_spike_merge, time=merge_times)
    assert_shape(ret, (243, 3), "SpikeSortingOutput.get_spike_indicator")


@pytest.mark.skip(reason="JAX issues")
def test_merge_get_firing_rate(spike_merge, pop_spike_merge, merge_times):
    ret = spike_merge.get_firing_rate(pop_spike_merge, time=merge_times)
    assert_shape(ret, (243, 3), "SpikeSortingOutput.get_firing_rate")
