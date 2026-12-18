"""Fast unit tests for clusterless decoding using mocked external operations.

These tests run ALL Spyglass code (fetch, parameter processing, interval
calculations, database operations) but mock the expensive external
dependencies (non_local_detector, file I/O).
"""

import numpy as np
import pytest


def test_clusterless_data_processing_mocked(
    decode_v1,
    monkeypatch,
    mock_clusterless_decoder,
    mock_decoder_save,
    decode_sel_key,
    group_name,
    decode_clusterless_params_insert,
    pop_pos_group,
    group_unitwave,
):
    """Test Spyglass data processing logic with mocked external operations."""
    _ = pop_pos_group, group_unitwave  # ensure populated

    # Apply mocks to ClusterlessDecodingV1
    monkeypatch.setattr(
        decode_v1.clusterless.ClusterlessDecodingV1,
        "_run_decoder",
        mock_clusterless_decoder,
    )
    monkeypatch.setattr(
        decode_v1.clusterless.ClusterlessDecodingV1,
        "_save_decoder_results",
        mock_decoder_save,
    )

    # Create selection key
    selection_key = {
        **decode_sel_key,
        **decode_clusterless_params_insert,
        "waveform_features_group_name": group_name,
        "estimate_decoding_params": False,
    }

    # Insert selection
    decode_v1.clusterless.ClusterlessDecodingSelection.insert1(
        selection_key,
        skip_duplicates=True,
    )

    # Run populate - tests ALL Spyglass logic with mocks
    decode_v1.clusterless.ClusterlessDecodingV1.populate(selection_key)

    # Verify results were inserted
    table = decode_v1.clusterless.ClusterlessDecodingV1 & selection_key
    assert table, "No results inserted after populate"


def test_sorted_spikes_data_processing_mocked(
    decode_v1,
    monkeypatch,
    mock_sorted_spikes_decoder,
    mock_decoder_save,
    decode_sel_key,
    group_name,
    decode_spike_params_insert,
    pop_pos_group,
    pop_spikes_group,
):
    """Test data processing logic for sorted spikes with mocked operations."""
    _ = pop_pos_group, pop_spikes_group  # ensure populated

    # Apply mocks to SortedSpikesDecodingV1
    monkeypatch.setattr(
        decode_v1.sorted_spikes.SortedSpikesDecodingV1,
        "_run_decoder",
        mock_sorted_spikes_decoder,
    )
    monkeypatch.setattr(
        decode_v1.sorted_spikes.SortedSpikesDecodingV1,
        "_save_decoder_results",
        mock_decoder_save,
    )

    # Create selection key
    selection_key = {
        **decode_sel_key,
        **decode_spike_params_insert,
        "sorted_spikes_group_name": group_name,
        "unit_filter_params_name": "default_exclusion",
        "estimate_decoding_params": False,
    }

    # Insert selection
    decode_v1.sorted_spikes.SortedSpikesDecodingSelection.insert1(
        selection_key,
        skip_duplicates=True,
    )

    # Run populate - tests ALL Spyglass logic with mocks
    decode_v1.sorted_spikes.SortedSpikesDecodingV1.populate(selection_key)

    # Verify results were inserted
    table = decode_v1.sorted_spikes.SortedSpikesDecodingV1 & selection_key
    assert table, "No results inserted after populate"


class _ResultWriter:
    """Writes stand-in result files, failing in ``fail_in`` after writing."""

    def __init__(self, fail_in=None):
        self.fail_in = fail_in
        self.written = []

    def _write(self, name, path):
        path.write_text("result")
        self.written.append(path)
        if name == self.fail_in:
            raise OSError("No space left on device")

    def save_results(self, results, path):
        self._write("save_results", path)

    def save_model(self, path):
        self._write("save_model", path)


@pytest.fixture
def patch_result_writer(monkeypatch, tmp_path):
    """Save a table's results with the real save and a stand-in writer.

    Files go under ``tmp_path``. Returns ``patch(table, fail_in=None)``, which
    returns the writer.
    """
    from spyglass.decoding.v1 import utils

    monkeypatch.setattr(utils, "analysis_dir", str(tmp_path))

    def patch(table, fail_in=None):
        writer = _ResultWriter(fail_in)
        monkeypatch.setattr(
            table,
            "_save_decoder_results",
            lambda self, classifier, results, key: utils.save_decoder_results(
                writer, results, key
            ),
        )
        return writer

    return patch


@pytest.fixture
def own_decode_interval(common, mini_dict, decode_interval):
    """A copy of the decoding interval, so no other test populated its key."""
    interval = (
        common.IntervalList
        & {**mini_dict, "interval_list_name": decode_interval}
    ).fetch1()
    name = "decode_failed_populate"
    common.IntervalList.insert1(
        {**interval, "interval_list_name": name}, skip_duplicates=True
    )
    return name


def test_clusterless_refused_populate_removes_result_files(
    decode_v1,
    monkeypatch,
    patch_result_writer,
    mock_clusterless_decoder,
    decode_sel_key,
    own_decode_interval,
    group_name,
    decode_clusterless_params_insert,
    pop_pos_group,
    group_unitwave,
):
    """A tri-part populate refused after make_compute leaves no result files."""
    from datajoint.errors import DataJointError

    _ = pop_pos_group, group_unitwave  # ensure populated
    table = decode_v1.clusterless.ClusterlessDecodingV1
    writer = patch_result_writer(table)
    monkeypatch.setattr(table, "_run_decoder", mock_clusterless_decoder)

    make_fetch = table.make_fetch
    fetch_calls = 0

    def changed_fetch(self, key):
        # The in-transaction refetch sees a changed decoding interval.
        nonlocal fetch_calls
        fetch_calls += 1
        fetched = make_fetch(self, key)
        if fetch_calls == 2:
            fetched = [*fetched[:-1], np.asarray(fetched[-1]) + 1.0]
        return fetched

    monkeypatch.setattr(table, "make_fetch", changed_fetch)

    selection_key = {
        **decode_sel_key,
        **decode_clusterless_params_insert,
        "decoding_interval": own_decode_interval,
        "waveform_features_group_name": group_name,
        "estimate_decoding_params": False,
    }
    decode_v1.clusterless.ClusterlessDecodingSelection.insert1(
        selection_key, skip_duplicates=True
    )

    with pytest.raises(DataJointError, match="Referential integrity"):
        table.populate(selection_key)

    assert fetch_calls == 2, "make_fetch should run twice"
    assert len(writer.written) == 2, "make_compute should save two files"
    assert not table & selection_key, "A refused populate inserted a row"
    assert [p for p in writer.written if p.exists()] == []


def test_sorted_spikes_failed_save_removes_result_files(
    decode_v1,
    monkeypatch,
    patch_result_writer,
    mock_sorted_spikes_decoder,
    decode_sel_key,
    own_decode_interval,
    group_name,
    decode_spike_params_insert,
    pop_pos_group,
    pop_spikes_group,
):
    """A single-make populate whose second save fails leaves neither file."""
    _ = pop_pos_group, pop_spikes_group  # ensure populated
    table = decode_v1.sorted_spikes.SortedSpikesDecodingV1
    writer = patch_result_writer(table, fail_in="save_model")
    monkeypatch.setattr(table, "_run_decoder", mock_sorted_spikes_decoder)

    selection_key = {
        **decode_sel_key,
        **decode_spike_params_insert,
        "decoding_interval": own_decode_interval,
        "sorted_spikes_group_name": group_name,
        "unit_filter_params_name": "default_exclusion",
        "estimate_decoding_params": False,
    }
    decode_v1.sorted_spikes.SortedSpikesDecodingSelection.insert1(
        selection_key, skip_duplicates=True
    )

    with pytest.raises(OSError, match="No space left"):
        table.populate(selection_key)

    assert len(writer.written) == 2, "Both saves should have written"
    assert not table & selection_key, "A failed populate inserted a row"
    assert [p for p in writer.written if p.exists()] == []
