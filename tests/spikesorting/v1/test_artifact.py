import numpy as np
import pytest


@pytest.fixture
def art_interval(common, spike_v1, pop_art):
    id = str((spike_v1.ArtifactDetection & pop_art).fetch1("artifact_id"))
    yield (common.IntervalList & {"interval_list_name": id}).fetch1()


def test_artifact_detection(art_interval):
    assert (
        art_interval["pipeline"] == "spikesorting_artifact_v1"
    ), "Artifact detection failed to populate interval list"


def test_null_artifact_detection(spike_v1, art_interval):
    from spyglass.spikesorting.v1.artifact import _get_artifact_times

    rec_key = spike_v1.SpikeSortingRecording.fetch("KEY")[0]
    rec = spike_v1.SpikeSortingRecording.get_recording(rec_key)

    input_times = art_interval["valid_times"]
    if len(input_times) == 1:
        input_times = input_times[0]
    null_times = np.concatenate(_get_artifact_times(rec, input_times))

    assert np.array_equal(
        input_times, null_times
    ), "Null artifact detection failed"


def test_artifact_across_gap_removed(spike_v1):
    """An artifact running across a gap is removed on both sides of it."""
    import spikeinterface as si

    from spyglass.common.common_interval import Interval
    from spyglass.spikesorting.v1.artifact import _get_artifact_times

    fs = 1000.0
    times = np.concatenate([np.arange(2000), np.arange(10000, 13000)]) / fs
    traces = np.zeros((len(times), 2), dtype=np.float32)
    traces[1999:2050] = 1000  # last sample before the gap, 50 after it
    recording = si.NumpyRecording([traces], sampling_frequency=fs)
    recording.set_times(times)
    sort_interval = Interval([[0, 1.999], [10, 12.999]])

    valid_times, _ = _get_artifact_times(
        recording, sort_interval, amplitude_thresh_uV=500
    )

    np.testing.assert_allclose(
        valid_times, [[0, 1.9985], [10.0495, 12.999]], atol=1e-9
    )


@pytest.mark.parametrize(
    "valid_times, expected",
    [
        ([[0, 1.5], [10, 13]], True),  # end removed, next start kept
        ([[0, 2], [10.5, 13]], False),  # end kept
        ([[0, 1.5], [10.5, 13]], False),  # next start removed too
    ],
)
def test_may_cross_gap(spike_v1, valid_times, expected):
    """Only an earlier row cut at its end next to a kept start is flagged."""
    from spyglass.spikesorting.v1.artifact import _may_cross_gap

    sort_times = np.array([[0, 2], [10, 13]])
    assert _may_cross_gap(sort_times, np.array(valid_times)) is expected
    assert not _may_cross_gap(sort_times[:1], np.array(valid_times))


@pytest.mark.parametrize("trim", [0, 0.25])
def test_check_1730(spike_v1, pop_art, art_interval, monkeypatch, trim):
    """Report a row only when detection removes time the stored row keeps.

    With no trim the row is detected again for real.
    """
    from spyglass.spikesorting.v1 import artifact

    stored = np.reshape(art_interval["valid_times"], (-1, 2))
    monkeypatch.setattr(artifact, "_may_cross_gap", lambda *_: True)
    if trim:
        detected = stored + [[trim, 0]] * len(stored)
        monkeypatch.setattr(
            artifact.ArtifactDetection,
            "_detect",
            staticmethod(lambda *_: detected),
        )

    changed = spike_v1.ArtifactDetection().check_1730(pop_art)

    if not trim:
        assert changed == []
        return
    assert [row["artifact_id"] for row in changed] == [pop_art["artifact_id"]]
    assert changed[0]["seconds_kept"] == pytest.approx(trim * len(stored))
