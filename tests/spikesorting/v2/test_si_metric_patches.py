"""DB-free tests for the SpikeInterface nn_noise_overlap sparse-analyzer shim.

Tiny in-memory analyzers exercise the patches directly; no database.
"""

import numpy as np
import pytest
import spikeinterface.metrics.quality.pca_metrics as _pm

#: SI's own ``_compute_isolation``, captured at collection (before any test
#: installs the k-d tree patch over it) as the reference the copy must match.
_SI_COMPUTE_ISOLATION = _pm._compute_isolation


def _sparse_whitened_analyzer(num_channels, num_units):
    """A sparse, spatially-whitened analyzer with median templates + PCA.

    Built like the v2 metric analyzer, the configuration that trips SI.
    """
    import spikeinterface.full as sf
    import spikeinterface.preprocessing as spre
    from spikeinterface.core import generate_ground_truth_recording

    rec, sort = generate_ground_truth_recording(
        durations=[30.0],
        sampling_frequency=30000.0,
        num_channels=num_channels,
        num_units=num_units,
        seed=0,
    )
    rec = spre.whiten(rec, dtype="float32")
    analyzer = sf.create_sorting_analyzer(
        sort, rec, format="memory", sparse=True
    )
    analyzer.compute(
        ["random_spikes", "noise_levels", "templates", "waveforms"]
    )
    analyzer.compute("templates", operators=["average", "std", "median"])
    analyzer.compute(
        "principal_components",
        n_components=5,
        mode="by_channel_local",
        whiten=True,
        dtype="float32",
    )
    return analyzer


@pytest.mark.parametrize("num_channels", [32, 64])
def test_patched_nn_noise_overlap_is_finite_on_sparse_many_channel(
    num_channels,
):
    """The vendored fix returns a finite value where upstream raises (-> NaN).

    SI indexes the sparse noise cluster with a dense peak channel and raises
    IndexError (reported as NaN). The fix sparsifies the median first.
    """
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _nn_noise_overlap_sparse_fixed,
    )

    analyzer = _sparse_whitened_analyzer(num_channels, 3)
    value = _nn_noise_overlap_sparse_fixed(analyzer, analyzer.unit_ids[0])
    assert np.isfinite(value)


def test_patch_applies_inside_the_block_and_restores_spikeinterface():
    """The fix is active inside nested blocks, and SI's own function is back
    once the last block exits."""
    import spikeinterface.metrics.quality.pca_metrics as pm

    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _nn_noise_overlap_sparse_fixed,
        patch_nn_noise_overlap_sparsity,
    )

    original = pm.nearest_neighbors_noise_overlap
    with patch_nn_noise_overlap_sparsity():
        assert (
            pm.nearest_neighbors_noise_overlap is _nn_noise_overlap_sparse_fixed
        )
        with patch_nn_noise_overlap_sparsity():
            assert (
                pm.nearest_neighbors_noise_overlap
                is _nn_noise_overlap_sparse_fixed
            )
        assert (
            pm.nearest_neighbors_noise_overlap is _nn_noise_overlap_sparse_fixed
        )
    assert pm.nearest_neighbors_noise_overlap is original


@pytest.mark.parametrize("n_workers", [1, 4])
@pytest.mark.parametrize("n_neighbors", [5, 50_000])
def test_isolation_patch_matches_spikeinterface(n_neighbors, n_workers):
    """The installed isolation score is SI's, on any number of threads.

    ``n_neighbors`` beyond the two clusters' size exercises SI's adjustment
    to ``n_spikes - 1``.
    """
    import spikeinterface.metrics.quality.pca_metrics as pm

    from spyglass.spikesorting.v2._core.si_metric_patches import (
        isolation_workers,
        patch_isolation_kdtree,
    )

    rng = np.random.default_rng(0)
    target = rng.normal(size=(3000, 7))
    other = rng.normal(loc=0.8, size=(2500, 7))

    with patch_isolation_kdtree(), isolation_workers(n_workers):
        result = pm._compute_isolation(target, other, n_neighbors)
    assert result == _SI_COMPUTE_ISOLATION(target, other, n_neighbors)


def test_isolation_patch_excludes_each_spike_among_duplicates():
    """A spike with more duplicates than ``n_neighbors`` drops one neighbor
    instead of itself, as scikit-learn's ``kneighbors()`` does, so every
    spike keeps exactly ``n_neighbors`` neighbors."""
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _compute_isolation_kdtree,
    )

    rng = np.random.default_rng(1)
    target = np.repeat(rng.normal(size=(4, 7)), 12, axis=0)
    other = rng.normal(loc=50.0, size=(40, 7))

    result = _compute_isolation_kdtree(target, other, 5)
    assert result == _SI_COMPUTE_ISOLATION(target, other, 5) == 1.0


def test_isolation_patch_excludes_the_spike_not_its_shared_twin():
    """A spike both units share (same frame, same features) has its twin in
    the other unit as nearest neighbor, never itself, though the k-d tree
    returns either copy first. The shared spikes sit far from the rest, so
    with one neighbor that pair is the only tie and the score is SI's."""
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _compute_isolation_kdtree,
    )

    rng = np.random.default_rng(3)
    shared = rng.normal(loc=100.0, size=(100, 7))
    target = np.vstack([rng.normal(size=(200, 7)), shared])
    other = np.vstack([shared, rng.normal(loc=0.8, size=(200, 7))])

    result = _compute_isolation_kdtree(target, other, 1)
    assert result == _SI_COMPUTE_ISOLATION(target, other, 1)


def test_isolation_patch_raises_like_spikeinterface_when_k_is_all_spikes():
    """``n_neighbors`` equal to the spike count leaves no neighbor to drop the
    spike for: SI's scikit-learn search raises, and its callers report NaN."""
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _compute_isolation_kdtree,
    )

    points = np.random.default_rng(4).normal(size=(10, 7))
    with pytest.raises(ValueError):
        _SI_COMPUTE_ISOLATION(points[:5], points[5:], 10)
    with pytest.raises(ValueError):
        _compute_isolation_kdtree(points[:5], points[5:], 10)


def test_isolation_workers_reach_the_search_and_reset(monkeypatch):
    """``isolation_workers`` sets the search's thread count for its block."""
    import scipy.spatial

    from spyglass.spikesorting.v2._core import si_metric_patches as smp

    seen = []
    real_tree = scipy.spatial.cKDTree

    class _Tree(real_tree):
        def query(self, *args, **kwargs):
            seen.append(kwargs["workers"])
            return super().query(*args, **kwargs)

    monkeypatch.setattr(scipy.spatial, "cKDTree", _Tree)
    points = np.random.default_rng(2).normal(size=(50, 7))
    with smp.isolation_workers(6):
        smp._compute_isolation_kdtree(points[:25], points[25:], 5)
    smp._compute_isolation_kdtree(points[:25], points[25:], 5)
    assert seen == [6, 1]


# ---------- nn noise cluster drawn from the statistics spans -----------------

_FS = 30_000.0
# SI's default waveform window (1 ms before + 2 ms after) at 30 kHz.
_NSAMPLES = 90
_N_SNIPPETS = 1000


def _masked_frame_indexed_recording():
    """A 45%-masked recording whose channel 0 is the frame index.

    Channel 0 holds each frame's own index (never masked), so every drawn
    snippet's frames are read back exactly. Channels 1-2 hold non-zero
    Gaussian noise on retained frames and +/-800 uV transients inside the
    excluded ranges. The statistics spans also split one long retained stretch
    at a join, so a snippet straddling that join lies in valid frames yet
    crosses a span boundary.

    Returns
    -------
    recording : spikeinterface.core.NumpyRecording
    spans : list[tuple[int, int]]
        Statistics spans (artifact-free, split at the join).
    excluded : numpy.ndarray
        ``(n_samples,)`` bool, True on excluded frames.
    join : int
        The join frame.
    """
    from spikeinterface.core import NumpyRecording

    from spyglass.spikesorting.v2._sorting.artifact_mask import (
        statistics_spans,
    )
    from spyglass.spikesorting.v2._core.signal_math import (
        complement_frame_ranges,
    )
    from tests.spikesorting.v2._masked_statistics_helpers import (
        TRANSIENT_UV,
        excluded_ranges,
    )

    n_samples = 120_000
    rng = np.random.default_rng(0)
    traces = np.empty((n_samples, 3), dtype="float64")
    traces[:, 0] = np.arange(n_samples)
    traces[:, 1:] = rng.normal(0.0, 10.0, size=(n_samples, 2))
    ranges = excluded_ranges(n_samples, 0.45)
    excluded = np.zeros(n_samples, dtype=bool)
    for start, end in ranges:
        excluded[start:end] = True
        traces[start:end, 1:] = TRANSIENT_UV * rng.choice(
            [-1.0, 1.0], size=(end - start, 2)
        )
    longest = max(
        complement_frame_ranges(ranges, n_samples), key=lambda s: s[1] - s[0]
    )
    join = (longest[0] + longest[1]) // 2
    spans = statistics_spans(n_samples, ranges, [(0, join), (join, n_samples)])
    recording = NumpyRecording([traces], sampling_frequency=_FS)
    return recording, spans, excluded, join


def _si_default_noise_cluster(recording):
    """SI's own noise-cluster draw, as upstream ``nn_noise_overlap`` makes it."""
    from spikeinterface.core.recording_tools import get_random_data_chunks

    chunks = get_random_data_chunks(
        recording,
        return_in_uV=False,
        num_chunks_per_segment=_N_SNIPPETS,
        chunk_size=_NSAMPLES,
        seed=0,
    )
    return np.reshape(chunks, (_N_SNIPPETS, _NSAMPLES, -1))


def test_nn_noise_cluster_excludes_masked_samples():
    """Every noise snippet is contiguous frames inside ONE statistics span.

    Each snippet's frames are recovered from the frame-index channel: they
    must be consecutive, lie wholly inside a single span (so none overlaps an
    excluded range and none crosses the join), and carry non-zero data. SI's
    own draw on the same recording is shown to hit excluded frames, so the
    fixture can tell the two apart.
    """
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _draw_noise_cluster,
        noise_cluster_spans,
    )

    recording, spans, excluded, join = _masked_frame_indexed_recording()
    with noise_cluster_spans(spans):
        noise = _draw_noise_cluster(
            recording,
            n_snippets=_N_SNIPPETS,
            nsamples=_NSAMPLES,
            seed=0,
            return_in_uV=False,
        )

    assert noise.shape == (_N_SNIPPETS, _NSAMPLES, 3)
    frames = noise[:, :, 0].astype(np.int64)
    starts = frames[:, 0]
    assert np.array_equal(
        frames, starts[:, None] + np.arange(_NSAMPLES)[None, :]
    ), "a snippet is not a contiguous run of frames"
    assert np.all(np.diff(starts) >= 0), "snippets are not in start order"
    assert not excluded[frames].any(), "a snippet overlaps an excluded range"
    span_starts = np.array([a for a, _ in spans])
    span_ends = np.array([b for _, b in spans])
    owner = np.searchsorted(span_starts, starts, side="right") - 1
    assert np.all(
        starts + _NSAMPLES <= span_ends[owner]
    ), "a snippet straddles a statistics-span boundary"
    assert not np.any((starts < join) & (starts + _NSAMPLES > join))
    data = noise[:, :, 1:]
    assert np.all(np.any(data != 0, axis=(1, 2))), "an all-zero snippet"
    assert np.abs(data).max() < 800.0

    # The fixture discriminates: SI's uniform draw lands in excluded frames.
    si_frames = _si_default_noise_cluster(recording)[:, :, 0].astype(np.int64)
    assert excluded[si_frames].any()


@pytest.mark.parametrize("cover", ["none", "whole_recording"])
def test_nn_noise_cluster_unchanged_when_spans_cover_recording(cover):
    """No spans, or one span over the recording, is SI's own draw exactly."""
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _draw_noise_cluster,
        noise_cluster_spans,
    )

    recording, _, _, _ = _masked_frame_indexed_recording()
    spans = None if cover == "none" else [(0, recording.get_num_samples())]
    with noise_cluster_spans(spans):
        noise = _draw_noise_cluster(
            recording,
            n_snippets=_N_SNIPPETS,
            nsamples=_NSAMPLES,
            seed=0,
            return_in_uV=False,
        )
    expected = _si_default_noise_cluster(recording)
    assert noise.dtype == expected.dtype
    assert np.array_equal(noise, expected)


def test_nn_noise_cluster_warns_when_no_span_fits_a_snippet(caplog):
    """No span long enough for one snippet: a warning names the snippet
    length and the longest span, then the error propagates (SI reports it
    as NaN)."""
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _draw_noise_cluster,
        noise_cluster_spans,
    )

    recording, _, _, _ = _masked_frame_indexed_recording()
    with caplog.at_level("WARNING", logger="spyglass"):
        with noise_cluster_spans([(0, 50), (100, 180)]):
            with pytest.raises(ValueError, match="no span admits"):
                _draw_noise_cluster(
                    recording,
                    n_snippets=_N_SNIPPETS,
                    nsamples=_NSAMPLES,
                    seed=0,
                    return_in_uV=False,
                )
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert f"{_NSAMPLES} frames" in message
    assert "80 frames" in message and "(100, 180)" in message


def test_noise_cluster_spans_reset_on_exit_and_on_error():
    """The spans are visible only inside the block, and reset on an error."""
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _NOISE_CLUSTER_SPANS,
        noise_cluster_spans,
    )

    assert _NOISE_CLUSTER_SPANS.get() is None
    with noise_cluster_spans([(0, 10), (20, 40)]):
        assert _NOISE_CLUSTER_SPANS.get() == ((0, 10), (20, 40))
        with noise_cluster_spans([(5, 9)]):
            assert _NOISE_CLUSTER_SPANS.get() == ((5, 9),)
        assert _NOISE_CLUSTER_SPANS.get() == ((0, 10), (20, 40))
    assert _NOISE_CLUSTER_SPANS.get() is None

    with pytest.raises(RuntimeError, match="boom"):
        with noise_cluster_spans([(0, 10)]):
            raise RuntimeError("boom")
    assert _NOISE_CLUSTER_SPANS.get() is None


def _count_get_traces(recording):
    """Wrap ``recording.get_traces`` so each call is counted in ``calls``."""
    calls = []
    original = recording.get_traces

    def counting(*args, **kwargs):
        calls.append(kwargs.get("start_frame"))
        return original(*args, **kwargs)

    recording.get_traces = counting
    return calls


def test_span_noise_cluster_reads_nearby_snippets_together():
    """The span draw reads grouped snippets, with the per-snippet values.

    Per-snippet ``get_traces`` calls dominate the metric's run time on a
    chunked NWB recording, so snippets close together are read in one call
    and sliced. The values must equal reading each snippet on its own.
    """
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _draw_noise_cluster,
        noise_cluster_spans,
    )
    from spyglass.spikesorting.v2._core.signal_math import (
        sample_span_snippet_starts,
    )

    recording, spans, _, _ = _masked_frame_indexed_recording()
    starts = sample_span_snippet_starts(
        list(spans), nsamples=_NSAMPLES, n_snippets=_N_SNIPPETS, seed=0
    )
    expected = np.stack(
        [
            recording.get_traces(
                start_frame=int(s), end_frame=int(s) + _NSAMPLES
            )
            for s in starts
        ]
    )
    calls = _count_get_traces(recording)
    with noise_cluster_spans(spans):
        noise = _draw_noise_cluster(
            recording,
            n_snippets=_N_SNIPPETS,
            nsamples=_NSAMPLES,
            seed=0,
            return_in_uV=False,
        )
    assert np.array_equal(noise, expected)
    assert len(calls) < _N_SNIPPETS / 10


def test_noise_cluster_is_drawn_once_per_block_for_a_seeded_draw():
    """A seeded draw repeats exactly, so a block reads it once and reuses it.

    SpikeInterface passes the same seed for every unit, so every unit's
    ``nn_noise_overlap`` draws the same snippets. The reused array is
    read-only, so a caller cannot alter the next unit's noise cluster.
    """
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _draw_noise_cluster,
        noise_cluster_spans,
    )

    recording, spans, _, _ = _masked_frame_indexed_recording()
    kwargs = dict(
        n_snippets=_N_SNIPPETS, nsamples=_NSAMPLES, return_in_uV=False
    )
    calls = _count_get_traces(recording)
    with noise_cluster_spans(spans):
        first = _draw_noise_cluster(recording, seed=0, **kwargs)
        n_reads = len(calls)
        second = _draw_noise_cluster(recording, seed=0, **kwargs)
        assert len(calls) == n_reads
        assert np.array_equal(first, second)
        assert not second.flags.writeable

        _draw_noise_cluster(recording, seed=1, **kwargs)
        assert len(calls) > n_reads


def test_unseeded_noise_cluster_is_not_reused():
    """``seed=None`` draws new snippets for each call, as SI does."""
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _draw_noise_cluster,
        noise_cluster_spans,
    )

    recording, spans, _, _ = _masked_frame_indexed_recording()
    kwargs = dict(
        n_snippets=_N_SNIPPETS, nsamples=_NSAMPLES, return_in_uV=False
    )
    with noise_cluster_spans(spans):
        first = _draw_noise_cluster(recording, seed=None, **kwargs)
        second = _draw_noise_cluster(recording, seed=None, **kwargs)
    assert not np.array_equal(first, second)


def test_noise_cluster_reuse_ends_with_the_block():
    """A new block draws again, so no array outlives the compute."""
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _draw_noise_cluster,
        noise_cluster_spans,
    )

    recording, spans, _, _ = _masked_frame_indexed_recording()
    kwargs = dict(
        n_snippets=_N_SNIPPETS, nsamples=_NSAMPLES, seed=0, return_in_uV=False
    )
    calls = _count_get_traces(recording)
    with noise_cluster_spans(spans):
        _draw_noise_cluster(recording, **kwargs)
    n_reads = len(calls)
    with noise_cluster_spans(spans):
        _draw_noise_cluster(recording, **kwargs)
    assert len(calls) == 2 * n_reads


def test_nn_noise_overlap_unchanged_by_noise_cluster_reuse():
    """Every unit's ``nn_noise_overlap`` is the same with the reused draw."""
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _nn_noise_overlap_sparse_fixed,
        noise_cluster_spans,
    )

    analyzer = _sparse_whitened_analyzer(num_channels=32, num_units=6)
    kwargs = dict(max_spikes=200, n_components=5, seed=0)
    separate = []
    for unit_id in analyzer.unit_ids:
        with noise_cluster_spans(None):
            separate.append(
                _nn_noise_overlap_sparse_fixed(analyzer, unit_id, **kwargs)
            )
    with noise_cluster_spans(None):
        reused = [
            _nn_noise_overlap_sparse_fixed(analyzer, unit_id, **kwargs)
            for unit_id in analyzer.unit_ids
        ]
    assert np.all(np.isfinite(separate))
    assert reused == separate


@pytest.fixture(scope="module")
def small_ground_truth():
    """(traces, probe, sorting) of a 20 s, 8-channel, 4-unit recording."""
    import spikeinterface as si

    recording, sorting = si.generate_ground_truth_recording(
        durations=[20.0],
        sampling_frequency=_FS,
        num_channels=8,
        num_units=4,
        seed=0,
    )
    return recording.get_traces(), recording.get_probe(), sorting


def _nn_noise_overlap_by_fill(small_ground_truth):
    """``nn_noise_overlap`` per excluded-sample fill, via the patched metric.

    The excluded frames (30% of each of 12 blocks) are overwritten with
    zeros, +/-10 mV, or NaN. Spikes whose waveform window touches an excluded
    frame are dropped (the sorter never sees masked frames), so only the
    noise cluster can read excluded samples. The analyzer is built like the
    metric recipe: span-whitened, sparse, ``return_in_uV=False``.

    Returns
    -------
    dict
        ``{(fill, with_spans): (n_units,) nn_noise_overlap}`` for each fill
        and with / without the statistics spans set.
    """
    import spikeinterface as si
    from spikeinterface.metrics.quality import compute_quality_metrics

    from spyglass.spikesorting.v2._core.si_metric_patches import (
        noise_cluster_spans,
        patch_nn_noise_overlap_sparsity,
    )
    from spyglass.spikesorting.v2._sorting.artifact_mask import statistics_spans
    from spyglass.spikesorting.v2._sorting.dispatch import pinned_whiten
    from tests.spikesorting.v2._masked_statistics_helpers import (
        numpy_recording,
    )

    traces, probe, sorting = small_ground_truth
    n_samples = traces.shape[0]
    block = n_samples // 12
    length = int(0.30 * block)
    ranges = [
        (i * block + 1_000, i * block + 1_000 + length) for i in range(12)
    ]
    spans = statistics_spans(n_samples, ranges, [(0, n_samples)])
    near_excluded = np.zeros(n_samples, dtype=bool)
    for start, end in ranges:
        near_excluded[max(0, start - 100) : end + 100] = True
    samples, labels = [], []
    for unit_index, unit_id in enumerate(sorting.unit_ids):
        train = sorting.get_unit_spike_train(unit_id)
        train = train[~near_excluded[train]]
        samples.append(train)
        labels.append(np.full(train.size, unit_index))
    kept = si.NumpySorting.from_samples_and_labels(
        [np.concatenate(samples)], [np.concatenate(labels)], _FS
    )
    assert min(len(t) for t in samples) >= 50

    with patch_nn_noise_overlap_sparsity():
        results = {}
        for fill in ("zeros", "10mV", "nan"):
            filled = traces.copy()
            for start, end in ranges:
                if fill == "zeros":
                    filled[start:end] = 0.0
                elif fill == "10mV":
                    sign = np.where(np.arange(end - start) % 2 == 0, 1.0, -1.0)
                    filled[start:end] = (10_000.0 * sign)[:, None]
                else:
                    filled[start:end] = np.nan
            recording = pinned_whiten(
                numpy_recording(filled, probe), random_seed=0, spans=spans
            )
            analyzer = si.create_sorting_analyzer(
                kept,
                recording,
                format="memory",
                sparse=True,
                return_in_uV=False,
            )
            analyzer.compute("random_spikes", seed=0)
            analyzer.compute("waveforms")
            analyzer.compute("templates", operators=["average", "median"])
            analyzer.compute(
                "principal_components",
                n_components=5,
                mode="by_channel_local",
                whiten=True,
                dtype="float32",
            )
            for with_spans in (True, False):
                with noise_cluster_spans(spans if with_spans else None):
                    metrics = compute_quality_metrics(
                        analyzer,
                        metric_names=["nn_advanced"],
                        metric_params={
                            "nn_advanced": {
                                "seed": 0,
                                "n_neighbors": 5,
                                "n_components": 7,
                            }
                        },
                        skip_pc_metrics=False,
                        delete_existing_metrics=True,
                        n_jobs=1,
                    )
                results[fill, with_spans] = metrics[
                    "nn_noise_overlap"
                ].to_numpy(dtype=float)
        return results


@pytest.mark.medium
def test_nn_noise_overlap_invariant_to_excluded_sample_values(
    small_ground_truth,
):
    """Through the real patched metric, excluded samples cannot move it.

    With the statistics spans set, ``nn_noise_overlap`` is finite and
    bit-identical whether the excluded frames hold zeros, +/-10 mV or NaN.
    Without them, SI's uniform noise draw reads those frames and the metric
    changes, so the comparison is sensitive to a leak.
    """
    values = _nn_noise_overlap_by_fill(small_ground_truth)
    reference = values["zeros", True]
    assert np.all(np.isfinite(reference))
    for fill in ("10mV", "nan"):
        assert np.array_equal(values[fill, True], reference), fill

    assert not np.array_equal(values["10mV", False], values["zeros", False])
    assert not np.all(np.isfinite(values["nan", False]))


# ---------- sd_ratio template correction over the statistics spans ----------

# ``sd_ratio_twins`` is seed 0 of a construction measured over seeds 0-29:
# the span-corrected masked ``sd_ratio`` stays within 0.19% of the clean
# twin's (max |masked / clean - 1|; per-unit sd <= 0.086%), while SI's
# correction on the masked twin is low by at least 1.1%, 6.3% and 17% for
# the three units. 0.5% clears the first with margin and stays below the
# smallest of the second.
_SD_RATIO_RTOL = 5e-3


@pytest.fixture(scope="module")
def sd_ratio_twins():
    """Clean and 30%-masked analyzers over the same spikes and noise.

    14 s, 4 channels, 10 uV white noise. Three units, each a fixed
    waveform on its own channel only (peaks 60/100/150 uV, 10/20/30 Hz,
    ISIs >= 5 ms so a unit's waveforms never overlap). Every spike sits at
    least 4 ms from an excluded frame, so the two analyzers share their
    waveforms, templates and spike amplitudes: only the noise estimate can
    differ. The masked twin's noise covers every retained frame (the 10 s
    span budget exceeds the 9.8 s retained), so it is deterministic.

    Returns
    -------
    clean, masked : spikeinterface.SortingAnalyzer
    spans : list[tuple[int, int]]
        The masked twin's statistics spans.
    """
    import spikeinterface as si
    from probeinterface import generate_linear_probe

    from spyglass.spikesorting.v2._sorting.artifact_mask import (
        silence_frame_ranges,
        statistics_spans,
    )
    from spyglass.spikesorting.v2._sorting.dispatch import (
        cache_span_noise_levels,
    )
    from tests.spikesorting.v2._masked_statistics_helpers import (
        excluded_ranges,
        numpy_recording,
    )

    n_samples, n_channels = int(14 * _FS), 4
    rng = np.random.default_rng(0)
    ranges = excluded_ranges(n_samples, 0.30)
    spans = statistics_spans(n_samples, ranges, [(0, n_samples)])
    assert sum(b - a for a, b in spans) <= 20 * int(0.5 * _FS)
    margin = int(0.004 * _FS)
    lags = np.arange(_NSAMPLES) - 30
    shape = -np.exp(-0.5 * (lags / 4.0) ** 2) + 0.25 * np.exp(
        -0.5 * ((lags - 18) / 10.0) ** 2
    )
    shape /= np.abs(shape).max()

    traces = rng.normal(0.0, 10.0, size=(n_samples, n_channels))
    traces = traces.astype("float32")
    frames, labels = [], []
    for unit, (peak, rate) in enumerate([(60, 10), (100, 20), (150, 30)]):
        isi = 0.005 + rng.exponential(1 / rate - 0.005, size=40 * rate)
        train = (np.cumsum(isi) * _FS).astype(np.int64)
        keep = (train >= margin) & (train < n_samples - margin)
        for start, end in ranges:
            keep &= (train + margin <= start) | (train - margin >= end)
        train = train[keep]
        traces[train[:, None] + lags, unit] += (peak * shape).astype("float32")
        frames.append(train)
        labels.append(np.full(train.size, unit))
    order = np.argsort(np.concatenate(frames), kind="stable")
    sorting = si.NumpySorting.from_samples_and_labels(
        [np.concatenate(frames)[order]], [np.concatenate(labels)[order]], _FS
    )
    probe = generate_linear_probe(num_elec=n_channels, ypitch=40)
    probe.set_device_channel_indices(np.arange(n_channels))

    def analyzer(recording):
        out = si.create_sorting_analyzer(
            sorting, recording, format="memory", sparse=False
        )
        out.compute("random_spikes", seed=0)
        out.compute(
            ["waveforms", "templates", "spike_amplitudes"], progress_bar=False
        )
        return out

    clean = analyzer(numpy_recording(traces, probe))
    clean.recording.set_property(
        "noise_level_std_scaled", np.std(traces, axis=0)
    )
    masked = analyzer(
        silence_frame_ranges(numpy_recording(traces, probe), ranges)
    )
    cache_span_noise_levels(
        masked.recording, spans, return_in_uV=True, seed=0, method="std"
    )
    return clean, masked, spans


def _si_sd_ratio(analyzer, **kwargs):
    """SpikeInterface's own ``compute_sd_ratio`` as a unit-ordered array."""
    import spikeinterface.metrics.quality.misc_metrics as mm

    values = mm.compute_sd_ratio(analyzer, **kwargs)
    return np.array([values[u] for u in analyzer.unit_ids])


def test_sd_ratio_patch_replaces_the_dispatched_metric_function():
    """SI calls ``SDRatio.metric_function``; the patch replaces exactly that.

    ``BaseMetric.compute`` calls ``cls.metric_function``, and the
    quality-metrics extension looks the class up in its ``metric_list``,
    so the module-level ``compute_sd_ratio`` stays SI's own.
    """
    import spikeinterface.metrics.quality.misc_metrics as mm
    from spikeinterface.metrics.quality.quality_metrics import (
        ComputeQualityMetrics,
    )

    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _sd_ratio_statistics_spans,
        patch_sd_ratio_statistics_spans,
    )

    original = mm.compute_sd_ratio
    original_function = mm.SDRatio.metric_function
    with patch_sd_ratio_statistics_spans():
        metric = ComputeQualityMetrics.get_metric_by_name("sd_ratio")
        assert metric is mm.SDRatio
        assert metric.metric_function is _sd_ratio_statistics_spans
        assert mm.compute_sd_ratio is original
    assert mm.SDRatio.metric_function is original_function


@pytest.mark.parametrize("cover", ["none", "whole_recording"])
def test_sd_ratio_unchanged_when_spans_cover_recording(sd_ratio_twins, cover):
    """No spans, or one span over the recording, is SI's value bit for bit."""
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _sd_ratio_statistics_spans,
        noise_cluster_spans,
    )

    _, masked, _ = sd_ratio_twins
    spans = None if cover == "none" else [(0, masked.get_total_samples())]
    with noise_cluster_spans(spans):
        values = _sd_ratio_statistics_spans(masked)
    patched = np.array([values[u] for u in masked.unit_ids])
    assert np.array_equal(patched, _si_sd_ratio(masked))


def test_template_correction_reproduces_spikeinterface(sd_ratio_twins):
    """Over SI's own spike population the correction is SI's, to rounding.

    Given every spike and sample (SI's ``p``), the correction reproduces
    SI's corrected ratio.
    """
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        _template_corrected_sd_ratio,
    )

    _, masked, _ = sd_ratio_twins
    values = _template_corrected_sd_ratio(
        masked,
        n_spikes=masked.sorting.count_num_spikes_per_unit(),
        total_samples=masked.get_total_samples(),
    )
    corrected = np.array([values[u] for u in masked.unit_ids])
    np.testing.assert_allclose(corrected, _si_sd_ratio(masked), rtol=1e-12)


def test_sd_ratio_on_masked_sort_matches_clean_twin(sd_ratio_twins):
    """Through SI's own metric dispatch, a masked sort's ``sd_ratio`` with
    its statistics spans equals the clean twin's, while SI's correction
    (every sample in the denominator) leaves it measurably low.
    """
    from spikeinterface.metrics.quality import compute_quality_metrics

    from spyglass.spikesorting.v2._core.si_metric_patches import (
        noise_cluster_spans,
        patch_sd_ratio_statistics_spans,
    )

    clean, masked, spans = sd_ratio_twins
    with patch_sd_ratio_statistics_spans():
        with noise_cluster_spans(spans):
            metrics = compute_quality_metrics(
                masked,
                metric_names=["sd_ratio"],
                skip_pc_metrics=True,
                delete_existing_metrics=True,
            )
        fixed = metrics["sd_ratio"].to_numpy(dtype=float)
        target = _si_sd_ratio(clean)
        uncorrected = _si_sd_ratio(masked)

        np.testing.assert_allclose(fixed, target, rtol=_SD_RATIO_RTOL)
        assert np.all(
            uncorrected < target * (1 - _SD_RATIO_RTOL)
        ), f"fixture does not discriminate: SI {uncorrected} vs clean {target}"


def _enter_nn_noise_overlap_patch():
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        patch_nn_noise_overlap_sparsity,
    )

    with patch_nn_noise_overlap_sparsity():
        pass


def _enter_isolation_patch():
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        patch_isolation_kdtree,
    )

    with patch_isolation_kdtree():
        pass


def _enter_sd_ratio_patch():
    from spyglass.spikesorting.v2._core.si_metric_patches import (
        patch_sd_ratio_statistics_spans,
    )

    with patch_sd_ratio_statistics_spans():
        pass


def _expected_missing_units():
    from spyglass.spikesorting.v2._curation.metrics import (
        expected_missing_units,
    )

    expected_missing_units(
        [],
        n_spikes_by_unit={},
        total_samples=1,
        sampling_frequency=1.0,
        metric_kwargs={},
    )


def _estimate_motion_in_spans():
    from spyglass.spikesorting.v2._motion.estimation import (
        estimate_motion_in_spans,
    )

    estimate_motion_in_spans(
        None, statistics_spans=[], clock=None, resolved_params={}
    )


def _span_whitening_matrix():
    from spyglass.spikesorting.v2._sorting.dispatch import (
        _span_whitening_matrix,
    )

    _span_whitening_matrix(None, [], random_seed=0)


#: ``SI_REPRODUCTIONS`` key -> a call that enters that reproduction.
_REPRODUCTIONS = {
    "nn_noise_overlap_sparsity": _enter_nn_noise_overlap_patch,
    "isolation_kdtree": _enter_isolation_patch,
    "sd_ratio_statistics_spans": _enter_sd_ratio_patch,
    "expected_nan_metric_eligibility": _expected_missing_units,
    "span_motion_estimation": _estimate_motion_in_spans,
    "span_whitening": _span_whitening_matrix,
}


def test_every_spikeinterface_reproduction_is_exercised():
    """Each ``SI_REPRODUCTIONS`` entry has a call in ``_REPRODUCTIONS``."""
    from spyglass.spikesorting.v2._core.si_runtime import SI_REPRODUCTIONS

    assert set(_REPRODUCTIONS) == set(SI_REPRODUCTIONS)


def test_every_spikeinterface_reproduction_names_its_upstream_and_exit():
    """Each entry links an SI issue or says why there is none, and says
    what retires it."""
    from spyglass.spikesorting.v2._core.si_runtime import SI_REPRODUCTIONS

    for name, entry in SI_REPRODUCTIONS.items():
        assert entry.upstream.startswith(
            ("https://github.com/SpikeInterface/spikeinterface/", "none")
        ), name
        assert entry.expires.strip(), name


@pytest.mark.parametrize("name", sorted(_REPRODUCTIONS))
def test_spikeinterface_reproductions_refuse_an_unvalidated_version(
    monkeypatch, name
):
    """Code that copies SpikeInterface 0.104 internals refuses another SI."""
    import spikeinterface

    monkeypatch.setattr(spikeinterface, "__version__", "0.105.0")
    with pytest.raises(RuntimeError, match=r"0\.105\.0"):
        _REPRODUCTIONS[name]()


@pytest.mark.parametrize("name", sorted(_REPRODUCTIONS))
def test_each_reproduction_is_validated_on_its_own_entry(monkeypatch, name):
    """A release validated for every other entry still refuses this one."""
    import spikeinterface

    from spyglass.spikesorting.v2._core import si_runtime

    monkeypatch.setattr(spikeinterface, "__version__", "0.105.0")
    for other, entry in list(si_runtime.SI_REPRODUCTIONS.items()):
        if other != name:
            monkeypatch.setitem(
                si_runtime.SI_REPRODUCTIONS,
                other,
                entry._replace(validated_si=("0.105",)),
            )
            si_runtime.require_validated_spikeinterface(other)
    with pytest.raises(RuntimeError, match=name):
        _REPRODUCTIONS[name]()


def test_span_whitening_probe_refuses_a_changed_spikeinterface(monkeypatch):
    """The first-use probe passes on the installed SI and catches a change."""
    import importlib

    from spyglass.spikesorting.v2._sorting import dispatch

    # ``spikeinterface.preprocessing.whiten`` is also a function name there.
    si_whiten = importlib.import_module("spikeinterface.preprocessing.whiten")

    probe = dispatch._check_span_whitening_matches_spikeinterface
    real = si_whiten.compute_whitening_matrix

    def changed(*args, **kwargs):
        whitening, mean = real(*args, **kwargs)
        return whitening * 2, mean

    probe.cache_clear()
    try:
        probe()
        probe.cache_clear()
        monkeypatch.setattr(si_whiten, "compute_whitening_matrix", changed)
        with pytest.raises(RuntimeError, match="no longer reproduces"):
            _span_whitening_matrix()
    finally:
        probe.cache_clear()
