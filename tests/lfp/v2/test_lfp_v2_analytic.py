import tracemalloc

import h5py
import numpy as np
import pytest


def test_phase_and_power_of_a_sinusoid(v2):
    """Phase is 0 at the lowest point and pi at the peak."""
    times = np.arange(8000) / 1000
    x = 40 * np.cos(2 * np.pi * 8 * times)[:, None]
    analytic = v2.analytic.analytic_signal(x, np.array([[0, 8000]]), 500)
    inner = slice(500, 7500)
    assert np.all(np.isnan(analytic[:500])) and np.all(
        np.isnan(analytic[7500:])
    )
    expected = np.mod(2 * np.pi * 8 * times + np.pi, 2 * np.pi)
    phase = v2.analytic.signal_phase(analytic)[inner, 0]
    apart = np.angle(np.exp(1j * (phase - expected[inner])))
    np.testing.assert_allclose(apart, 0, atol=1e-6)
    assert np.all((phase >= 0) & (phase <= 2 * np.pi))
    peak, lowest = 1000, 1062  # cos is 1 at 1.000 s and -1 at 1.0625 s
    assert phase[peak - 500] == pytest.approx(np.pi, abs=1e-6)
    assert phase[lowest - 500] == pytest.approx(2 * np.pi * 0.996, abs=1e-6)
    power = v2.analytic.signal_power(analytic)[inner, 0]
    np.testing.assert_allclose(power, 1600, rtol=1e-6)


def test_segments_are_transformed_alone(v2, tmp_path):
    """Changing one segment leaves the others, down to a single sample."""
    x = np.random.default_rng(0).normal(size=(3001, 2)).astype(np.float32)
    bounds = np.array([[0, 1000], [1000, 1001], [1001, 3001]])
    first = v2.analytic.analytic_signal(x, bounds, 0)
    np.testing.assert_allclose(first.real, x, atol=1e-6)
    changed = x.copy()
    changed[1001:] *= 50
    with h5py.File(tmp_path / "x.h5", "w") as f:
        second = v2.analytic.analytic_signal(
            f.create_dataset("x", data=changed), bounds, 0
        )
    np.testing.assert_array_equal(first[:1001], second[:1001])


def test_segment_inside_its_margins_is_nan(v2):
    x = np.ones((30, 1))
    bounds = np.array([[0, 9], [9, 30]])
    analytic = v2.analytic.analytic_signal(x, bounds, 5)
    np.testing.assert_array_equal(
        np.isfinite(analytic[:, 0]), np.isin(np.arange(30), np.arange(14, 25))
    )


def test_memory_beyond_the_result_does_not_grow_with_electrodes(v2, tmp_path):
    extra = []
    for n_electrodes in (2, 24):
        with h5py.File(tmp_path / f"{n_electrodes}.h5", "w") as f:
            data = f.create_dataset("x", data=np.ones((200_000, n_electrodes)))
            tracemalloc.start()
            out = v2.analytic.analytic_signal(data, np.array([[0, 200_000]]), 9)
            extra.append(tracemalloc.get_traced_memory()[1] - out.nbytes)
            tracemalloc.stop()
    assert extra[1] < 1.1 * extra[0]
