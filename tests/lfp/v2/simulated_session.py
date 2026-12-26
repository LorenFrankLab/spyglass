"""Simulated hippocampal recordings with known events and artifacts.

What an electrode records depends on its layer, as in Buzsaki 2015 (Hippocampus
25:1073) and Liu et al. 2022 (Nature Comm. 13:6000). Two brain events can look
like artifacts, because they are large on a few electrodes: sharp waves in the
radiatum, and dentate spikes (Bragin et al. 1995, J Neurophysiol 73:1691).
Muscle bursts have power in the ripple band, and can look like ripples.
"""

from dataclasses import dataclass

import numpy as np

RATE = 30_000
SATURATION_UV = 6000.0
# How many of 16 electrodes are in each layer. Most aim for the CA1 cells.
LAYERS = {"pyramidal": 10, "radiatum": 3, "dentate": 2, "cortex": 1}


@dataclass(frozen=True)
class SimulatedSession:
    """A recording, the same recording without damage, and what is in it.

    Times are in seconds, and intervals are rows of start and stop.

    Attributes
    ----------
    times : np.ndarray, shape (n_samples,)
        Timestamps, without those of the gaps.
    uv : np.ndarray, shape (n_samples, n_electrodes)
        The recording in microvolts, with artifacts and gaps.
    clean_uv : np.ndarray, shape (n_all_samples, n_electrodes)
        The recording before artifacts were added and gaps were cut.
    layers : np.ndarray, shape (n_electrodes,)
        Name of the layer of each electrode.
    ripples, dentate_spikes, gaps : np.ndarray, shape (n, 2)
        Intervals of each.
    artifacts : dict[str, np.ndarray]
        Intervals of the artifacts of each kind:

        - "jump": a jump and slow return on every electrode.
        - "on a ripple": the same, during a ripple.
        - "one electrode": the same, on ``noisy_electrode`` only.
        - "large muscle": a burst on every electrode, above the background.
        - "small muscle": the same, but no larger than the background.
    noisy_electrode : int
        Column of the artifacts that are on one electrode.
    """

    times: np.ndarray
    uv: np.ndarray
    clean_uv: np.ndarray
    layers: np.ndarray
    ripples: np.ndarray
    dentate_spikes: np.ndarray
    gaps: np.ndarray
    artifacts: dict[str, np.ndarray]
    noisy_electrode: int


# ---------------------------------- Shapes ----------------------------------


def _colored(rng, n_time, density):
    """Complex Gaussian noise with a given power density over frequency.

    The real part has an SD of 1. A turn of the complex phase shifts the phase
    of the real part.
    """
    frequency = np.fft.fftfreq(n_time, 1 / RATE)
    amplitude = np.zeros(n_time)
    is_used = frequency >= 0.5
    amplitude[is_used] = np.sqrt(density(frequency[is_used]))
    noise = rng.standard_normal((2, n_time))
    x = np.fft.ifft(amplitude * (noise[0] + 1j * noise[1]))
    return x / x.real.std()


def _falloff(knee_hz, exponent):
    """Power that falls as 1/f^exponent above a knee and is flat below."""
    return lambda f: 1 / (knee_hz**exponent + f**exponent)


def _peak(center_hz, log_width):
    """Power around one frequency."""
    return lambda f: np.exp(-0.5 * (np.log(f / center_hz) / log_width) ** 2)


def _around(n_time, center, half_width):
    """Samples around a time in seconds, and their distance from it."""
    start = max(0, int((center - half_width) * RATE))
    stop = min(n_time, int((center + half_width) * RATE))
    return slice(start, stop), np.arange(start, stop) / RATE - center


def _bell(t, width):
    return np.exp(-0.5 * (t / width) ** 2)


def _lognormal(rng, median, spread, size=None):
    return np.exp(rng.normal(np.log(median), spread, size))


# ----------------------------------- Brain -----------------------------------


def _layer_gains(rng, layers):
    """Size of each event on each electrode, and the phase of theta.

    The sharp wave changes sign below the cell layer and is largest in the
    radiatum. Ripples are largest among the cells. Theta turns by up to half a
    cycle from the cells to the dentate gyrus.
    """
    n = len(layers)
    gains = {
        name: np.array([by_layer[layer] for layer in layers])
        for name, by_layer in {
            "wave": dict(
                pyramidal=0.8, radiatum=-3.5, dentate=-0.6, cortex=0.1
            ),
            "ripple": dict(pyramidal=1, radiatum=0.4, dentate=0.2, cortex=0.1),
            "spike": dict(pyramidal=0.1, radiatum=-0.1, dentate=1, cortex=0),
            "theta": dict(pyramidal=1, radiatum=1.3, dentate=1.6, cortex=0.5),
        }.items()
    }
    gains = {k: v * _lognormal(rng, 1, 0.35, n) for k, v in gains.items()}
    # Tetrodes in the cell layer sit on both sides of where the wave turns.
    is_cells = layers == "pyramidal"
    gains["wave"][is_cells] *= rng.uniform(-0.6, 1.4, is_cells.sum())
    turn = dict(pyramidal=0, radiatum=0.5, dentate=1, cortex=0)
    phase = np.pi * np.array([turn[layer] for layer in layers])
    return gains, phase + rng.normal(0, 0.2, n)


def _background(rng, layers, theta_gain, theta_phase, running):
    """1/f noise that the electrodes share in part, and theta."""
    n_time, n = len(running), len(layers)
    knee_hz, exponent = rng.uniform(8, 20), rng.uniform(1.8, 2.4)
    shared = _colored(rng, n_time, _falloff(knee_hz, exponent)).real
    # The second harmonic makes the wave asymmetric.
    theta = _colored(rng, n_time, _peak(8, 0.12)) * (0.35 + 0.9 * running)
    x = np.empty((n_time, n), dtype=np.float32)
    for i in range(n):
        share = rng.uniform(0.5, 0.95) if layers[i] != "cortex" else 0.1
        density = _falloff(knee_hz, exponent + rng.normal(0, 0.2))
        own = _colored(rng, n_time, density).real
        wave = theta * np.exp(1j * theta_phase[i])
        wave = wave.real + 0.15 * (wave**2).real
        x[:, i] = np.sqrt(share) * shared + np.sqrt(1 - share) * own
        x[:, i] += theta_gain[i] * wave
    return x


def _ripple_times(rng, start, stop):
    """Centers with irregular intervals, one in five soon after the last."""
    centers, now = [], start
    while True:
        is_pair = len(centers) > 0 and rng.random() < 0.2
        now += (
            rng.uniform(0.12, 0.2) if is_pair else 0.6 + _lognormal(rng, 1, 0.7)
        )
        if now > stop:
            return np.array(centers)
        centers.append(now)


def _add_ripples(rng, x, centers, wave_gain, ripple_gain):
    """Add ripples and their sharp waves, whose sizes go together."""
    durations = np.clip(_lognormal(rng, 0.07, 0.35, len(centers)), 0.03, 0.2)
    for center, duration in zip(centers, durations):
        part, t = _around(len(x), center, 0.3)
        size = rng.normal()
        ripple_size = 0.6 * np.exp(0.4 * size)
        wave_size = np.exp(0.5 * (0.6 * size + 0.8 * rng.normal()))
        # The frequency drops by some 10% from the start to the end.
        hz = rng.uniform(150, 200)
        ripple = np.cos(2 * np.pi * hz * (t - 0.05 * t**2 / duration))
        ripple = ripple_size * ripple * _bell(t, duration / 4)
        wave = wave_size * _bell(t, rng.uniform(0.015, 0.03))
        x[part] += np.outer(ripple, ripple_gain) + np.outer(wave, wave_gain)
    return centers + np.outer([-0.5, 0.5], durations)


def _add_dentate_spikes(rng, x, centers, gain):
    """Add spikes of some 2 to 4 mV in the dentate that last under 30 ms."""
    for center in centers:
        part, t = _around(len(x), center, 0.1)
        x[part] += np.outer(rng.uniform(15, 28) * _bell(t, 0.006), gain)
    return centers + np.outer([-0.015, 0.015], np.ones(len(centers)))


# --------------------------------- Artifacts ---------------------------------


def _add_jumps(rng, x, onsets, electrodes=slice(None)):
    """Add jumps that decay over some tens of ms."""
    stops = []
    for onset in onsets:
        part, t = _around(len(x), onset + 0.5, 0.5)
        t = t + 0.5
        decay = rng.uniform(0.02, 0.05)
        jump = (1 - np.exp(-t / rng.uniform(0.001, 0.008))) * np.exp(-t / decay)
        size = np.exp(rng.uniform(np.log(8), np.log(30)))
        gain = size / jump.max() * rng.uniform(0.7, 1.3, x.shape[1])
        x[part, electrodes] += np.outer(jump, gain)[:, electrodes]
        stops.append(onset + 4 * decay)
    return np.array([onsets, stops])


def _add_muscle(rng, x, centers, low, high):
    """Add bursts whose SD at the peak is between two sizes."""
    width = 0.04
    for center in centers:
        part, t = _around(len(x), center, 4 * width)
        burst = _colored(rng, len(t), _peak(200, 0.6)).real
        burst = rng.uniform(low, high) * burst * _bell(t, width)
        x[part] += np.outer(burst, rng.uniform(0.7, 1.3, x.shape[1]))
    return centers + np.outer([-2, 2], np.full(len(centers), width))


def _spread_out(rng, n, start, stop, events):
    """Draw times 2 s from each other and 0.4 s from the given events."""
    chosen = []
    for time in rng.permutation(np.arange(start, stop, 0.05)):
        others = np.array(chosen + [np.inf])
        if (
            np.abs(events - time).min() > 0.4
            and np.abs(others - time).min() > 2
        ):
            chosen.append(time)
        if len(chosen) == n:
            return np.array(chosen)
    raise ValueError(f"{n} events do not fit between {start} and {stop} s")


def simulate_session(seed, *, duration_s=120.0, start_s=0.0):
    """Simulate 16 electrodes at 30 kHz: a run of 20 s, and then rest.

    There are ripples, dentate spikes, artifacts and gaps during rest. Sizes
    are in units of the spread of each electrode, 100 to 180 uV. They were
    chosen to resemble the LFP of 7 animals, and compared with 7 others.

    Parameters
    ----------
    seed : int
        Seed of the random numbers.
    duration_s : float, optional
        Length in seconds, at least 100.
    start_s : float, optional
        Time of the first sample.

    Returns
    -------
    SimulatedSession
    """
    rng = np.random.default_rng(seed)
    layers = rng.permutation(np.repeat(list(LAYERS), list(LAYERS.values())))
    gains, theta_phase = _layer_gains(rng, layers)
    times = np.arange(int(duration_s * RATE)) / RATE
    running = 1 / (1 + np.exp((times - 20) / 0.3))
    x = _background(rng, layers, gains["theta"], theta_phase, running)

    rest = 22.0, duration_s - 2
    centers = _ripple_times(rng, *rest)
    ripples = _add_ripples(rng, x, centers, gains["wave"], gains["ripple"])
    drawn = _spread_out(rng, 30, *rest, centers)
    spikes = _add_dentate_spikes(rng, x, drawn[:7], gains["spike"])
    scale = rng.uniform(100, 180, len(layers)).astype(np.float32)
    clean_uv = np.clip(x * scale, -SATURATION_UV, SATURATION_UV)

    noisy = int(rng.choice(np.flatnonzero(layers == "pyramidal")))
    artifacts = {
        "jump": _add_jumps(rng, x, drawn[7:12]),
        "on a ripple": _add_jumps(rng, x, centers[5::20]),
        "one electrode": _add_jumps(rng, x, drawn[12:17], [noisy]),
        "large muscle": _add_muscle(rng, x, drawn[17:22], 3, 8),
        "small muscle": _add_muscle(rng, x, drawn[22:27], 0.7, 1.2),
    }
    x *= scale
    np.clip(x, -SATURATION_UV, SATURATION_UV, out=x)

    # Whole milliseconds, so that the LFP has the same samples as without gaps.
    starts, n_lost = np.round(drawn[27:30] * 1000), np.array([2, 10, 300])
    gaps = np.array([starts, starts + n_lost]) / 1000
    kept = np.ones(len(x), dtype=bool)
    for start, stop in np.round(gaps.T * RATE).astype(int):
        kept[start:stop] = False
    return SimulatedSession(
        times=start_s + times[kept],
        uv=x[kept],
        clean_uv=clean_uv,
        layers=layers,
        ripples=start_s + ripples.T,
        dentate_spikes=start_s + spikes.T,
        gaps=start_s + gaps.T,
        artifacts={k: start_s + v.T for k, v in artifacts.items()},
        noisy_electrode=noisy,
    )
