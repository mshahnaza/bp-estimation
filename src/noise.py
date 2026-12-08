import numpy as np

from config import FEAT_NAMES, FS, NOISE_KINDS, NOISE_LEVELS, NOISE_MAX_WIN, NOISE_TARGETS
from src.dataset import subset
from src.features import noisy_features
from src.preprocessing import bandpass


def add_noise(x, kind, level, rng):
    """Noise scaled to level times the std of the clean window."""
    s, n = x.std(), len(x)
    if level == 0:
        return x
    if kind == "gauss":
        return x + rng.normal(0, level * s, n)
    if kind == "motion":
        # three random sines at 0.5-3 Hz: inside the PPG pass band, so filtering keeps them;
        # sqrt(2/3) makes the std of their sum equal to level * s
        t = np.arange(n) / FS
        noise = sum(np.sin(2 * np.pi * rng.uniform(0.5, 3.0) * t + rng.uniform(0, 2 * np.pi))
                    for _ in range(3))
        return x + noise * level * s * np.sqrt(2 / 3)
    noise = np.zeros(n)
    for _ in range(2):
        length = int(rng.uniform(0.2, 0.5) * FS)
        start = rng.randint(0, n - length)
        noise[start:start + length] += rng.choice([-1, 1]) * 3 * level * s
    return x + noise


def noisy_record(w, idx, kinds, levels, targets, rng):
    """Some windows of a record with noise added to PPG or to both signals, then filtered
    again and the features recomputed, as a device would do it."""
    out = subset(w, idx)
    X = out["X"].copy()
    F = np.empty((len(idx), len(FEAT_NAMES)))
    for i in range(len(idx)):
        e, p = X[i, :, 0], X[i, :, 1]
        if targets[i] == "both":
            e = bandpass(add_noise(e, kinds[i], levels[i], rng), 0.5, 40)
        p = bandpass(add_noise(p, kinds[i], levels[i], rng), 0.5, 8)
        X[i, :, 0], X[i, :, 1] = e, p
        F[i] = noisy_features(e, p)
    out["X"], out["F"] = X, F
    return out


def noise_conditions():
    """Level 0 is shared by all curves: the clean windows filtered a second time."""
    return [("none", 0.0, "both")] + [(kind, level, target) for target in NOISE_TARGETS
                                      for kind in NOISE_KINDS for level in NOISE_LEVELS if level > 0]


def noisy_test_data(data, records, kind, level, target, seed):
    """At most NOISE_MAX_WIN windows per test record, taken evenly, to keep the test fast."""
    rng = np.random.RandomState(seed)
    out = {}
    for r in records:
        n = len(data[r]["Y"])
        idx = np.unique(np.linspace(0, n - 1, min(n, NOISE_MAX_WIN)).astype(int))
        m = len(idx)
        out[r] = noisy_record(data[r], idx, [kind] * m, [level] * m, [target] * m, rng)
    return out


def augmented_data(data, records, seed):
    """Noisy copies of half of the train windows, with random kind, level and target."""
    rng = np.random.RandomState(seed)
    out = {}
    for r in records:
        n = len(data[r]["Y"])
        idx = np.sort(rng.choice(n, n // 2, replace=False))
        if len(idx):
            m = len(idx)
            out[r] = noisy_record(data[r], idx, rng.choice(NOISE_KINDS, m), rng.uniform(0, 1, m),
                                  rng.choice(NOISE_TARGETS, m), rng)
    return out
