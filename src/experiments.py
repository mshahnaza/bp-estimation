import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow import keras

from config import CAL_SEC, CV_DIR, FS, NETWORKS, NOISE_KINDS, NOISE_LEVELS, RESULTS_DIR, WIN
from src.dataset import cv_splits, normalize_signals, prepare
from src.evaluate import mae
from src.features import get_features
from src.preprocessing import bandpass
from src.train import predict_network, run_split


def add_noise(x, kind, level, rng):
    """Noise scaled to level times the std of the clean window."""
    s, n = x.std(), len(x)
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


def noisy_windows(ds, kind, level, rng):
    """Add noise to the test windows, filter again and recompute the features, as a device would.

    If the features cannot be computed, the train mean is used.
    """
    X = ds["X"]["test"]
    Xn = np.empty_like(X)
    F = np.tile(ds["F"]["train"].mean(axis=0), (len(X), 1))
    failed = 0
    for i in range(len(X)):
        e = bandpass(add_noise(X[i, :, 0], kind, level, rng), 0.5, 40)
        p = bandpass(add_noise(X[i, :, 1], kind, level, rng), 0.5, 8)
        Xn[i, :, 0], Xn[i, :, 1] = e, p
        f = get_features(e, p)
        if f is None:
            failed += 1
        else:
            F[i] = f
    return normalize_signals(ds, Xn), ds["scaler"].transform(F), failed / len(X)


def noise_results(ds, networks, folder, seed, force=False):
    path = folder / "noise.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    rows = []
    for kind in NOISE_KINDS:
        for j, level in enumerate(NOISE_LEVELS):
            # level 0 goes through the same refiltering, so every curve starts from the same point
            rng = np.random.RandomState(seed * 1000 + j)
            Xn, Fn, failed = noisy_windows(ds, kind, level, rng)
            for name, model in networks.items():
                err = mae(ds["Y"]["test"], predict_network(name, model, ds, Xn, Fn))
                rows.append({"noise": kind, "level": level, "model": name, "MAE SBP": err[0],
                             "MAE DBP": err[1], "failed features %": 100 * failed})
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    return table


def run_cv(data, force=False):
    """Patient-wise cross-validation: all models and the noise test on every fold."""
    folds = []
    for k, split in enumerate(cv_splits(data)):
        print(f"fold {k}")
        ds = prepare(data, split)
        folder = CV_DIR / f"fold{k}"
        networks, _, preds = run_split(ds, folder, force)
        noise = noise_results(ds, networks, folder, seed=k, force=force)
        folds.append({"y": ds["Y"]["test"], "groups": ds["groups"]["test"], "T": ds["T"]["test"],
                      "preds": preds, "noise": noise})
        keras.backend.clear_session()
    return folds


def cv_table(folds):
    """MAE as mean +- std over folds, and MAE over all test windows of all folds."""
    rows = {}
    for name in folds[0]["preds"]:
        per_fold = np.array([mae(f["y"], f["preds"][name]) for f in folds])
        pooled = mae(np.concatenate([f["y"] for f in folds]),
                     np.concatenate([f["preds"][name] for f in folds]))
        rows[name] = [f"{m:.2f} +- {s:.2f}" for m, s in zip(per_fold.mean(0), per_fold.std(0))]
        rows[name] += [f"{v:.2f}" for v in pooled]
    return pd.DataFrame(rows, index=["SBP, folds", "DBP, folds", "SBP, pooled",
                                     "DBP, pooled"]).T


def pooled(folds, name):
    return np.concatenate([f["preds"][name] for f in folds])


def calibration_table(folds):
    """Remove each test patient's mean offset, measured on the first CAL_SEC seconds.

    Errors are measured only on windows after that time, with and without the correction.
    For the mean baseline the corrected prediction is simply the patient's own mean BP
    over the calibration period, which is the fair reference for calibrated models.
    """
    rows = {}
    for name in folds[0]["preds"]:
        raw, cal = [], []
        n_patients = 0
        for f in folds:
            y, p = f["y"], f["preds"][name]
            for r in dict.fromkeys(f["groups"]):
                idx = np.where(f["groups"] == r)[0]
                t = f["T"][idx]
                c, rest = idx[t + WIN / FS <= CAL_SEC], idx[t >= CAL_SEC]
                if len(c) < 3 or len(rest) < 5:
                    continue
                offset = (y[c] - p[c]).mean(axis=0)
                raw.append(np.abs(p[rest] - y[rest]))
                cal.append(np.abs(p[rest] + offset - y[rest]))
                n_patients += 1
        rows[name] = np.concatenate([np.concatenate(raw).mean(0), np.concatenate(cal).mean(0)])
    print(f"{n_patients} patients have enough windows before and after {CAL_SEC} s")
    return pd.DataFrame(rows, index=["SBP no calibration", "DBP no calibration",
                                     "SBP calibrated", "DBP calibrated"]).T.round(2)


def noise_summary(folds):
    table = pd.concat([f["noise"] for f in folds])
    return table.groupby(["noise", "level", "model"], sort=False).mean().round(2).reset_index()


def plot_noise(summary):
    fig, axes = plt.subplots(2, len(NOISE_KINDS), figsize=(14, 7), sharey="row")
    for j, kind in enumerate(NOISE_KINDS):
        for name in NETWORKS:
            rows = summary[(summary["noise"] == kind) & (summary["model"] == name)]
            for i, target in enumerate(["SBP", "DBP"]):
                axes[i, j].plot(rows["level"], rows[f"MAE {target}"], marker="o", label=name)
                axes[i, j].set_title(f"{kind}, {target}")
                axes[i, j].set_xlabel("noise level (share of signal std)")
                axes[i, j].set_ylabel("MAE, mmHg")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "noise_robustness.png", dpi=150)
    plt.show()


def plot_noise_examples(ds, level=0.5):
    p = ds["X"]["test"][0, :, 1]
    t = np.arange(len(p)) / FS
    rng = np.random.RandomState(0)
    fig, axes = plt.subplots(len(NOISE_KINDS), 1, figsize=(12, 7), sharex=True)
    for ax, kind in zip(axes, NOISE_KINDS):
        ax.plot(t, p, label="clean PPG")
        ax.plot(t, bandpass(add_noise(p, kind, level, rng), 0.5, 8), alpha=0.8,
                label=f"{kind}, level {level}")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("time, s")
    fig.savefig(RESULTS_DIR / "noise_examples.png", dpi=150)
    plt.show()
