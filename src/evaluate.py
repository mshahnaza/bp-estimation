import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from config import FS, NETWORKS, RAW_DIR, RESULTS_DIR
from src.features import get_features
from src.models import make_inputs
from src.preprocessing import bandpass

TARGETS = ["SBP", "DBP"]


def save(table, name):
    table.to_csv(RESULTS_DIR / f"{name}.csv")
    return table


def mae(y, pred):
    return np.abs(pred - y).mean(axis=0)


def mae_table(y, preds):
    rows = {name: mae(y, p) for name, p in preds.items()}
    return pd.DataFrame(rows, index=["MAE SBP", "MAE DBP"]).T.round(2)


def per_patient_table(y, groups, preds):
    rows = []
    for r in dict.fromkeys(groups):
        m = groups == r
        row = {"record": r, "windows": int(m.sum()),
               "true SBP": y[m, 0].mean(), "true DBP": y[m, 1].mean()}
        for name, p in preds.items():
            row[f"{name} SBP"], row[f"{name} DBP"] = mae(y[m], p[m])
        rows.append(row)
    return pd.DataFrame(rows).set_index("record").round(1)


def bland_altman(y, preds, title, file):
    """Bias and 95% limits of agreement of predicted minus true BP, with plots."""
    rows = {}
    fig, axes = plt.subplots(len(preds), 2, figsize=(11, 4 * len(preds)), squeeze=False)
    for i, (name, p) in enumerate(preds.items()):
        for j, target in enumerate(TARGETS):
            diff, avg = p[:, j] - y[:, j], (p[:, j] + y[:, j]) / 2
            bias, sd = diff.mean(), diff.std()
            rows[f"{name}, {target}"] = [bias, bias - 1.96 * sd, bias + 1.96 * sd]
            ax = axes[i, j]
            ax.scatter(avg, diff, s=3, alpha=0.3)
            for value, style in zip(rows[f"{name}, {target}"], ["-", "--", "--"]):
                ax.axhline(value, color="red", linestyle=style)
            ax.set_title(f"{name}, {target}")
            ax.set_xlabel("mean of true and predicted, mmHg")
            ax.set_ylabel("predicted - true, mmHg")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{file}.png", dpi=150)
    plt.show()
    return pd.DataFrame(rows, index=["bias", "lower LoA", "upper LoA"]).T.round(2)


def ms_per_call(fn, n=100):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000


def timing_table(ds, networks):
    """Processing time of one 5 s window on the CPU of this machine."""
    e, p = ds["X"]["test"][0, :, 0], ds["X"]["test"][0, :, 1]
    rows = {"filtering ECG+PPG": ms_per_call(lambda: (bandpass(e, 0.5, 40), bandpass(p, 0.5, 8))),
            "feature extraction": ms_per_call(lambda: get_features(e, p))}
    with tf.device("/CPU:0"):
        for name, model in networks.items():
            x = make_inputs(ds["Xn"]["test"][:1], ds["Fn"]["test"][:1], **NETWORKS[name])
            fn = tf.function(lambda x, model=model: model(x, training=False))
            rows[f"{name} ({model.count_params()} parameters)"] = ms_per_call(lambda: fn(x))
    return pd.DataFrame({"ms per window": rows}).round(2)


def plot_segment(record_id, seconds=10):
    z = np.load(RAW_DIR / f"{record_id}.npz")
    seg = z[z.files[0]][:seconds * FS]
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    for i, name in enumerate(["ECG", "PPG", "ABP"]):
        axes[i].plot(np.arange(len(seg)) / FS, seg[:, i])
        axes[i].set_ylabel(name)
    axes[-1].set_xlabel("time, s")
    plt.show()


def plot_labels(ds):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    for i, name in enumerate(TARGETS):
        axes[i].hist(ds["Y"]["train"][:, i], 40)
        axes[i].set_title(f"{name}, train windows (mmHg)")
    fig.savefig(RESULTS_DIR / "train_labels.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_training_curves(histories):
    fig, axes = plt.subplots(1, len(histories), figsize=(11, 3.5), squeeze=False)
    for ax, (name, history) in zip(axes[0], histories.items()):
        ax.plot(history["loss"], label="train")
        ax.plot(history["val_loss"], label="val")
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.set_ylabel("Huber loss")
        ax.legend()
    fig.savefig(RESULTS_DIR / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.show()
