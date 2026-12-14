import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from tensorflow import keras

from config import (CONFIGS, CV_DIR, FS, NOISE_KINDS, NOISE_TARGETS, PPG_FEATS, RESULTS_DIR,
                    SETTINGS)
from src.dataset import cv_splits, make_part, prepare, set_base
from src.evaluate import mae
from src.noise import add_noise, augmented_data, noise_conditions, noisy_test_data
from src.preprocessing import bandpass
from src.train import predict_all, run_fold


def run_cv(data, config_names, with_noise=True, force=False):
    """Patient-wise cross-validation of some configs in both settings.

    Returns results[setting][config]: one dict per fold with the test labels, predictions,
    training histories and the noise test.
    """
    results = {s: {c: [] for c in config_names} for s in SETTINGS}
    for k, split in enumerate(cv_splits(data)):
        print(f"fold {k}")
        aug, noisy = None, {}
        for setting in SETTINGS:
            ds = prepare(data, split, setting)
            for c in config_names:
                cfg = CONFIGS[c]
                if cfg["augment"]:
                    if aug is None:
                        aug = augmented_data(data, split["train"], seed=k)
                    ds["parts"]["train_aug"] = set_base(ds, make_part(aug, list(aug), setting))
                folder = CV_DIR / setting / c / f"fold{k}"
                models, histories, preds = run_fold(ds, cfg, folder, force)
                test = ds["parts"]["test"]
                fold = {"y": test["Y"], "groups": test["groups"], "preds": preds,
                        "histories": histories}
                if with_noise:
                    fold["noise"], fold["noise_records"] = noise_results(
                        data, split, ds, models, cfg, folder, k, noisy, force)
                results[setting][c].append(fold)
                keras.backend.clear_session()
    return results


def noise_results(data, split, ds, models, cfg, folder, k, noisy, force=False):
    """MAE of every model on the noisy test windows, over all windows and per record.

    noisy keeps the noisy windows of this fold, so they are made once and shared by both
    settings and all configs.
    """
    path, records_path = folder / "noise.csv", folder / "noise_records.csv"
    if path.exists() and records_path.exists() and not force:
        return pd.read_csv(path), pd.read_csv(records_path, dtype={"record": str})
    rows, record_rows = [], []
    for j, (kind, level, target) in enumerate(noise_conditions()):
        if (kind, level, target) not in noisy:
            noisy[kind, level, target] = noisy_test_data(data, split["test"], kind, level, target,
                                                         seed=1000 * k + j)
        part = set_base(ds, make_part(noisy[kind, level, target], split["test"], ds["setting"]))
        failed = np.isnan(part["F"])
        for name, p in predict_all(models, ds, part, cfg).items():
            err = mae(part["Y"], p)
            rows.append({"noise": kind, "level": level, "target": target, "model": name,
                         "MAE SBP": err[0], "MAE DBP": err[1],
                         "PPG features failed %": 100 * failed[:, 0].mean(),
                         "ECG features failed %": 100 * failed[:, len(PPG_FEATS)].mean()})
            for r in dict.fromkeys(part["groups"]):
                m = part["groups"] == r
                err = mae(part["Y"][m], p[m])
                record_rows.append({"record": r, "noise": kind, "level": level, "target": target,
                                    "model": name, "SBP": err[0], "DBP": err[1]})
    table, records = pd.DataFrame(rows), pd.DataFrame(record_rows)
    table.to_csv(path, index=False)
    records.to_csv(records_path, index=False)
    return table, records


def cv_table(folds):
    """MAE as mean +- std over folds, and MAE over all test windows of all folds."""
    rows = {}
    for name in folds[0]["preds"]:
        per_fold = np.array([mae(f["y"], f["preds"][name]) for f in folds])
        rows[name] = [f"{m:.2f} +- {s:.2f}" for m, s in zip(per_fold.mean(0), per_fold.std(0))]
        rows[name] += [f"{v:.2f}" for v in mae(pooled_y(folds), pooled(folds, name))]
    return pd.DataFrame(rows, index=["SBP, folds", "DBP, folds", "SBP, pooled",
                                     "DBP, pooled"]).T


def pooled(folds, name):
    return np.concatenate([f["preds"][name] for f in folds])


def pooled_y(folds):
    return np.concatenate([f["y"] for f in folds])


def ablation_table(results, setting):
    """Pooled MAE, SBP / DBP, of every model for every config."""
    rows = {}
    for c, folds in results[setting].items():
        rows[c] = {name: "{:.2f} / {:.2f}".format(*mae(pooled_y(folds), pooled(folds, name)))
                   for name in folds[0]["preds"]}
    return pd.DataFrame(rows).T


def fusion_gain(folds, a, b):
    """MAE of model a minus MAE of model b per test record: negative means a is better.

    Records are the independent units here, not windows, so the Wilcoxon signed-rank test
    is run on the per-record differences.
    """
    y, groups = pooled_y(folds), np.concatenate([f["groups"] for f in folds])
    pa, pb = pooled(folds, a), pooled(folds, b)
    diff = np.array([mae(y[groups == r], pa[groups == r]) - mae(y[groups == r], pb[groups == r])
                     for r in dict.fromkeys(groups)])
    rows = {}
    for i, target in enumerate(["SBP", "DBP"]):
        d = diff[:, i]
        rows[target] = {"mean difference": d.mean(), "std": d.std(),
                        "records where a is better": f"{(d < 0).sum()} of {len(d)}",
                        "Wilcoxon p": wilcoxon(d).pvalue}
    return pd.DataFrame(rows).T


def noise_summary(folds):
    table = pd.concat([f["noise"] for f in folds])
    keys = ["noise", "level", "target", "model"]
    return table.groupby(keys, sort=False).mean(numeric_only=True).round(2).reset_index()


def plot_noise(summary, title, file):
    """MAE against noise level. Every curve starts from the shared level 0 point."""
    models = list(summary["model"].unique())
    rows = [(t, target) for t in NOISE_TARGETS for target in ["SBP", "DBP"]]
    fig, axes = plt.subplots(len(rows), len(NOISE_KINDS), figsize=(15, 3.2 * len(rows)),
                             sharey="row", squeeze=False)
    clean = summary[summary["noise"] == "none"]
    for i, (t, target) in enumerate(rows):
        for j, kind in enumerate(NOISE_KINDS):
            ax = axes[i, j]
            for name in models:
                part = summary[(summary["noise"] == kind) & (summary["target"] == t) &
                               (summary["model"] == name)]
                part = pd.concat([clean[clean["model"] == name], part])
                style = "--" if name in ("Mean baseline", "Calibration only") else "-"
                ax.plot(part["level"], part[f"MAE {target}"], style, marker="o", label=name)
            ax.set_title(f"{kind} on {'PPG only' if t == 'ppg' else 'ECG and PPG'}, {target}")
            ax.set_xlabel("noise level (share of signal std)")
            ax.set_ylabel("MAE, mmHg")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{file}.png", dpi=150)
    plt.show()


def plot_noise_examples(data, level=0.5):
    w = next(iter(data.values()))
    p = w["X"][0, :, 1]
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
