"""Checks added after the results of version 2 were known, to see how far they can be trusted."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from config import BOOTSTRAP, ECG_FEATS, FEAT_NAMES, MIN_CORR_WINDOWS, RESULTS_DIR, SEED

TARGETS = ["SBP", "DBP"]


def mean_interval(d):
    """Bootstrap 95% interval of the mean over records."""
    rng = np.random.RandomState(SEED)
    means = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(BOOTSTRAP)]
    return np.percentile(means, [2.5, 97.5])


def noise_gain(folds, a, b):
    """MAE of model a minus MAE of model b per test record, on clean and on noisy windows.

    Negative: a is better. "noisy" is the mean over all noise kinds, levels and targets, so
    that there is one test per question. "change" is noisy minus clean: positive means that
    the advantage of a gets smaller under noise.
    """
    table = pd.concat([f["noise_records"] for f in folds])
    rows = {}
    for target in TARGETS:
        err = table.pivot_table(index=["record", "noise", "level", "target"], columns="model",
                                values=target)
        diff = (err[a] - err[b]).reset_index(name="diff")
        clean = diff[diff["noise"] == "none"].groupby("record")["diff"].mean()
        noisy = diff[diff["noise"] != "none"].groupby("record")["diff"].mean()
        for name, d in [("clean", clean), ("noisy", noisy), ("change", noisy - clean)]:
            d = d.to_numpy()
            low, high = mean_interval(d)
            rows[f"{target}, {name}"] = {"mean difference": d.mean(), "95% low": low,
                                         "95% high": high, "records": len(d),
                                         "records below 0": (d < 0).sum(),
                                         "Wilcoxon p": wilcoxon(d).pvalue}
    return pd.DataFrame(rows).T.round(4)


def feature_correlations(data):
    """Spearman correlation of every feature with BP inside each record.

    "by chance" is the absolute correlation after BP is shifted in time against the features.
    Neighbouring windows are alike, so this is far from zero even without any relation.
    """
    rows = []
    for r, w in data.items():
        n = len(w["Y"])
        if n < MIN_CORR_WINDOWS:
            continue
        shifts = [int(n * part) for part in (0.3, 0.4, 0.5, 0.6, 0.7)]
        for i, target in enumerate(TARGETS):
            y = w["Y"][:, i]
            if y.std() == 0:
                continue
            for j, name in enumerate(FEAT_NAMES):
                f = w["F"][:, j]
                if f.std() == 0:
                    continue
                chance = [abs(spearmanr(f, np.roll(y, s))[0]) for s in shifts]
                rows.append({"record": r, "feature": name, "target": target,
                             "rho": spearmanr(f, y)[0], "by chance": np.mean(chance)})
    return pd.DataFrame(rows)


def correlation_table(corr):
    """median rho: a relation that is the same for all people (its sign agrees between records).
    median |rho| above chance: a relation that exists but may differ from person to person."""
    rows = {}
    for (target, name), part in corr.groupby(["target", "feature"], sort=False):
        rho, size = part["rho"].to_numpy(), part["rho"].abs().to_numpy()
        rows[f"{target}, {name}"] = {
            "records": len(rho), "median rho": np.median(rho), "records with rho < 0 %":
            100 * (rho < 0).mean(), "p, rho = 0": wilcoxon(rho).pvalue,
            "median |rho|": np.median(size), "median |rho| by chance": part["by chance"].median(),
            "p, |rho| = chance": wilcoxon(size - part["by chance"].to_numpy()).pvalue}
    return pd.DataFrame(rows).T.round(4)


def plot_correlations(corr):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, target in zip(axes, TARGETS):
        part = corr[corr["target"] == target]
        boxes = ax.boxplot([part.loc[part["feature"] == n, "rho"] for n in FEAT_NAMES],
                           showfliers=False, patch_artist=True)
        for name, box in zip(FEAT_NAMES, boxes["boxes"]):
            box.set_facecolor("tab:orange" if name in ECG_FEATS else "tab:blue")
            box.set_alpha(0.6)
        ax.axhline(0, color="gray", linewidth=1)
        ax.set_xticks(range(1, len(FEAT_NAMES) + 1), FEAT_NAMES, rotation=60, ha="right")
        ax.set_title(f"{target}: correlation inside each record (orange: ECG features)")
        ax.set_ylabel("Spearman rho")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "feature_correlations.png", dpi=150)
    plt.show()
