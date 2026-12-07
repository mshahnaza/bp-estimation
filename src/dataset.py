import json

import numpy as np
from sklearn.preprocessing import StandardScaler

from config import (DATA_DIR, FS, MAX_WIN, N_FOLDS, RAW_DIR, SPLIT_SEED, STEP, TRAIN_FRAC, VAL_FRAC,
                    WIN, WINDOWS_DIR)
from src.features import get_features
from src.preprocessing import clean, get_labels

SPLIT_FILE = DATA_DIR / "split.json"
KEYS = ["X", "F", "Y", "T"]


def make_windows(rec):
    ecg, ppg, abp, bad = clean(rec)
    X, F, Y, T = [], [], [], []
    for s in range(0, len(abp) - WIN, STEP):
        e, p, a = ecg[s:s + WIN], ppg[s:s + WIN], abp[s:s + WIN]
        if bad[s:s + WIN].any() or np.std(p) < 1e-3 or np.std(e) < 1e-3:
            continue
        y = get_labels(a)
        if y is None:
            continue
        f = get_features(e, p)
        if f is None:
            continue
        X.append(np.stack([e, p], axis=1))
        F.append(f)
        Y.append(y)
        T.append(s / FS)
    return X, F, Y, T


def record_windows(rid, force=False):
    """Windows of one record: X (ECG, PPG), F (features), Y (SBP, DBP), T (start time, s)."""
    path = WINDOWS_DIR / f"{rid}.npz"
    if path.exists() and not force:
        z = np.load(path)
        return {key: z[key] for key in KEYS}

    z = np.load(RAW_DIR / f"{rid}.npz")
    X, F, Y, T = [], [], [], []
    offset = 0.0
    # segments are joined one after another on a single time axis
    for key in z.files:
        Xs, Fs, Ys, Ts = make_windows(z[key])
        X += Xs
        F += Fs
        Y += Ys
        T += [offset + t for t in Ts]
        offset += len(z[key]) / FS
    w = {"X": np.array(X, dtype="float32").reshape(-1, WIN, 2),
         "F": np.array(F).reshape(-1, 6), "Y": np.array(Y).reshape(-1, 2), "T": np.array(T)}
    if len(w["X"]) > MAX_WIN:
        keep = np.linspace(0, len(w["X"]) - 1, MAX_WIN).astype(int)
        w = {key: v[keep] for key, v in w.items()}
    np.savez_compressed(path, **w)
    return w


def build_windows(records, force=False):
    data = {}
    for rid in records:
        w = record_windows(rid, force)
        if len(w["X"]):
            data[rid] = w
    n = [len(w["X"]) for w in data.values()]
    print(f"{len(data)} of {len(records)} records have windows, {sum(n)} windows, "
          f"{min(n)} to {max(n)} per record")
    return data


def split_records(record_ids):
    ids = sorted(record_ids)
    np.random.RandomState(SPLIT_SEED).shuffle(ids)
    n_train, n_val = int(TRAIN_FRAC * len(ids)), int(VAL_FRAC * len(ids))
    return {"train": ids[:n_train], "val": ids[n_train:n_train + n_val],
            "test": ids[n_train + n_val:]}


def make_split(data):
    split = split_records(data)
    SPLIT_FILE.write_text(json.dumps(split, indent=2))
    return split


def cv_splits(record_ids):
    """Patient-wise folds: each record is in the test part of exactly one fold."""
    ids = sorted(record_ids)
    perm = list(np.random.RandomState(SPLIT_SEED).permutation(ids))
    n_val = max(1, int(VAL_FRAC * len(ids)))
    splits = []
    for test in np.array_split(np.array(perm), N_FOLDS):
        rest = [r for r in perm if r not in test]
        splits.append({"train": rest[n_val:], "val": rest[:n_val], "test": list(test)})
    return splits


def prepare(data, split):
    """Join the windows of each part and normalize them with train statistics."""
    ds = {key: {} for key in KEYS + ["groups"]}
    for part, names in split.items():
        for key in KEYS:
            ds[key][part] = np.concatenate([data[r][key] for r in names])
        ds["groups"][part] = np.concatenate([[r] * len(data[r]["Y"]) for r in names])

    ds["x_mean"] = ds["X"]["train"].mean(axis=(0, 1))
    ds["x_std"] = ds["X"]["train"].std(axis=(0, 1))
    ds["scaler"] = StandardScaler().fit(ds["F"]["train"])
    ds["y_mean"] = ds["Y"]["train"].mean(axis=0)
    ds["y_std"] = ds["Y"]["train"].std(axis=0)

    ds["Xn"] = {part: normalize_signals(ds, x) for part, x in ds["X"].items()}
    ds["Fn"] = {part: ds["scaler"].transform(f) for part, f in ds["F"].items()}
    ds["train_ids"] = list(split["train"])
    print({part: (len(split[part]), len(ds["Y"][part])) for part in split}, "(records, windows)")
    return ds


def normalize_signals(ds, X):
    return ((X - ds["x_mean"]) / ds["x_std"]).astype("float32")
