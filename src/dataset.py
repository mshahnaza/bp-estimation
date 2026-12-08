import numpy as np
from sklearn.preprocessing import StandardScaler

from config import (BASIC_FEATS, CAL_SEC, FEAT_NAMES, FS, MAX_WIN, MIN_CAL_WINDOWS,
                    MIN_LATER_WINDOWS, N_FOLDS, PPG_FEATS, RAW_DIR, SPLIT_SEED, STEP, VAL_FRAC, WIN,
                    WINDOWS_DIR)
from src.features import get_features
from src.preprocessing import clean, get_labels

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
        # windows saved with other features are made again
        if "names" in z.files and list(z["names"]) == FEAT_NAMES:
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
         "F": np.array(F).reshape(-1, len(FEAT_NAMES)), "Y": np.array(Y).reshape(-1, 2),
         "T": np.array(T)}
    if len(w["X"]) > MAX_WIN:
        keep = np.linspace(0, len(w["X"]) - 1, MAX_WIN).astype(int)
        w = {key: v[keep] for key, v in w.items()}
    np.savez_compressed(path, names=FEAT_NAMES, **w)
    return w


def add_calibration(w):
    """The first CAL_SEC seconds of a record stand for a cuff measurement at the start.

    Ycal and Fcal are the mean BP and features of those windows; "later" marks the windows
    after them, the only ones used in the calibrated setting.
    """
    t0 = w["T"].min()
    cal = w["T"] + WIN / FS <= t0 + CAL_SEC
    later = w["T"] >= t0 + CAL_SEC
    w["cal_ok"] = cal.sum() >= MIN_CAL_WINDOWS and later.sum() >= MIN_LATER_WINDOWS
    w["later"] = later
    w["Ycal"] = w["Y"][cal].mean(axis=0) if cal.any() else np.full(2, np.nan)
    w["Fcal"] = w["F"][cal].mean(axis=0) if cal.any() else np.full(len(FEAT_NAMES), np.nan)
    return w


def build_windows(records, force=False):
    data = {}
    for rid in records:
        w = record_windows(rid, force)
        if len(w["X"]):
            data[rid] = add_calibration(w)
    n = [len(w["X"]) for w in data.values()]
    n_cal = sum(w["cal_ok"] for w in data.values())
    print(f"{len(data)} of {len(records)} records have windows, {sum(n)} windows, "
          f"{min(n)} to {max(n)} per record; {n_cal} records can be used with calibration")
    return data


def subset(w, idx):
    """Some windows of a record, keeping its calibration."""
    out = dict(w)
    for key in KEYS + ["later"]:
        out[key] = w[key][idx]
    return out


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


def make_part(data, records, setting):
    """Join the windows of some records. In the calibrated setting only records with a
    calibration and only the windows after it are used."""
    rows = {key: [] for key in KEYS + ["Ycal", "Fcal", "groups"]}
    for r in records:
        w = data[r]
        keep = np.ones(len(w["Y"]), bool)
        if setting == "calibrated":
            keep = w["later"] & w["cal_ok"]
        n = int(keep.sum())
        for key in KEYS:
            rows[key].append(w[key][keep])
        rows["Ycal"].append(np.tile(w["Ycal"], (n, 1)))
        rows["Fcal"].append(np.tile(w["Fcal"], (n, 1)))
        rows["groups"].append(np.array([r] * n))
    return {key: np.concatenate(v) for key, v in rows.items()}


def prepare(data, split, setting):
    """Parts of one split and the normalization constants, all taken from train only."""
    ds = {"setting": setting, "parts": {p: make_part(data, split[p], setting) for p in split}}
    train = ds["parts"]["train"]
    ds["x_mean"], ds["x_std"] = train["X"].mean(axis=(0, 1)), train["X"].std(axis=(0, 1))
    ds["f_mean"] = train["F"].mean(axis=0)
    ds["scaler"] = StandardScaler().fit(train["F"])
    ds["y_mean"], ds["y_std"] = train["Y"].mean(axis=0), train["Y"].std(axis=0)
    for part in ds["parts"].values():
        set_base(ds, part)
    ds["d_std"] = (train["Y"] - train["base"]).std(axis=0)
    ds["train_ids"] = sorted(set(train["groups"]))
    print(setting, {p: (len(set(v["groups"])), len(v["Y"])) for p, v in ds["parts"].items()},
          "(records, windows)")
    return ds


def set_base(ds, part):
    """What a model adds its output to: the train mean BP, or the calibration BP."""
    if ds["setting"] == "calibrated":
        part["base"] = part["Ycal"]
    else:
        part["base"] = np.tile(ds["y_mean"], (len(part["Y"]), 1))
    return part


def feature_names(cfg, ecg_features):
    names = BASIC_FEATS if cfg["features"] == "basic" else FEAT_NAMES
    return [n for n in names if ecg_features or n in PPG_FEATS]


def feature_inputs(ds, part, cfg, ecg_features):
    """Normalized features; failed features (NaN) are replaced by the train mean.

    With calibration the change of every feature since the calibration and the
    calibration BP are added.
    """
    cols = [FEAT_NAMES.index(n) for n in feature_names(cfg, ecg_features)]
    F = np.where(np.isnan(part["F"]), ds["f_mean"], part["F"])
    Fn = ds["scaler"].transform(F)[:, cols]
    if ds["setting"] == "absolute":
        return Fn.astype("float32")
    Fc = ds["scaler"].transform(part["Fcal"])[:, cols]
    yc = (part["Ycal"] - ds["y_mean"]) / ds["y_std"]
    return np.hstack([Fn, Fn - Fc, yc]).astype("float32")


def signal_inputs(ds, X, cfg):
    """Each window on its own scale, or one scale from the train data."""
    if cfg["window_norm"]:
        X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-6)
    else:
        X = (X - ds["x_mean"]) / ds["x_std"]
    return X.astype("float32")
