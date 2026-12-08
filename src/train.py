import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from tensorflow import keras

from config import (BATCH_SIZE, EPOCHS, FEAT_NAMES, FORESTS, LEARNING_RATE, LR_FACTOR, LR_PATIENCE,
                    NETWORKS, SEED, STOP_PATIENCE, WEIGHT_DECAY)
from src.dataset import feature_inputs, signal_inputs
from src.models import build_model


def file_name(name):
    return name.replace(" ", "_").replace("+", "_")


def baseline_name(ds):
    return "Calibration only" if ds["setting"] == "calibrated" else "Mean baseline"


def cache_info(ds, cfg):
    """A saved model is reused only if it was trained the same way on the same records."""
    return {"train_ids": ds["train_ids"], "setting": ds["setting"], "config": cfg,
            "features": FEAT_NAMES, "epochs": EPOCHS, "seed": SEED}


def is_cached(path, info):
    meta = path.with_suffix(".json")
    return path.exists() and meta.exists() and json.loads(meta.read_text()) == info


def network_inputs(ds, part, cfg, name):
    spec = NETWORKS[name]
    X = signal_inputs(ds, part["X"], cfg)
    F = feature_inputs(ds, part, cfg, spec["ecg_features"])
    ppg = X[:, :, 1:2]
    return [X[:, :, 0:1], ppg, F] if spec["ecg_signal"] else [ppg, F]


def target(ds, part):
    """Models predict the BP minus the base, in units of its train std."""
    return (part["Y"] - part["base"]) / ds["d_std"]


def train_parts(ds, cfg):
    parts = [ds["parts"]["train"]]
    if cfg["augment"]:
        parts.append(ds["parts"]["train_aug"])
    return parts


def fit_forest(name, ds, cfg):
    parts = train_parts(ds, cfg)
    X = np.concatenate([feature_inputs(ds, p, cfg, FORESTS[name]["ecg_features"]) for p in parts])
    y = np.concatenate([target(ds, p) for p in parts])
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features="sqrt",
                               random_state=0, n_jobs=-1)
    return rf.fit(X, y)


def train_network(name, ds, cfg, folder, force=False):
    path = folder / f"{file_name(name)}.keras"
    history_path = folder / f"{file_name(name)}_history.csv"
    info = cache_info(ds, cfg)
    if is_cached(path, info) and not force:
        return keras.models.load_model(path), pd.read_csv(history_path)

    parts = train_parts(ds, cfg)
    x_train = [np.concatenate(a) for a in zip(*[network_inputs(ds, p, cfg, name) for p in parts])]
    y_train = np.concatenate([target(ds, p) for p in parts])
    x_val = network_inputs(ds, ds["parts"]["val"], cfg, name)
    y_val = target(ds, ds["parts"]["val"])

    keras.utils.set_random_seed(SEED)
    model = build_model(x_train[-1].shape[1], NETWORKS[name]["ecg_signal"], cfg["pools"],
                        cfg["dropout"])
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=LEARNING_RATE,
                                                   weight_decay=WEIGHT_DECAY),
                  loss=keras.losses.Huber(), metrics=["mae"])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=STOP_PATIENCE,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=LR_FACTOR,
                                          patience=LR_PATIENCE),
    ]
    hist = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=EPOCHS,
                     batch_size=BATCH_SIZE, callbacks=callbacks, verbose=0)
    history = pd.DataFrame(hist.history)
    print(f"  {name}: {len(history)} epochs, best epoch {history['val_loss'].idxmin() + 1}")
    model.save(path)
    history.to_csv(history_path, index=False)
    path.with_suffix(".json").write_text(json.dumps(info))
    return model, history


def predict(name, model, ds, part, cfg):
    if name in FORESTS:
        out = model.predict(feature_inputs(ds, part, cfg, FORESTS[name]["ecg_features"]))
    else:
        out = model.predict(network_inputs(ds, part, cfg, name), verbose=0, batch_size=512)
    return part["base"] + out * ds["d_std"]


def predict_all(models, ds, part, cfg):
    preds = {baseline_name(ds): part["base"]}
    for name, model in models.items():
        preds[name] = predict(name, model, ds, part, cfg)
    return preds


def run_fold(ds, cfg, folder, force=False):
    """Train (or load) all models on one split and predict its test windows."""
    folder.mkdir(parents=True, exist_ok=True)
    models = {name: fit_forest(name, ds, cfg) for name in FORESTS}
    histories = {}
    for name in NETWORKS:
        models[name], histories[name] = train_network(name, ds, cfg, folder, force)
    return models, histories, predict_all(models, ds, ds["parts"]["test"], cfg)
