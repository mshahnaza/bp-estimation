import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from tensorflow import keras

from config import (BATCH_SIZE, EPOCHS, FORESTS, LEARNING_RATE, LR_FACTOR, LR_PATIENCE, NETWORKS,
                    SEED, STOP_PATIENCE, WEIGHT_DECAY)
from src.models import build_model, make_inputs


def file_name(name):
    return name.replace(" ", "_").replace("+", "_")


def is_cached(path, ds):
    """A saved model is reused only if it was trained on the same train records."""
    meta = path.with_suffix(".json")
    return path.exists() and meta.exists() and json.loads(meta.read_text()) == ds["train_ids"]


def train_forest(name, ds, folder, force=False):
    path = folder / f"{file_name(name)}.joblib"
    if is_cached(path, ds) and not force:
        return joblib.load(path)
    rf = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)
    rf.fit(ds["Fn"]["train"][:, FORESTS[name]], ds["Y"]["train"])
    joblib.dump(rf, path)
    path.with_suffix(".json").write_text(json.dumps(ds["train_ids"]))
    return rf


def train_network(name, ds, folder, force=False):
    path = folder / f"{file_name(name)}.keras"
    history_path = folder / f"{file_name(name)}_history.csv"
    if is_cached(path, ds) and not force:
        return keras.models.load_model(path), pd.read_csv(history_path)

    use_ecg, cols = NETWORKS[name]["use_ecg"], NETWORKS[name]["cols"]
    keras.utils.set_random_seed(SEED)
    model = build_model(use_ecg, len(cols))
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=LEARNING_RATE,
                                                   weight_decay=WEIGHT_DECAY),
                  loss=keras.losses.Huber(), metrics=["mae"])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=STOP_PATIENCE,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=LR_FACTOR,
                                          patience=LR_PATIENCE),
    ]
    x = {part: make_inputs(ds["Xn"][part], ds["Fn"][part], use_ecg, cols)
         for part in ("train", "val")}
    y = {part: (ds["Y"][part] - ds["y_mean"]) / ds["y_std"] for part in ("train", "val")}
    hist = model.fit(x["train"], y["train"], validation_data=(x["val"], y["val"]),
                     epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks, verbose=2)
    history = pd.DataFrame(hist.history)
    model.save(path)
    history.to_csv(history_path, index=False)
    path.with_suffix(".json").write_text(json.dumps(ds["train_ids"]))
    return model, history


def predict_network(name, model, ds, Xn, Fn):
    x = make_inputs(Xn, Fn, **NETWORKS[name])
    return model.predict(x, verbose=0, batch_size=512) * ds["y_std"] + ds["y_mean"]


def run_split(ds, folder, force=False):
    """Train (or load) all models on one split and predict the test windows."""
    folder.mkdir(parents=True, exist_ok=True)
    y_test = ds["Y"]["test"]
    preds = {"Mean baseline": np.tile(ds["y_mean"], (len(y_test), 1))}
    for name in FORESTS:
        rf = train_forest(name, ds, folder, force)
        preds[name] = rf.predict(ds["Fn"]["test"][:, FORESTS[name]])
    networks, histories = {}, {}
    for name in NETWORKS:
        networks[name], histories[name] = train_network(name, ds, folder, force)
        preds[name] = predict_network(name, networks[name], ds, ds["Xn"]["test"], ds["Fn"]["test"])
    return networks, histories, preds
