import json
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import FEAT_NAMES, NETWORKS, WIN
from src.dataset import feature_names
from src.evaluate import mae
from src.models import build_model
from src.train import file_name, network_inputs, predict

# float32: plain conversion; dynamic: int8 weights, float math; int8: int8 weights and math
VARIANTS = ["float32", "dynamic", "int8"]


def flat_inputs(ds, part, cfg, name):
    """One row per window: [ECG,] PPG and the features joined, as Edge Impulse expects."""
    parts = network_inputs(ds, part, cfg, name)
    return np.concatenate([a.reshape(len(a), -1) for a in parts], axis=1).astype("float32")


def deploy_model(name, trained, cfg, n_feat):
    """Same weights with one flat input and unrolled LSTM/GRU.

    TFLite can not convert the Keras 3 LSTM and GRU loops, so they are unrolled over all steps.
    """
    ecg_signal = NETWORKS[name]["ecg_signal"]
    fixed = build_model(n_feat, ecg_signal, cfg["pools"], cfg["dropout"], batch_size=1,
                        unroll=True)
    fixed.set_weights(trained.get_weights())
    n_sig = 2 if ecg_signal else 1
    flat_in = layers.Input((n_sig * WIN + n_feat,), batch_size=1, name="window")
    signals = [layers.Reshape((WIN, 1))(flat_in[:, i * WIN:(i + 1) * WIN]) for i in range(n_sig)]
    return keras.Model(flat_in, fixed(signals + [flat_in[:, n_sig * WIN:]]))


def convert(saved_model_dir, variant, representative):
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    if variant != "float32":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if variant == "int8":
        converter.representative_dataset = lambda: ([row[None, :]] for row in representative)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    return converter.convert()


def tflite_predict(model_bytes, X):
    interp = tf.lite.Interpreter(model_content=model_bytes, num_threads=1)
    interp.allocate_tensors()
    i_in = interp.get_input_details()[0]["index"]
    i_out = interp.get_output_details()[0]["index"]
    out = []
    t0 = time.perf_counter()
    for row in X:
        interp.set_tensor(i_in, row[None, :])
        interp.invoke()
        out.append(interp.get_tensor(i_out)[0].copy())
    return np.array(out), (time.perf_counter() - t0) / len(X) * 1000


def save_normalization(name, ds, cfg, folder):
    """What the device needs to build the input row and to turn the output into mmHg."""
    names = feature_names(cfg, NETWORKS[name]["ecg_features"])
    cols = [FEAT_NAMES.index(n) for n in names]
    norm = {"setting": ds["setting"], "window_norm": cfg["window_norm"], "features": names,
            "signal_mean": ds["x_mean"], "signal_std": ds["x_std"],
            "feature_mean": ds["scaler"].mean_[cols], "feature_std": ds["scaler"].scale_[cols],
            "bp_mean": ds["y_mean"], "bp_std": ds["y_std"], "output_std": ds["d_std"],
            "row": "[ECG,] PPG, normalized features"
                   + (", their change since calibration, (calibration BP - bp_mean) / bp_std"
                      if ds["setting"] == "calibrated" else ""),
            "output": ("calibration BP" if ds["setting"] == "calibrated" else "bp_mean")
                      + " + output * output_std"}
    norm = {key: np.asarray(v).tolist() if isinstance(v, np.ndarray) else v
            for key, v in norm.items()}
    (folder / f"{file_name(name)}_normalization.json").write_text(json.dumps(norm, indent=2))


def export_tflite(name, ds, cfg, folder, force=False):
    """Convert one trained network to TFLite and compare size, speed and MAE with Keras."""
    keras_path = folder / f"{file_name(name)}.keras"
    table_path = folder / f"{file_name(name)}_tflite.csv"
    # redo when the Keras model was retrained after the last export
    if table_path.exists() and table_path.stat().st_mtime > keras_path.stat().st_mtime and not force:
        return pd.read_csv(table_path, index_col=0)

    test, train = ds["parts"]["test"], ds["parts"]["train"]
    trained = keras.models.load_model(keras_path)
    flat_test = flat_inputs(ds, test, cfg, name)
    n_feat = network_inputs(ds, {k: v[:1] for k, v in test.items()}, cfg, name)[-1].shape[1]
    deploy = deploy_model(name, trained, cfg, n_feat)
    x20 = network_inputs(ds, {k: v[:20] for k, v in test.items()}, cfg, name)
    same = np.allclose(deploy.predict(flat_test[:20], batch_size=1, verbose=0),
                       trained.predict(x20, verbose=0), atol=1e-4)
    print(name, "deploy model gives the same output as the trained model:", same)

    saved_model_dir = folder / f"{file_name(name)}_savedmodel"
    deploy.export(str(saved_model_dir), verbose=False)
    flat_train = flat_inputs(ds, train, cfg, name)
    representative = flat_train[np.random.RandomState(0).choice(len(flat_train), 300, replace=False)]

    rows = {"keras": [keras_path.stat().st_size / 1024, np.nan,
                      *mae(test["Y"], predict(name, trained, ds, test, cfg))]}
    for variant in VARIANTS:
        model_bytes = convert(saved_model_dir, variant, representative)
        (folder / f"{file_name(name)}_{variant}.tflite").write_bytes(model_bytes)
        pred, ms = tflite_predict(model_bytes, flat_test)
        rows[variant] = [len(model_bytes) / 1024, ms,
                         *mae(test["Y"], test["base"] + pred * ds["d_std"])]
    save_normalization(name, ds, cfg, folder)
    table = pd.DataFrame(rows, index=["size KB", "ms per window", "MAE SBP", "MAE DBP"]).T.round(2)
    table.to_csv(table_path)
    return table
