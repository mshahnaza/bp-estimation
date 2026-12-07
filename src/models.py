from tensorflow import keras
from tensorflow.keras import layers

from config import WIN


def conv_branch(inp):
    x = inp
    for filters, kernel in [(16, 7), (32, 5)]:
        x = layers.Conv1D(filters, kernel, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling1D(2)(x)
    return x


def build_model(use_ecg, n_feat, batch_size=None, unroll=False):
    """batch_size and unroll are only set for the TFLite export."""
    ppg_in = layers.Input((WIN, 1), batch_size=batch_size, name="ppg")
    feat_in = layers.Input((n_feat,), batch_size=batch_size, name="features")
    branches, inputs = [conv_branch(ppg_in)], [ppg_in]
    if use_ecg:
        ecg_in = layers.Input((WIN, 1), batch_size=batch_size, name="ecg")
        branches.append(conv_branch(ecg_in))
        inputs.insert(0, ecg_in)
    x = layers.Concatenate()(branches) if len(branches) > 1 else branches[0]
    x = layers.LSTM(32, return_sequences=True, unroll=unroll)(x)
    x = layers.GRU(32, unroll=unroll)(x)
    f = layers.Dense(16, activation="relu")(feat_in)
    x = layers.Concatenate()([x, f])
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(2)(x)
    return keras.Model(inputs + [feat_in], out)


def make_inputs(X, F, use_ecg, cols):
    ecg, ppg = X[:, :, 0:1], X[:, :, 1:2]
    return [ecg, ppg, F[:, cols]] if use_ecg else [ppg, F[:, cols]]
