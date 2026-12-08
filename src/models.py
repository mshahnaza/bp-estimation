from tensorflow import keras
from tensorflow.keras import layers

from config import WIN

CONV_BLOCKS = [(16, 7), (32, 5), (32, 5)]


def conv_branch(inp, pools):
    """Each block halves the length: 625 samples become 156 steps with 2 blocks, 78 with 3."""
    x = inp
    for filters, kernel in CONV_BLOCKS[:pools]:
        x = layers.Conv1D(filters, kernel, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling1D(2)(x)
    return x


def build_model(n_feat, ecg_signal, pools, dropout, batch_size=None, unroll=False):
    """batch_size and unroll are only set for the TFLite export."""
    ppg_in = layers.Input((WIN, 1), batch_size=batch_size, name="ppg")
    feat_in = layers.Input((n_feat,), batch_size=batch_size, name="features")
    branches, inputs = [conv_branch(ppg_in, pools)], [ppg_in]
    if ecg_signal:
        ecg_in = layers.Input((WIN, 1), batch_size=batch_size, name="ecg")
        branches.append(conv_branch(ecg_in, pools))
        inputs.insert(0, ecg_in)
    x = layers.Concatenate()(branches) if len(branches) > 1 else branches[0]
    x = layers.LSTM(32, return_sequences=True, unroll=unroll)(x)
    x = layers.GRU(32, unroll=unroll)(x)
    f = layers.Dense(16, activation="relu")(feat_in)
    x = layers.Concatenate()([x, f])
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(2)(x)
    return keras.Model(inputs + [feat_in], out)
