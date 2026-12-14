import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("BP_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
TMP_DIR = DATA_DIR / "tmp_mimic"
WINDOWS_DIR = DATA_DIR / "windows"
CV_DIR = DATA_DIR / "cv"
RESULTS_DIR = DATA_DIR / "results"

for folder in (RAW_DIR, TMP_DIR, WINDOWS_DIR, CV_DIR, RESULTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

FS = 125

# download
BASES = [
    "https://archive.physionet.org/physiobank/database/mimic2wdb/",
    "https://physionet.org/files/mimic2wdb/3.2/",
    "https://physionet.org/files/mimic2wdb/",
]
ECG_PREF = ["II", "V", "I", "III", "MCL1"]
MIN_SEG_SEC = 300
MAX_SEGMENTS = 3
SEG_SEC = 8 * 60
N_RECORDS = 200
MAX_TRIED = 2000
DOWNLOAD_SEED = 0
DOWNLOAD_THREADS = 8

# windows
WIN = 5 * FS
STEP = int(2.5 * FS)
MAX_WIN = 300

# quality rules, fixed before looking at any result
LABEL_MAX_STD = 15
HR_AGREEMENT = 0.15

# features
PPG_FEATS = ["hr", "ibi_std", "ppg_amp", "rise_time", "decay_time", "width_25", "width_50",
             "width_75", "max_slope", "area_ratio", "apg_ba"]
ECG_FEATS = ["hr_ecg", "pat_foot", "pat_slope", "pat_peak", "pat_std"]
FEAT_NAMES = PPG_FEATS + ECG_FEATS
# close to the 6 features of the first version
BASIC_FEATS = ["hr", "ppg_amp", "width_50", "rise_time", "pat_peak", "pat_std"]

# models: which ECG information each model gets on top of PPG
FORESTS = {
    "RF PPG-only": {"ecg_features": False},
    "RF ECG+PPG": {"ecg_features": True},
}
NETWORKS = {
    "LSTM-GRU PPG-only": {"ecg_signal": False, "ecg_features": False},
    "LSTM-GRU feature fusion": {"ecg_signal": False, "ecg_features": True},
    "LSTM-GRU full fusion": {"ecg_signal": True, "ecg_features": True},
}

# A to D add one change each; D is the final model, chosen before the run.
# E is D trained with motion artifacts added to half of the train windows.
CONFIGS = {
    "A": {"features": "basic", "window_norm": False, "dropout": 0.0, "pools": 2, "augment": False},
    "B": {"features": "all", "window_norm": False, "dropout": 0.0, "pools": 2, "augment": False},
    "C": {"features": "all", "window_norm": True, "dropout": 0.3, "pools": 2, "augment": False},
    "D": {"features": "all", "window_norm": True, "dropout": 0.3, "pools": 3, "augment": False},
    "E": {"features": "all", "window_norm": True, "dropout": 0.3, "pools": 3, "augment": True},
}
FINAL = "D"
ROBUST = "E"
ABLATION = ["A", "B", "C"]

# absolute: BP of a new person from the signals alone;
# calibrated: a cuff reading over the first CAL_SEC seconds is known, the model predicts the change
SETTINGS = ["absolute", "calibrated"]
CAL_SEC = 120
MIN_CAL_WINDOWS = 3
MIN_LATER_WINDOWS = 5

# split by record
SPLIT_SEED = 42
VAL_FRAC = 0.15
N_FOLDS = 5

# training
SEED = 0
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 128
EPOCHS = 60
STOP_PATIENCE = 8
LR_FACTOR = 0.5
LR_PATIENCE = 3

# motion artifacts
NOISE_KINDS = ["gauss", "motion", "spikes"]
NOISE_LEVELS = [0.0, 0.25, 0.5, 1.0]
NOISE_TARGETS = ["ppg", "both"]
NOISE_MAX_WIN = 50

# extra checks, added after the results of version 2 were known
MIN_CORR_WINDOWS = 20
BOOTSTRAP = 5000
