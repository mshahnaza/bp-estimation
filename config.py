import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("BP_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
TMP_DIR = DATA_DIR / "tmp_mimic"
WINDOWS_DIR = DATA_DIR / "windows"
MODELS_DIR = DATA_DIR / "models"
CV_DIR = DATA_DIR / "cv"
RESULTS_DIR = DATA_DIR / "results"

for folder in (RAW_DIR, TMP_DIR, WINDOWS_DIR, MODELS_DIR, CV_DIR, RESULTS_DIR):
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
N_RECORDS = 100
MAX_TRIED = 1500
DOWNLOAD_SEED = 0
DOWNLOAD_THREADS = 8

# windows
WIN = 5 * FS
STEP = int(2.5 * FS)
MAX_WIN = 300

# split by record
SPLIT_SEED = 42
TRAIN_FRAC = 0.7
VAL_FRAC = 0.15
N_FOLDS = 5

# features
FEAT_NAMES = ["hr", "ppg_amp", "ppg_width", "ppg_rise", "ptt_mean", "ptt_std"]
PPG_COLS = [0, 1, 2, 3]
ALL_COLS = [0, 1, 2, 3, 4, 5]

# models
FORESTS = {"RF PPG-only": PPG_COLS, "RF ECG+PPG": ALL_COLS}
NETWORKS = {
    "LSTM-GRU PPG-only": {"use_ecg": False, "cols": PPG_COLS},
    "LSTM-GRU fusion": {"use_ecg": True, "cols": ALL_COLS},
}

# training
SEED = 0
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 128
EPOCHS = 60
STOP_PATIENCE = 8
LR_FACTOR = 0.5
LR_PATIENCE = 3

# experiments
CAL_SEC = 120
NOISE_KINDS = ["gauss", "motion", "spikes"]
NOISE_LEVELS = [0.0, 0.25, 0.5, 1.0]
