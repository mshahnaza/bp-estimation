import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from config import FS, LABEL_MAX_STD


def bandpass(x, lo, hi, order=3):
    sos = butter(order, [lo, hi], btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, x)


def fill_nan(x):
    x = x.copy()
    bad = np.isnan(x)
    if bad.all():
        return x, bad
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x, bad


def clean(rec):
    ecg, bad_ecg = fill_nan(rec[:, 0])
    ppg, bad_ppg = fill_nan(rec[:, 1])
    abp, bad_abp = fill_nan(rec[:, 2])
    bad = bad_ecg | bad_ppg | bad_abp
    return bandpass(ecg, 0.5, 40), bandpass(ppg, 0.5, 8), abp, bad


def get_labels(abp):
    peaks, _ = find_peaks(abp, distance=int(0.4 * FS), prominence=10)
    troughs, _ = find_peaks(-abp, distance=int(0.4 * FS), prominence=10)
    if len(peaks) < 3 or len(troughs) < 3:
        return None
    # a damped or flushed arterial line gives unstable beats
    if np.std(abp[peaks]) > LABEL_MAX_STD or np.std(abp[troughs]) > LABEL_MAX_STD:
        return None
    sbp, dbp = np.median(abp[peaks]), np.median(abp[troughs])
    if not (80 <= sbp <= 200 and 40 <= dbp <= 120 and 20 <= sbp - dbp <= 100):
        return None
    return sbp, dbp
