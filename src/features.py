import numpy as np
from scipy.signal import find_peaks, peak_widths

from config import FS


def get_features(ecg, ppg):
    r_peaks, _ = find_peaks(ecg, height=np.percentile(ecg, 95) * 0.5, distance=int(0.4 * FS))
    p_peaks, _ = find_peaks(ppg, distance=int(0.4 * FS), prominence=0.3 * np.std(ppg))
    # windows without usable R-peaks or PTT are dropped for every model, so that
    # PPG-only and fusion are compared on exactly the same windows
    if len(r_peaks) < 3 or len(p_peaks) < 3:
        return None

    hr = 60.0 / (np.mean(np.diff(p_peaks)) / FS)
    widths = peak_widths(ppg, p_peaks, rel_height=0.5)[0] / FS
    amps, rises, ptts = [], [], []
    for p in p_peaks:
        lo = max(0, p - int(0.5 * FS))
        foot = lo + np.argmin(ppg[lo:p]) if p > lo else p
        amps.append(ppg[p] - ppg[foot])
        rises.append((p - foot) / FS)
    # PTT runs from the R-peak to the next PPG peak
    for r in r_peaks:
        after = p_peaks[p_peaks > r + int(0.05 * FS)]
        if len(after):
            dt = (after[0] - r) / FS
            if 0.05 < dt < 0.6:
                ptts.append(dt)
    if len(ptts) < 2:
        return None
    return [hr, np.mean(amps), np.mean(widths), np.mean(rises), np.mean(ptts), np.std(ptts)]
