import numpy as np
from scipy.signal import find_peaks

from config import ECG_FEATS, FS, HR_AGREEMENT, PPG_FEATS


def ppg_beats(ppg):
    """Foot, steepest upstroke and peak of every complete PPG beat, plus the beat features."""
    peaks, _ = find_peaks(ppg, distance=int(0.4 * FS), prominence=0.3 * np.std(ppg))
    peaks = peaks[peaks > int(0.1 * FS)]
    if len(peaks) < 4:
        return None, None
    feet = []
    for i, p in enumerate(peaks):
        lo = peaks[i - 1] if i else max(0, p - int(0.6 * FS))
        feet.append(lo + np.argmin(ppg[lo:p]))

    beats, rows = [], []
    for j in range(len(peaks) - 1):
        f, p, nf = feet[j], peaks[j], feet[j + 1]
        seg = ppg[f:nf + 1] - ppg[f]
        amp, top = seg[p - f], p - f
        if amp <= 0 or nf <= p:
            continue
        d1 = np.gradient(seg) * FS
        s = np.argmax(d1[:top + 1])
        d2 = np.gradient(d1)
        a = np.argmax(d2[:s + 1])
        rest = seg - seg.min()
        widths = [(seg >= k * amp).sum() / FS for k in (0.25, 0.5, 0.75)]
        rows.append([amp, top / FS, (nf - p) / FS, *widths, d1[s] / amp,
                     rest[top:].sum() / max(rest[:top].sum(), 1e-9),
                     d2[a:top + 1].min() / d2[a] if d2[a] > 0 else np.nan])
        beats.append((f, f + s, p))
    if len(rows) < 3:
        return None, None

    ibi = np.diff(peaks) / FS
    values = [60.0 / ibi.mean(), ibi.std(), *np.nanmedian(np.array(rows), axis=0)]
    if not np.all(np.isfinite(values)):
        return None, None
    return values, np.array(beats)


def ecg_features(ecg, beats):
    """ECG heart rate and pulse arrival time from the R-peak to the foot, upstroke and peak."""
    r_peaks, _ = find_peaks(ecg, height=np.percentile(ecg, 95) * 0.5, distance=int(0.4 * FS))
    if len(r_peaks) < 3:
        return None
    pats = []
    for r in r_peaks:
        later = beats[beats[:, 0] > r + int(0.05 * FS)]
        if len(later) and (later[0, 0] - r) / FS < 0.6:
            pats.append((later[0] - r) / FS)
    if len(pats) < 2:
        return None
    pats = np.array(pats)
    return [60.0 / (np.mean(np.diff(r_peaks)) / FS), *np.median(pats, axis=0), pats[:, 1].std()]


def split_features(ecg, ppg):
    """PPG and ECG features separately; a part that can not be computed is None."""
    ppg_values, beats = ppg_beats(ppg)
    if ppg_values is None:
        return None, None
    return ppg_values, ecg_features(ecg, beats)


def get_features(ecg, ppg):
    """All features of a clean window, or None if the window fails a quality check.

    Windows that fail are dropped for every model, so PPG-only and fusion models are
    compared on exactly the same windows. The heart rates from ECG and PPG must agree,
    which removes windows where PPG beats were missed or counted twice.
    """
    ppg_values, ecg_values = split_features(ecg, ppg)
    if ppg_values is None or ecg_values is None:
        return None
    hr, hr_ecg = ppg_values[0], ecg_values[0]
    if abs(hr - hr_ecg) > HR_AGREEMENT * hr_ecg:
        return None
    return ppg_values + ecg_values


def noisy_features(ecg, ppg):
    """Features of a noisy window, NaN where a part fails, as a device would get them."""
    ppg_values, ecg_values = split_features(ecg, ppg)
    nan_ppg, nan_ecg = [np.nan] * len(PPG_FEATS), [np.nan] * len(ECG_FEATS)
    return (ppg_values or nan_ppg) + (ecg_values or nan_ecg)
