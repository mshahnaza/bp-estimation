import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import wfdb

from config import (BASES, DATA_DIR, DOWNLOAD_SEED, DOWNLOAD_THREADS, ECG_PREF, FS, MAX_SEGMENTS,
                    MAX_TRIED, MIN_SEG_SEC, N_RECORDS, RAW_DIR, SEG_SEC, TMP_DIR)

LOG_FILE = DATA_DIR / "download_log.csv"
RECORDS_FILE = DATA_DIR / "records.json"

# bytes per sample of the WFDB formats that can be cut at any sample
FMT_BYTES = {"80": 1, "16": 2, "61": 2, "160": 2}


def find_base():
    for base in BASES:
        try:
            r = requests.get(base + "31/3141595/3141595.hea", timeout=60)
            if r.status_code == 200:
                return base
        except requests.RequestException as e:
            print("failed", base, str(e)[:80])
    raise RuntimeError("no PhysioNet mirror is reachable")


def load_record_ids(base):
    txt = requests.get(base + "RECORDS-waveforms", timeout=60).text
    return sorted(set(re.findall(r"3\d{6}", txt)))


def fetch(base, rid, fname, n_bytes=None):
    path = TMP_DIR / fname
    if not path.exists():
        headers = {"Range": f"bytes=0-{n_bytes - 1}"} if n_bytes else {}
        r = requests.get(f"{base}{rid[:2]}/{rid}/{fname}", headers=headers, timeout=120)
        r.raise_for_status()
        # write under another name first, so a disconnect cannot leave half a file
        part = TMP_DIR / f"{fname}.part"
        part.write_bytes(r.content)
        os.replace(part, path)


def dat_bytes(header, fname, n):
    """Bytes that hold the first n samples of a .dat file, or None to download all of it."""
    sigs = [i for i, f in enumerate(header.file_name) if f == fname]
    if any(header.fmt[i] not in FMT_BYTES for i in sigs):
        return None
    offset = header.byte_offset[sigs[0]] or 0
    frame = sum(FMT_BYTES[header.fmt[i]] * header.samps_per_frame[i] for i in sigs)
    return offset + n * frame


def find_segments(base, rid):
    fetch(base, rid, f"{rid}.hea")
    master = wfdb.rdheader(str(TMP_DIR / rid))
    found = []
    for name, length in zip(master.seg_name, master.seg_len):
        if name == "~" or length < FS * MIN_SEG_SEC:
            continue
        fetch(base, rid, f"{name}.hea")
        header = wfdb.rdheader(str(TMP_DIR / name))
        ecg = next((e for e in ECG_PREF if e in header.sig_name), None)
        if ecg and "PLETH" in header.sig_name and "ABP" in header.sig_name:
            found.append((name, ecg, length, header))
            if len(found) == MAX_SEGMENTS:
                break
    return found


def download_record(base, rid, force=False):
    out = RAW_DIR / f"{rid}.npz"
    if out.exists() and not force:
        return True
    segs = []
    for name, ecg, length, header in find_segments(base, rid):
        n = min(length, FS * SEG_SEC)
        dat_files = sorted(set(header.file_name))
        for fn in dat_files:
            fetch(base, rid, fn, dat_bytes(header, fn, n))
        channels = [ecg, "PLETH", "ABP"]
        sig, fields = wfdb.rdsamp(str(TMP_DIR / name), channel_names=channels, sampfrom=0, sampto=n)
        order = [fields["sig_name"].index(c) for c in channels]
        segs.append(sig[:, order].astype("float32"))
        for fn in dat_files:
            (TMP_DIR / fn).unlink()
    if not segs:
        return False
    part = TMP_DIR / f"{rid}.npz"
    np.savez_compressed(part, *segs)
    os.replace(part, out)
    return True


def check_record(base, rid, force):
    for attempt in range(2):
        try:
            return "ok" if download_record(base, rid, force) else "no_signals"
        except Exception as e:
            message = str(e)[:100]
    print("error", rid, message)
    return "error"


def load_log():
    if not LOG_FILE.exists():
        return {}
    log = pd.read_csv(LOG_FILE, dtype=str)
    return dict(zip(log["record"], log["status"]))


def download_records(force=False):
    """Return the ids of the first N_RECORDS usable records in the shuffled record list."""
    if RECORDS_FILE.exists() and not force:
        chosen = json.loads(RECORDS_FILE.read_text())
        if len(chosen) >= N_RECORDS:
            print("records already chosen:", N_RECORDS)
            return chosen[:N_RECORDS]

    base = find_base()
    ids = load_record_ids(base)
    random.Random(DOWNLOAD_SEED).shuffle(ids)
    ids = ids[:MAX_TRIED]
    log = {} if force else load_log()
    chosen = []
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        for start in range(0, len(ids), DOWNLOAD_THREADS):
            chunk = ids[start:start + DOWNLOAD_THREADS]
            todo = [rid for rid in chunk if log.get(rid) not in ("ok", "no_signals")]
            for rid, status in zip(todo, pool.map(lambda r: check_record(base, r, force), todo)):
                log[rid] = status
            pd.DataFrame(log.items(), columns=["record", "status"]).to_csv(LOG_FILE, index=False)
            chosen += [rid for rid in chunk if log[rid] == "ok"]
            print(f"checked {start + len(chunk)}, usable {len(chosen)}")
            if len(chosen) >= N_RECORDS:
                break
    chosen = chosen[:N_RECORDS]
    # a record that failed only because of the network may be usable, so the choice is
    # saved only when every checked record got a final answer
    failed = [rid for rid in ids[:start + len(chunk)] if log[rid] == "error"]
    if failed:
        print(f"{len(failed)} records failed because of the network, run again to retry them")
    else:
        RECORDS_FILE.write_text(json.dumps(chosen))
    return chosen
