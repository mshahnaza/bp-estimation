# Cuffless blood pressure estimation from PPG and ECG

University course project (AI and Deep Learning, Ala-Too International University):
Continuous Non-Invasive Blood Pressure Estimation using Wearable PPG and ECG Sensor Fusion.

**Research question.** How does feature-level sensor fusion of ECG and PPG signals outperform
single-modal PPG in cuffless BP estimation under motion artifacts?

## Method

- Data: PhysioNet MIMIC-II waveform database (mimic2wdb), 125 Hz, ECG + PLETH (PPG) + ABP.
  The first 100 usable records in a fixed random order; first 8 minutes of up to 3 segments each.
- Preprocessing: Butterworth band-pass (ECG 0.5-40 Hz, PPG 0.5-8 Hz), 5 s windows, 2.5 s step,
  at most 300 windows per record taken evenly over time.
- Labels: SBP and DBP are medians of the ABP peaks and troughs in the window.
- Features: hr, ppg_amp, ppg_width, ppg_rise (PPG only) and ptt_mean, ptt_std (ECG + PPG).
- Baselines: mean predictor, Random Forest on the 4 PPG features and on all 6.
- Network: Conv1D branch per signal, LSTM(32), GRU(32), joined with the features.
  PPG-only has 19282 parameters, ECG+PPG fusion has 26322. TensorFlow/Keras is used because
  Edge Impulse and TFLite Micro take Keras models directly.
- Evaluation: split by record, never by window; normalization from train data only.
  One 70/15/15 split plus 5-fold record-wise cross-validation.
  Metrics: MAE, Bland-Altman bias and limits of agreement, execution time.
- Experiments: per-patient calibration (offset from the first 2 minutes), motion artifacts
  (Gaussian noise, 0.5-3 Hz motion waves, spikes) added to the test signals, int8 TFLite.

## Structure

```
config.py                   paths and all parameters
src/download.py             download from PhysioNet
src/preprocessing.py        filtering, labels
src/features.py             the 6 features
src/dataset.py              windows, splits, normalization
src/models.py               network
src/train.py                Random Forest and network training
src/evaluate.py             MAE, Bland-Altman, timing, figures
src/experiments.py          cross-validation, calibration, motion artifacts
src/deploy.py               TFLite conversion
notebooks/colab_main.ipynb  runs all stages
results/                    committed tables and figures
```

## Run in Colab

Open `notebooks/colab_main.ipynb` from GitHub (File, Open notebook, GitHub tab), choose a GPU
runtime and run all cells. The code is cloned to `MyDrive/bp-estimation`, data and models are
kept in `MyDrive/bp`.

## Run locally

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt ipykernel
```

On Linux or macOS activate with `source .venv/bin/activate`. Then open
`notebooks/colab_main.ipynb` in VS Code, choose the `.venv` kernel and run all cells.
Data goes to `./data`; set the `BP_DATA_DIR` environment variable to use another folder.

## Caching

Downloaded records, windows per record, trained models with their history, cross-validation
folds and TFLite files are saved in the data folder and loaded on the next run. A saved model is
reused only if it was trained on the same train records. To redo a stage on purpose, pass
`force=True`, for example `build_windows(records, force=True)` after changing the features.

## Results

Midterm, preliminary: 23 records, one split (16 train / 3 val / 4 test records), MAE in mmHg.
In this version `hr` was computed from the ECG R-peaks, so the PPG-only models also used ECG
information. It is now computed from the PPG peaks; the final results will replace this table.

| Model | SBP | DBP |
|---|---|---|
| Mean baseline | 15.18 | 15.87 |
| RF PPG-only | 22.82 | 16.78 |
| RF ECG+PPG | 21.64 | 18.20 |
| LSTM-GRU PPG-only | 15.39 | 17.52 |
| LSTM-GRU ECG+PPG fusion | 36.89 | 8.23 |

## Known limitations

- MIMIC-II waveform records are split by record id. Whether two records belong to the same
  patient is not checked.
- ICU patients at rest, not a wearable: motion artifacts are simulated.
- TFLite cannot convert the Keras 3 LSTM and GRU loops, so they are unrolled over all
  156 time steps for export, which makes the model file much larger than its 26k weights.

## Plan

- Final results with 100 records, cross-validation and the experiments above
- Edge Impulse: memory and time on Arduino Nano 33 BLE and STM32H7
