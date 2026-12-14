# Cuffless blood pressure estimation from PPG and ECG

University course project (AI and Deep Learning, Ala-Too International University):
Continuous Non-Invasive Blood Pressure Estimation using Wearable PPG and ECG Sensor Fusion.

**Research question.** How does feature-level sensor fusion of ECG and PPG signals outperform
single-modal PPG in cuffless BP estimation under motion artifacts?

## Method

- **Data.** PhysioNet MIMIC-II waveform database (mimic2wdb), 125 Hz, ECG + PLETH (PPG) + ABP.
  The first 200 usable records in a fixed random order; the first 8 minutes of up to 3
  segments of at least 5 minutes each.
- **Windows.** Band-pass filters (ECG 0.5-40 Hz, PPG 0.5-8 Hz), 5 s windows with a 2.5 s step,
  at most 300 windows per record taken evenly over time, so that every person has a similar
  weight.
- **Labels.** SBP and DBP are the medians of the ABP peaks and troughs in the window. Windows
  with unstable ABP beats (std over 15 mmHg) or values outside 80-200 / 40-120 mmHg are dropped.
- **Features.** 11 PPG morphology features (heart rate, beat interval variability, amplitude,
  rise and decay time, widths at 25, 50 and 75 % of the amplitude, normalized maximum slope,
  area ratio, b/a ratio of the second derivative) and 5 ECG features (ECG heart rate and the
  pulse arrival time from the R-peak to the PPG foot, steepest upstroke and peak, and its
  variability). A window is kept only if the heart rates from ECG and PPG agree within 15 %.
- **Models.** Mean baseline; Random Forest on the PPG features and on all features (pure
  feature-level fusion); a lightweight network (Conv1D, LSTM(32), GRU(32), joined with the
  features) in three versions: PPG-only, PPG signal with PPG and ECG features (feature
  fusion), and both signals with all features (full fusion).
- **Two settings.**
  - absolute: the BP of a new person from the signals alone;
  - calibrated: the BP over the first 2 minutes of a person is known, as from a cuff, and the
    models predict the change from it, using the change of every feature since then. The
    reference here is "calibration only", which predicts that BP does not change.
- **Evaluation.** Patient-wise 5-fold cross-validation (a record is never in train and test
  at once); normalization from train records only; early stopping on validation records.
  MAE, Bland-Altman bias and 95 % limits of agreement, per-record paired comparison of fusion
  and PPG-only with the Wilcoxon signed-rank test, execution time.
- **Motion artifacts.** Gaussian noise, 0.5-3 Hz motion waves and spikes at 0.25, 0.5 and 1.0
  times the signal std, added to the PPG only or to both signals of the test windows; the
  signals are filtered again and the features recomputed. Config E trains the final model on
  noisy copies of half of the train windows.
- **Deployment.** The networks are converted to TFLite (float32, int8 weights, full int8) for
  Edge Impulse.

All thresholds and the final configuration were fixed before the run that produced the results.
Two checks were added after these results were known and are marked as such in the notebook:
the correlation of every feature with BP inside each record, and the gain from fusion on noisy
windows per record.

## Configurations

| Config | Features | Signal scaling | Dropout | Conv blocks | Noisy training |
|---|---|---|---|---|---|
| A | 6 basic | train mean and std | 0 | 2 | no |
| B | all 16 | train mean and std | 0 | 2 | no |
| C | all 16 | per window | 0.3 | 2 | no |
| D (final) | all 16 | per window | 0.3 | 3 | no |
| E | all 16 | per window | 0.3 | 3 | yes |

## Structure

```
config.py                   paths and all parameters
src/download.py             download from PhysioNet
src/preprocessing.py        filtering, labels
src/features.py             PPG and ECG features, quality check
src/dataset.py              windows, calibration, folds, normalization
src/noise.py                motion artifacts
src/models.py               network
src/train.py                Random Forest and network training
src/evaluate.py             MAE, Bland-Altman, timing, figures
src/experiments.py          cross-validation, fusion test, noise test, ablation
src/checks.py               later checks: fusion under noise, features against BP
src/deploy.py               TFLite conversion
notebooks/colab_main.ipynb  runs all stages
results/                    committed tables and figures
```

## Run in Colab

Open `notebooks/colab_main.ipynb` from GitHub (File, Open notebook, GitHub tab), choose a GPU
runtime (Runtime, Change runtime type, T4 GPU) and run all cells. The code is cloned to
`MyDrive/bp-estimation`, data and models are kept in `MyDrive/bp`.

## Run in Kaggle

Create a notebook, File, Import Notebook, and give the GitHub link of
`notebooks/colab_main.ipynb`. In the notebook settings turn on Internet (needs a verified phone
number) and a GPU accelerator. Use Save Version, Save and Run All, so the run continues in the
background. Code and data are kept in `/kaggle/working`; when the run is done, download
`bp/results` from the Output tab.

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

Downloaded records, windows per record, trained networks with their history and the noise test
of every fold are saved in the data folder and loaded on the next run. A saved network is
reused only if it was trained with the same settings on the same records. To redo a stage on
purpose, pass `force=True`.

## Edge Impulse

The `.tflite` files and `*_normalization.json` of the fold 0 networks are in
`MyDrive/bp/cv/<setting>/D/fold0`. In Edge Impulse create a project, choose Bring your own
model, upload a `.tflite` file and pick a target board (Arduino Nano 33 BLE Sense, an STM32H7
board). The model page then shows the estimated RAM, flash and latency on that board. These
are estimates of Edge Impulse, not measurements on a real board.

## Results

### Version 1 (first run, 91 records)

The first full run used 100 records (91 with windows), 6 features, one network type and no
calibration-based models. Patient-wise 5-fold cross-validation, MAE in mmHg
([results/v1](results/v1)):

| Model | SBP | DBP |
|---|---|---|
| Mean baseline | 21.90 +- 0.69 | 10.99 +- 1.35 |
| RF PPG-only | 23.40 +- 3.30 | 12.27 +- 0.74 |
| RF ECG+PPG | 21.74 +- 3.51 | 12.13 +- 0.88 |
| LSTM-GRU PPG-only | 21.91 +- 2.10 | 11.62 +- 1.57 |
| LSTM-GRU fusion | 22.21 +- 1.90 | 12.14 +- 1.55 |

No model was better than the mean baseline. Removing each patient's offset measured over the
first 2 minutes roughly halved the error, but the calibrated mean (13.30 / 6.65) was still
better than every calibrated model. Under simulated artifacts the fusion network lost more
accuracy than the PPG-only network. These results led to version 2: more records, more
features, quality checks, a calibration-based setting, a third fusion model, regularization,
a lighter network and training with artifacts.

### Version 2

Pending: run the notebook and copy the tables from `MyDrive/bp/results` to `results/`.

## Known limitations

- Records are split by MIMIC-II record id. Whether two records belong to the same patient is
  not checked.
- ICU patients at rest, not a wearable: motion artifacts are simulated.
- The pulse arrival time measured from the R-peak includes the pre-ejection period of the heart
  and any delay of the monitor, not only the pulse transit time.
- The 8 minutes per segment, 300 windows per record and the quality thresholds are our own
  choices, made to give every person a similar weight and to fit into a free Colab session.
- TFLite cannot convert the Keras 3 LSTM and GRU loops, so they are unrolled for export, which
  makes the model file much larger than its weights.
- The assignment lists PyTorch. TensorFlow/Keras is used because Edge Impulse and TFLite Micro
  take Keras models directly.
