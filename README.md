# MaintAI
## AI-Based Industrial Machine Failure Prediction and Predictive Maintenance System

A reproducible industrial AI **research prototype** with sensor-based risk classification, fault flags, explainability, a maintenance report, batch monitoring, and a separate vibration diagnosis model. No API keys, IoT hardware, paid services, or cloud deployment required.

### Quick start (Windows / VS Code)

Extract the ZIP; open the **MaintAI** folder in VS Code. Python **3.12 (64-bit)** is recommended. In the VS Code terminal:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If you prefer, double-click `run_windows.bat` from the extracted MaintAI folder. First-time dependency installation needs internet. The browser opens the Streamlit app at localhost:8501. No model training is necessary because trained artifacts are included. Stop the app with Ctrl+C in the terminal.

The pre-trained pickle/joblib artifacts were created for these pinned dependency versions. Load only trusted model artifacts. If compatibility problems arise, retrain the models with the installed dependencies:

```powershell
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.vibration --train-only
```

Run tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### Application pages

1. **Overview** — benchmark counts, sensor distributions, fault counts.
2. **Machine assessment** — manual sensor data, held-out examples, failure score, risk tiers, four independently modeled fault flags, real TreeSHAP explanations, and downloadable maintenance text.
3. **Batch monitoring** — CSV upload, sample batch replay, individual risk rankings/alerts and CSV export.
4. **Model evaluation** — Random Forest/XGBoost vs majority baseline; held-out accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, precision–recall curve, metrics for independent fault models.
5. **Vibration diagnosis** — supervised bearing-condition classification of CWRU test waveforms or uploaded 1-column signal CSV; separate Random Forest and held-out-recording metrics.
6. **Project details** — methodology, scope and limitations.

### Reproducible methodology

**Main dataset:** AI4I 2020 Predictive Maintenance, UCI. 10,000 synthetic benchmark records. Inputs: quality type (L/M/H), air/process temperature in Kelvin, speed in RPM, torque in Nm, tool wear in minutes. Target: Machine failure (0/1). IDs, all outcomes and fault labels are excluded from predictor inputs. Features: original six plus temperature differential, estimated mechanical power (torque × RPM × 2π/60), tool wear × torque. No missing or duplicate rows found in the downloaded source. Do not merge CWRU into AI4I, as records represent different equipment/settings.

Train/validation/test split is 60/20/20 by rows, stratified on overall machine failure, random seed 42. Class weights address imbalance; no oversampling of the test set. Choose the main model by validation average precision (PR-AUC as average precision). Choose high-risk cutoff on validation F2, emphasizing recall. Report test metrics once on the untouched holdout. Medium-risk cutoff is half the high threshold, an unvalidated presentation heuristic. Output scores are not calibrated probabilities. Compare an always-normal majority baseline, Random Forest, and XGBoost.

Faults are **multi-label**, not mutually exclusive classes. Four independent XGBoost models infer TWF, HDF, PWF and OSF from the same inputs and use separate validation-based F2 thresholds. RNF is randomly generated and cannot reliably be inferred from these sensors; it is counted historically but not modeled. TWF has scarce examples and poor test performance; interpret flags cautiously. Local TreeSHAP explains the actual selected model, not a hardcoded chart.

**Vibration dataset:** CWRU Bearing Data Center, normal and 0.007-inch seeded faults (inner race, ball, outer race at 6 o'clock), drive-end signals. 16 recordings (four conditions at four motor loads), 50 non-overlapping windows of 2,048 readings per recording, 10 statistical features (RMS, standard deviation, peak, peak-to-peak, crest factor, kurtosis, skewness, mean absolute value, impulse factor and shape factor). Train on loads 0–2 HP, test on entire recordings from load 3 HP. Same lab apparatus and bearing fault families; not a test on unseen factories or unseen fault diameters. This is a condition classifier, not a time-to-failure forecast. The project ships derived window features and four short held-out example signals; original full MATLAB files remain available at the source below. The normal recording sampling settings may differ from some faulty recordings; time-domain features are used instead of frequency claims.

### Repository layout

```text
MaintAI/
  app.py                         Streamlit application
  requirements.txt               Tested dependency versions
  run_windows.bat                Windows launch helper
  data/                          AI4I CSV, CWRU features/examples, sample batch
  src/core.py                    Validation, features, predictions and risk logic
  src/train.py                   Reproducible main/fault model training
  src/explain.py                 TreeSHAP explanations
  src/reporting.py               Rule-based maintenance reports
  src/vibration.py               Vibration extraction, training and UI
  models/                        Pre-trained models
  reports/                       Metrics, split IDs and holdout examples
  tests/                         Automated functional and app smoke tests
  DEMO_GUIDE.md                   Presentation and interview notes
  DATA_SOURCES.md                Dataset attribution and reconstruction
```

### Limits

No real-time IoT connectivity, actual factory deployment, calibrated risk probability, prospective warning horizon, maintenance certification, or RUL data. AI4I is synthetic. Since no future-horizon labels exist, the model estimates failure status risk from a snapshot, not exactly when a machine will break. Random row splitting may overstate generalization for temporally correlated data. Maintenance guidance is a rule-based review aid, not generative AI and not a substitute for qualified engineers and site safety procedures. All claims and results refer to the included data and documented splits.
