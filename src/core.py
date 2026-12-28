"""Shared feature engineering, validation and prediction utilities."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ai4i2020.csv"
ARTIFACT = ROOT / "models" / "maintai.joblib"
INPUTS = ["Type", "Air temperature [K]", "Process temperature [K]",
          "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
TARGET = "Machine failure"
FAULTS = {"TWF": "Tool wear", "HDF": "Heat dissipation", "PWF": "Power",
          "OSF": "Overstrain", "RNF": "Random failure"}
RANGES = {INPUTS[1]:(295.3,304.5), INPUTS[2]:(305.7,313.8),
          INPUTS[3]:(1168.,2886.), INPUTS[4]:(3.8,76.6), INPUTS[5]:(0.,253.)}
FEATURES = ["Product type (L=0, M=1, H=2)", *[n.replace("[","(").replace("]",")") for n in INPUTS[1:]],
            "Temperature difference (K)", "Mechanical power (W)", "Wear × torque"]
RECOMMENDATIONS = {
    "TWF": "Have a qualified technician review tool wear and replacement records.",
    "HDF": "Ask a qualified technician to inspect cooling and heat dissipation.",
    "PWF": "Have qualified personnel review power/load readings and rated operating limits.",
    "OSF": "Review tool wear and torque against the machine manufacturer's operating limits.",
}

def validate(frame):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Provide at least one sensor row.")
    missing = set(INPUTS) - set(frame.columns)
    if missing:
        raise ValueError("Missing input columns: " + ", ".join(sorted(missing)))
    x = frame[INPUTS].copy()
    x["Type"] = x["Type"].astype(str).str.strip().str.upper()
    if not x["Type"].isin(["L","M","H"]).all():
        raise ValueError("Type must be L, M or H.")
    for name in INPUTS[1:]:
        x[name] = pd.to_numeric(x[name], errors="coerce")
        if not np.isfinite(x[name]).all():
            raise ValueError(f"{name}: every value must be a finite number.")
    if (x[INPUTS[1:4]] <= 0).any().any() or (x[INPUTS[4:]] < 0).any().any():
        raise ValueError("Temperatures and rotational speed must be positive; torque and tool wear cannot be negative.")
    return x

def out_of_range(frame):
    x = validate(frame)
    result = []
    for _, row in x.iterrows():
        result.append([n for n,(low,high) in RANGES.items() if not low <= row[n] <= high])
    return result

def features(frame):
    x = validate(frame)
    z = pd.DataFrame(index=x.index)
    z[FEATURES[0]] = x["Type"].map({"L":0, "M":1, "H":2}).astype(float)
    for name in INPUTS[1:]:
        z[name.replace("[","(").replace("]",")")] = x[name].astype(float)
    z[FEATURES[-3]] = x[INPUTS[2]] - x[INPUTS[1]]
    z[FEATURES[-2]] = x[INPUTS[3]] * x[INPUTS[4]] * 2 * np.pi / 60
    z[FEATURES[-1]] = x[INPUTS[4]] * x[INPUTS[5]]
    return z

def load_bundle():
    return joblib.load(ARTIFACT)

def risk_level(score, threshold, low=None):
    low = threshold / 2 if low is None else low
    return "HIGH" if score >= threshold else "MEDIUM" if score >= low else "LOW"

def predict(frame, bundle):
    x = validate(frame)
    z = features(x)
    p = bundle["model"].predict_proba(z)[:,1]
    alarms = {}
    for fault, model in bundle["fault_models"].items():
        alarms[fault] = model.predict_proba(z)[:,1]
    warnings = out_of_range(x)
    rows = []
    for i, score in enumerate(p):
        level = risk_level(score,bundle["threshold"])
        scores = {f:float(v[i]) for f,v in alarms.items()}
        labels = [f for f,s in scores.items() if s >= bundle["fault_thresholds"][f]]
        labels = sorted(labels,key=lambda f:scores[f],reverse=True)
        # Independent fault flags may coexist. Do not imply a definite fault.
        advice = [RECOMMENDATIONS[f] for f in labels] if labels else []
        if warnings[i]:
            advice.insert(0,"Readings are outside the training dataset range; verify the sensor and request expert review.")
        if level == "HIGH":
            advice.insert(0,"Prioritize qualified maintenance review under the site's existing safety procedures.")
        elif level == "MEDIUM":
            advice.insert(0,"Schedule a qualified review and monitor the readings for changes.")
        else:
            advice.insert(0,"Continue routine monitoring according to the maintenance plan.")
        rows.append({"score":float(score),"level":level,
                     "predicted_failure":int(score >= bundle["threshold"]),
                     "fault_scores":scores,"faults":labels,"outside_range":warnings[i],
                     "recommendations":advice})
    return rows

def example(frame,index):
    return frame.iloc[[index]][INPUTS].copy()
