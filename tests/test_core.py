import numpy as np
import pandas as pd
import pytest
from src.core import DATA, INPUTS, FAULTS, features, validate, load_bundle, predict, risk_level, TARGET
from src.explain import explain
from src.reporting import maintenance_report
from src.vibration import VIB_MODEL,VIB_FEATURE_FILE,VIB_SAMPLE,assess_signal,extract
import joblib

@pytest.fixture(scope="module")
def raw(): return pd.read_csv(DATA)

@pytest.fixture(scope="module")
def model(): return load_bundle()

def test_data(raw):
    assert raw.shape==(10000,14)
    assert raw[TARGET].sum()==339

def test_features_no_leakage(raw):
    x=features(raw.head(8))
    assert x.shape==(8,9)
    assert not {"UDI","Product ID",TARGET,*FAULTS} & set(x.columns)
    assert np.isfinite(x).all().all()

def test_invalid(raw):
    with pytest.raises(ValueError): validate(raw[["Type"]].head())
    x=raw.head(2).copy();x["Type"]="INVALID"
    with pytest.raises(ValueError): validate(x)
    x=raw.head(2).copy();x[INPUTS[1]]=np.inf
    with pytest.raises(ValueError): validate(x)

def test_predictions(raw,model):
    results=predict(raw.iloc[:20],model)
    assert len(results)==20
    assert all(0<=r["score"]<=1 and r["level"] in {"LOW","MEDIUM","HIGH"} for r in results)
    assert all(set(r["fault_scores"])=={"TWF","HDF","PWF","OSF"} for r in results)
    assert risk_level(.2,.4)=="MEDIUM"
    assert risk_level(.4,.4)=="HIGH"
    assert risk_level(.1,.4)=="LOW"

def test_shap_and_report(raw,model):
    frame=raw.head(1)[INPUTS]
    e=explain(frame,model)
    assert len(e)==9 and np.isfinite(e.contribution).all()
    r=predict(frame,model)[0]
    report=maintenance_report(frame.iloc[0].to_dict(),r,model["model_name"])
    assert "Failure model score" in report and "LIMITATIONS" in report

def test_vibration():
    df=pd.read_csv(VIB_FEATURE_FILE)
    tr=df[df.split=="train"];te=df[df.split=="test"]
    assert not set(tr.recording) & set(te.recording)
    assert set(te.motor_load_hp)=={3}
    sample=pd.read_csv(VIB_SAMPLE).iloc[:,0]
    scores,features_=assess_signal(sample,joblib.load(VIB_MODEL))
    assert len(scores)==4 and abs(scores.sum()-1)<1e-6
    assert len(features_)==1
    with pytest.raises(ValueError): extract(np.zeros(2048))
