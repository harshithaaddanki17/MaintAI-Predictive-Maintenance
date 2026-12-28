"""Separate CWRU bearing vibration classification.
Build data: python -m src.vibration --raw-dir /path/to/cwru
Source: https://engineering.case.edu/bearingdatacenter
"""
import argparse
import json
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
import joblib
from scipy.io import loadmat
from scipy.stats import kurtosis,skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix,classification_report
from .core import ROOT

CLASSES=["Normal","Inner race fault","Ball fault","Outer race fault"]
WINDOW=2048
RECORDINGS={label:[base+i for i in range(4)] for label,base in zip(CLASSES,[97,105,118,130])}
VIB_FEATURES=["rms","std","peak","peak_to_peak","crest_factor","kurtosis","skewness","mean_abs","impulse_factor","shape_factor"]
VIB_MODEL=ROOT/"models"/"vibration.joblib"
VIB_FEATURE_FILE=ROOT/"data"/"cwru_window_features.csv"
VIB_SAMPLE=ROOT/"data"/"cwru_test_example_signals.csv"
VIB_METRICS=ROOT/"reports"/"vibration_metrics.json"

def extract(signal):
    x=np.asarray(signal,dtype=float).ravel()
    if len(x)!=WINDOW or not np.isfinite(x).all():
        raise ValueError(f"Each window needs exactly {WINDOW} finite numeric readings.")
    rms=float(np.sqrt(np.mean(x**2))); peak=float(np.max(np.abs(x))); mean_abs=float(np.mean(np.abs(x)))
    if np.std(x)<1e-12: raise ValueError("Constant vibration window; check sensor readings.")
    return [rms,float(np.std(x)),peak,float(np.ptp(x)),peak/max(rms,1e-12),
            float(kurtosis(x,fisher=False)),float(skew(x)),mean_abs,
            peak/max(mean_abs,1e-12),rms/max(mean_abs,1e-12)]

def windows(x):
    x=np.asarray(x,dtype=float).ravel()
    for i in range(0,len(x)-WINDOW+1,WINDOW):
        yield x[i:i+WINDOW]

def original_signal(raw_dir,record):
    directory=Path(raw_dir)
    key=f"X{record:03d}_DE_time"
    # The official 99.mat contains both 98 and 99 variables.
    options=[directory/f"{record}.mat",directory/f"{record}_new.mat"]
    if record==98: options.append(directory/"99.mat")
    for path in options:
        if path.exists():
            try:
                d=loadmat(path)
                if key in d: return d[key].ravel()
            except Exception: pass
    directory.mkdir(parents=True,exist_ok=True)
    file_id=99 if record==98 else record
    url=f"https://engineering.case.edu/sites/default/files/{file_id}.mat"
    path=directory/f"{file_id}.mat"
    urllib.request.urlretrieve(url,path)
    return loadmat(path)[key].ravel()

def build(raw_dir):
    records=[]; sample={}
    for fault,ids in RECORDINGS.items():
        for load,rec in enumerate(ids):
            x=original_signal(raw_dir,rec)
            w=list(windows(x))
            # Use the same number of non-overlapping windows per recording.
            for i,segment in enumerate(w[:50]):
                records.append({"recording":rec,"motor_load_hp":load,"condition":fault,
                    "window_index":i,"split":"test" if load==3 else "train",
                    **dict(zip(VIB_FEATURES,extract(segment)))})
            if load==3: sample[fault]=w[0]
    pd.DataFrame(records).to_csv(VIB_FEATURE_FILE,index=False)
    pd.DataFrame(sample).to_csv(VIB_SAMPLE,index=False)
    train()

def train():
    df=pd.read_csv(VIB_FEATURE_FILE)
    tr=df[df.split=="train"];te=df[df.split=="test"]
    model=RandomForestClassifier(n_estimators=180,class_weight="balanced",random_state=42,n_jobs=2,min_samples_leaf=2)
    model.fit(tr[VIB_FEATURES],tr.condition);pred=model.predict(te[VIB_FEATURES])
    # Test split is entire recordings at unseen motor load, not random windows.
    metrics={"train_windows":len(tr),"test_windows":len(te),"train_recordings":sorted(tr.recording.unique().tolist()),
             "test_recordings":sorted(te.recording.unique().tolist()),"accuracy":accuracy_score(te.condition,pred),
             "balanced_accuracy":balanced_accuracy_score(te.condition,pred),
             "macro_f1":f1_score(te.condition,pred,average="macro"),
             "labels":CLASSES,"confusion_matrix":confusion_matrix(te.condition,pred,labels=CLASSES).tolist(),
             "classification_report":classification_report(te.condition,pred,output_dict=True,zero_division=0)}
    VIB_METRICS.write_text(json.dumps(metrics,indent=2))
    joblib.dump(model,VIB_MODEL,compress=3)
    print(json.dumps({k:metrics[k] for k in ["train_windows","test_windows","accuracy","macro_f1"]},indent=2))

def assess_signal(signal,model):
    rows=[]
    for w in windows(signal):
        rows.append(extract(w))
    if not rows: raise ValueError(f"At least {WINDOW} readings required.")
    frame=pd.DataFrame(rows,columns=VIB_FEATURES)
    scores=model.predict_proba(frame).mean(axis=0)
    return pd.Series(scores,index=model.classes_).sort_values(ascending=False),frame

def render(st,plot):
    import plotly.express as px
    if not VIB_MODEL.exists(): st.info("Train the bearing model with python -m src.vibration --train-only.");return
    mm=json.loads(VIB_METRICS.read_text())
    model=joblib.load(VIB_MODEL); samples=pd.read_csv(VIB_SAMPLE)
    c1,c2,c3=st.columns(3)
    c1.metric("Held-out load accuracy",f"{mm['accuracy']:.1%}")
    c2.metric("Macro F1",f"{mm['macro_f1']:.3f}")
    c3.metric("Test windows",mm["test_windows"])
    st.caption("Training loads 0–2 HP; test load 3 HP, four entire recordings. Same experimental apparatus and seeded faults; not a generalized bearing or life prediction.")
    mode=st.radio("Signal source",["Test recording example","Upload one-column vibration CSV"],horizontal=True)
    label=None
    if mode=="Test recording example":
        label=st.selectbox("Experimental waveform",CLASSES)
        signal=samples[label].to_numpy()
        st.caption("Actual held-out CWRU drive-end accelerometer samples.")
    else:
        upload=st.file_uploader("CSV with one numeric acceleration column and a header",type="csv")
        if upload is None: return
        try:
            x=pd.read_csv(upload)
            if x.shape[1]!=1: raise ValueError("Use exactly one acceleration column.")
            signal=pd.to_numeric(x.iloc[:,0],errors="raise").to_numpy()
            if not np.isfinite(signal).all(): raise ValueError("Non-finite input.")
            if len(signal)>1000000: raise ValueError("Limit upload to 1,000,000 samples.")
        except Exception as exc: st.error(str(exc));return
    try:
        scores,ff=assess_signal(signal,model)
    except ValueError as exc: st.error(str(exc));return
    left,right=st.columns([1.3,1])
    with left:
        st.subheader("Vibration signal")
        sig=pd.DataFrame({"Sample":np.arange(min(len(signal),8192)),"Acceleration":signal[:8192]})
        plot(px.line(sig,x="Sample",y="Acceleration",color_discrete_sequence=["#267c92"]))
    with right:
        st.subheader("Predicted bearing condition")
        st.info(f"{scores.index[0]} · mean window score {scores.iloc[0]:.1%}")
        plot(px.bar(scores.rename("Model score").reset_index().rename(columns={"index":"Condition"}),x="Model score",y="Condition",orientation="h",color_discrete_sequence=["#267c92"]))
        if label is not None: st.caption("Recorded experimental condition: "+label)
    st.caption(f"{len(ff)} nonoverlapping {WINDOW}-sample window(s); incomplete trailing samples are ignored. Time-domain statistics only; input units and acquisition settings must match the benchmark for meaningful use.")
    with st.expander("Extracted time-domain features"):
        st.dataframe(ff,width="stretch")
    st.markdown("Source: [Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file). Experimental condition classification is separate from the synthetic AI4I risk model.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--train-only",action="store_true")
    p.add_argument("--raw-dir",default=str(ROOT/"data"/"cwru_original"))
    args=p.parse_args()
    if args.train_only: train()
    else: build(args.raw_dir)
