"""Train and evaluate models reproducibly. Run: python -m src.train"""
import json
import platform
import time
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    fbeta_score, roc_auc_score, average_precision_score, confusion_matrix,
    precision_recall_curve, roc_curve, balanced_accuracy_score, brier_score_loss)
from xgboost import XGBClassifier
from .core import ROOT, DATA, ARTIFACT, TARGET, FAULTS, features, INPUTS

SEED=42

def threshold_for(y,p):
    precision, recall, threshold = precision_recall_curve(y,p)
    f2 = 5 * precision[:-1] * recall[:-1] / np.maximum(4*precision[:-1]+recall[:-1],1e-12)
    return float(np.clip(threshold[np.argmax(f2)], 0.01, 0.99))

def evaluate(y,p,t):
    pred = (p >= t).astype(int)
    return {"accuracy":float(accuracy_score(y,pred)), "precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)), "f1":float(f1_score(y,pred,zero_division=0)),
            "f2":float(fbeta_score(y,pred,beta=2,zero_division=0)), "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
            "roc_auc":float(roc_auc_score(y,p)), "pr_auc":float(average_precision_score(y,p)),
            "brier":float(brier_score_loss(y,p)), "threshold":float(t),
            "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist(),
            "positive_support":int(y.sum())}

def estimator(name,y):
    if name=="Random Forest":
        return RandomForestClassifier(n_estimators=220,max_depth=14,min_samples_leaf=2,
                  class_weight="balanced_subsample",random_state=SEED,n_jobs=2)
    if name=="XGBoost":
        return XGBClassifier(n_estimators=250,max_depth=4,learning_rate=.06,
            subsample=.85,colsample_bytree=.9,reg_lambda=3,random_state=SEED,
            scale_pos_weight=float((y==0).sum()/max(1,(y==1).sum())),
            eval_metric="logloss",n_jobs=2,tree_method="hist")
    return DummyClassifier(strategy="most_frequent")

def main():
    start=time.time()
    raw=pd.read_csv(DATA)
    initial=len(raw)
    clean=raw.drop_duplicates().dropna(subset=INPUTS+[TARGET,*FAULTS]).reset_index(drop=True)
    x=features(clean); y=clean[TARGET].astype(int)
    tr, rest=train_test_split(np.arange(len(clean)),test_size=.4,stratify=y,random_state=SEED)
    va, te=train_test_split(rest,test_size=.5,stratify=y.iloc[rest],random_state=SEED)
    results={}; candidates={}; validation={}; curves={}
    for name in ["Majority baseline","Random Forest","XGBoost"]:
        model=estimator(name,y.iloc[tr])
        model.fit(x.iloc[tr],y.iloc[tr])
        pv=model.predict_proba(x.iloc[va])[:,1]; pt=model.predict_proba(x.iloc[te])[:,1]
        t=.5 if name=="Majority baseline" else threshold_for(y.iloc[va],pv)
        validation[name]=evaluate(y.iloc[va],pv,t)
        results[name]=evaluate(y.iloc[te],pt,t)
        pr,rc,_=precision_recall_curve(y.iloc[te],pt); fpr,tpr,_=roc_curve(y.iloc[te],pt)
        curves[name]={"precision":pr.tolist(),"recall":rc.tolist(),"fpr":fpr.tolist(),"tpr":tpr.tolist()}
        candidates[name]=(model,t)
        print(name, {k:round(results[name][k],4) for k in ["precision","recall","f1","roc_auc","pr_auc"]},flush=True)
    selected=max(["Random Forest","XGBoost"],key=lambda name:validation[name]["pr_auc"])
    model,t=candidates[selected]
    fault_models={}; fault_thresholds={}; fault_metrics={}
    for f in ["TWF","HDF","PWF","OSF"]:
        yf=clean[f].astype(int)
        m=estimator("XGBoost",yf.iloc[tr])
        m.fit(x.iloc[tr],yf.iloc[tr])
        pva=m.predict_proba(x.iloc[va])[:,1]; pte=m.predict_proba(x.iloc[te])[:,1]
        ft=threshold_for(yf.iloc[va],pva)
        fault_models[f]=m; fault_thresholds[f]=ft; fault_metrics[f]=evaluate(yf.iloc[te],pte,ft)
        print(f,"F1",round(fault_metrics[f]["f1"],4),"support",fault_metrics[f]["positive_support"],flush=True)
    bundle={"model":model,"model_name":selected,"threshold":t,"fault_models":fault_models,
            "fault_thresholds":fault_thresholds,"versions":{"python":platform.python_version(),
            "sklearn":sklearn.__version__,"xgboost":xgboost.__version__,"numpy":np.__version__}}
    stats={"dataset_rows":initial,"clean_rows":len(clean),"missing_cells":int(raw.isna().sum().sum()),
           "duplicate_rows":int(raw.duplicated().sum()),"failures":int(y.sum()),
           "fault_counts":{f:int(clean[f].sum()) for f in FAULTS},
           "split":{"train":len(tr),"validation":len(va),"test":len(te),"test_failures":int(y.iloc[te].sum())},
           "selected_model":selected,"threshold":t,"test_metrics":results,"validation_metrics":validation,
           "fault_metrics":fault_metrics,"curves":curves,"versions":bundle["versions"]}
    (ROOT/"models").mkdir(exist_ok=True); (ROOT/"reports").mkdir(exist_ok=True)
    joblib.dump(bundle,ARTIFACT,compress=3)
    (ROOT/"reports"/"metrics.json").write_text(json.dumps(stats,indent=2))
    # Preserve split IDs for reproducibility and transparent demo provenance.
    split=pd.DataFrame({"UDI":clean["UDI"],"split":""})
    split.loc[tr,"split"]="train";split.loc[va,"split"]="validation";split.loc[te,"split"]="test"
    split.to_csv(ROOT/"reports"/"split.csv",index=False)
    demo=clean.iloc[te].copy()
    demo["model_score"]=model.predict_proba(x.iloc[te])[:,1]
    demo.sort_values("model_score").to_csv(ROOT/"reports"/"holdout_examples.csv",index=False)
    clean.iloc[te[:20]][INPUTS].to_csv(ROOT/"data"/"sample_batch.csv",index=False)
    print(f"Selected {selected}, threshold={t:.3f}. Training completed in {time.time()-start:.1f}s.",flush=True)

if __name__=="__main__":
    main()
