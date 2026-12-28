"""MaintAI: Streamlit dashboard. Launch with python -m streamlit run app.py."""
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.core import ROOT, DATA, ARTIFACT, INPUTS, TARGET, FAULTS, load_bundle, predict, validate, features
from src.reporting import maintenance_report

st.set_page_config(page_title="MaintAI | Predictive maintenance",page_icon="⚙️",layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2.1rem; padding-bottom: 2.5rem; max-width: 1350px;}
[data-testid="stMetric"] {border:1px solid #dce4eb;border-radius:12px;padding:15px 17px;background:#fff;}
[data-testid="stMetricLabel"] {color:#526275;}
[data-testid="stSidebar"] {background:#edf3f7;}
h1,h2,h3 {letter-spacing:-.035em;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius:12px;}
</style>""",unsafe_allow_html=True)

@st.cache_data
def data():
    return pd.read_csv(DATA)

@st.cache_data
def metrics():
    return json.loads((ROOT/"reports"/"metrics.json").read_text())

@st.cache_resource
def bundle():
    return load_bundle()

@st.cache_data
def examples():
    return pd.read_csv(ROOT/"reports"/"holdout_examples.csv")

if not ARTIFACT.exists() or not (ROOT/"reports"/"metrics.json").exists():
    st.error("Model artifacts missing. Run python -m src.train from the project folder, then refresh.")
    st.stop()
try:
    d=data(); b=bundle(); m=metrics()
except Exception as exc:
    st.error(f"Could not load the data or models: {exc}. Reinstall requirements and run python -m src.train.")
    st.stop()

with st.sidebar:
    st.title("⚙ MaintAI")
    st.caption("INDUSTRIAL INTELLIGENCE")
    page=st.radio("Workspace",["Overview","Machine assessment","Batch monitoring","Model evaluation","Vibration diagnosis","Project details"],label_visibility="collapsed")
    st.divider()
    st.caption("ACTIVE MODEL")
    st.write("**"+b["model_name"]+"**")
    st.caption("DATA SOURCE")
    st.write("AI4I 2020 · synthetic benchmark")
    st.caption("Research prototype • no live IoT connection")

COLORS={"LOW":"#158467","MEDIUM":"#cf8b20","HIGH":"#d84b4b"}
def plot(fig):
    fig.update_layout(margin=dict(l=8,r=8,t=20,b=10),font=dict(family="Arial",color="#263849"),paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig,width="stretch")

def heading(title,subtitle):
    st.title(title);st.caption(subtitle)

def level_message(result):
    score,level=result["score"],result["level"]
    msg=f"{level} risk · model score {score:.1%}"
    if level=="HIGH": st.error(msg)
    elif level=="MEDIUM": st.warning(msg)
    else: st.success(msg)
    if result["outside_range"]:
        st.warning("Outside AI4I training range: "+", ".join(result["outside_range"])+". Treat predictions with caution.")

def render_assessment(frame,result,identifier):
    left,right=st.columns([1.1,1])
    with left:
        with st.container(border=True):
            st.subheader("Failure risk")
            level_message(result)
            fig=go.Figure(go.Indicator(mode="gauge+number",value=result["score"]*100,
                 number={"suffix":"%","font":{"size":35}},gauge={"axis":{"range":[0,100]},
                 "bar":{"color":COLORS[result["level"]]},"steps":[
                     {"range":[0,b["threshold"]*50],"color":"#dff4ed"},
                     {"range":[b["threshold"]*50,b["threshold"]*100],"color":"#faedce"},
                     {"range":[b["threshold"]*100,100],"color":"#fce4e4"}],
                 "threshold":{"line":{"color":"#13293b","width":3},"value":b["threshold"]*100}}))
            fig.update_layout(height=245,margin=dict(t=20,b=15,l=25,r=25))
            st.plotly_chart(fig,width="stretch")
            st.caption("Model score, not a calibrated probability or future failure date. High threshold is selected on validation data.")
    with right:
        with st.container(border=True):
            st.subheader("Suspected fault types")
            fs=pd.DataFrame([{"Fault":FAULTS[f],"Score":s,"Flag":"Review" if f in result["faults"] else "Not flagged"} for f,s in result["fault_scores"].items()])
            st.dataframe(fs,column_config={"Score":st.column_config.ProgressColumn("Model score",min_value=0,max_value=1,format="%.2f")},hide_index=True,width="stretch")
            if result["faults"]: st.write("Flagged: **"+", ".join(FAULTS[f] for f in result["faults"])+"**")
            else: st.caption("No modeled fault type passed its validation threshold.")
            st.caption("Independent fault flags may coexist. Tool-wear detection performed poorly on the test set; RNF is not inferred.")
    st.subheader("Why did the model predict this?")
    try:
        from src.explain import explain
        e=explain(frame,b)
        e["Direction"]=np.where(e.contribution>=0,"Raises score","Lowers score")
        fig=px.bar(e.sort_values("contribution",key=lambda x:x.abs()),x="contribution",y="feature",orientation="h",color="Direction",
                   color_discrete_map={"Raises score":"#d84b4b","Lowers score":"#158467"},hover_data=["value"])
        fig.update_layout(height=365,xaxis_title="Signed SHAP contribution (model output units)",yaxis_title="",legend_title="")
        plot(fig)
        st.caption("TreeSHAP attributes the selected model output to input and engineered features. XGBoost uses raw log-odds; Random Forest uses class probability units. Associations are not causal proof.")
    except Exception as exc:
        st.warning(f"SHAP explanation unavailable: {exc}. Prediction remains available.")
    st.subheader("Maintenance review")
    for advice in result["recommendations"]: st.markdown("- "+advice)
    txt=maintenance_report(frame.iloc[0].to_dict(),result,b["model_name"],identifier)
    st.download_button("Download maintenance report",txt,file_name="maintenance_assessment.txt",mime="text/plain")

if page=="Overview":
    heading("Machine health overview","Historical benchmark records • AI4I predictive maintenance")
    a,c,e,f=st.columns(4)
    a.metric("Sensor records",f"{len(d):,}");c.metric("Recorded failures",f"{d[TARGET].sum():,}")
    e.metric("Recorded failure rate",f"{d[TARGET].mean():.2%}");f.metric("Healthy records",f"{(d[TARGET]==0).sum():,}")
    st.divider()
    l,r=st.columns([1,1])
    with l:
        st.subheader("Recorded failure types")
        df=pd.DataFrame({"Failure type":list(FAULTS.values()),"Records":[d[k].sum() for k in FAULTS]})
        plot(px.bar(df.sort_values("Records"),x="Records",y="Failure type",orientation="h",color_discrete_sequence=["#267c92"]))
        st.caption("Some records have multiple labels; counts are not mutually exclusive.")
    with r:
        st.subheader("Operating conditions")
        sample=d.sample(2500,random_state=42).copy()
        sample["Recorded condition"]=sample[TARGET].map({0:"Normal",1:"Failure"})
        plot(px.scatter(sample,x=INPUTS[3],y=INPUTS[4],color="Recorded condition",opacity=.72,
                   color_discrete_map={"Normal":"#90b2c1","Failure":"#d84b4b"},labels={INPUTS[3]:"Speed (rpm)",INPUTS[4]:"Torque (Nm)"}))
    st.subheader("Sensor distributions")
    selected=st.selectbox("Choose sensor",INPUTS[1:])
    plot(px.histogram(d,x=selected,color_discrete_sequence=["#267c92"],nbins=45))
    st.info("Use Machine assessment for interactive predictions or Batch monitoring to analyze multiple records. This overview displays historical dataset labels, not live machines.")

elif page=="Machine assessment":
    heading("Machine assessment","Enter operating conditions or load an unseen test record to demonstrate the trained model.")
    ex=examples()
    presets={"Manual input":None,"Low-score held-out example":ex.iloc[0],
             "Mid-score held-out example":ex.iloc[(ex.model_score-b["threshold"]*.75).abs().argmin()],
             "High-score held-out example":ex.iloc[-1]}
    selection=st.selectbox("Input preset",list(presets.keys()))
    row=presets[selection]; defaults=dict(zip(INPUTS,["M",300.,310.,1500.,40.,100.])) if row is None else row[INPUTS].to_dict()
    with st.form("assessment"):
        st.write("**Operating measurements**")
        c1,c2,c3=st.columns(3)
        typ=c1.selectbox("Product quality type",["L","M","H"],index=["L","M","H"].index(defaults["Type"]),key="type"+selection)
        air=c2.number_input("Air temperature (K)",min_value=1.,value=float(defaults[INPUTS[1]]),step=.1,key="air"+selection)
        process=c3.number_input("Process temperature (K)",min_value=1.,value=float(defaults[INPUTS[2]]),step=.1,key="process"+selection)
        rpm=c1.number_input("Rotational speed (rpm)",min_value=1.,value=float(defaults[INPUTS[3]]),step=1.,key="rpm"+selection)
        torque=c2.number_input("Torque (Nm)",min_value=0.,value=float(defaults[INPUTS[4]]),step=.1,key="torque"+selection)
        wear=c3.number_input("Tool wear (min)",min_value=0.,value=float(defaults[INPUTS[5]]),step=1.,key="wear"+selection)
        st.caption("Temperature is in Kelvin (°C + 273.15). Vibration is a separate diagnosis page.")
        submitted=st.form_submit_button("Assess machine",type="primary",width="stretch")
    if submitted:
        frame=pd.DataFrame([[typ,air,process,rpm,torque,wear]],columns=INPUTS)
        try:
            result=predict(frame,b)[0]
            st.session_state["assessment_result"]=(selection,frame,result)
        except ValueError as exc: st.error(str(exc))
    saved=st.session_state.get("assessment_result")
    if saved and saved[0]==selection:
        render_assessment(saved[1],saved[2],selection)
        if row is not None:
            # Ground truth shown only when inputs match original record.
            unchanged=all(str(saved[1].iloc[0][k])==str(defaults[k]) if k=="Type" else np.isclose(float(saved[1].iloc[0][k]),float(defaults[k])) for k in INPUTS)
            if unchanged:
                with st.expander("Reveal actual held-out label"):
                    st.write(f"Record UDI {int(row['UDI'])} · Recorded failure: **{int(row[TARGET])}**")
                    st.write("Recorded types: "+(", ".join(FAULTS[k] for k in FAULTS if int(row[k])==1) or "None"))

elif page=="Batch monitoring":
    heading("Batch monitoring","Upload sensor data or replay a held-out test sample. No hardware connection is required.")
    template=pd.read_csv(ROOT/"data"/"sample_batch.csv")
    st.download_button("Download CSV input template",template.to_csv(index=False),"sample_batch.csv","text/csv")
    mode=st.radio("Source",["Held-out demonstration","Upload CSV"],horizontal=True)
    if mode=="Held-out demonstration":
        ex=examples()
        st.caption("Selected held-out records cover low, medium and high model scores. This is a curated demo, not a representative live fleet.")
        frame=pd.concat([ex.iloc[:8],ex.iloc[(ex.model_score-b["threshold"]*.75).abs().argsort()[:4]],ex.iloc[-8:]],ignore_index=True).drop_duplicates("UDI").reset_index(drop=True)
    else:
        upload=st.file_uploader("Upload CSV containing all six input columns",type="csv")
        if upload is None: st.stop()
        try:
            frame=pd.read_csv(upload)
        except Exception as exc: st.error(str(exc));st.stop()
        if len(frame)>20000: st.error("Upload at most 20,000 rows.");st.stop()
    try:
        result=predict(frame,b)
    except ValueError as exc: st.error(str(exc));st.stop()
    output=frame[INPUTS].copy()
    output.insert(0,"Record",frame["UDI"].astype(str) if "UDI" in frame else [f"ROW-{i+1}" for i in range(len(frame))])
    output["Failure score"]=[round(z["score"],4) for z in result]
    output["Risk"]=[z["level"] for z in result]
    output["Suspected faults"]=[", ".join(FAULTS[k] for k in z["faults"]) or "None flagged" for z in result]
    output["Range warning"]=[", ".join(z["outside_range"]) for z in result]
    output["Review action"]=[" ".join(z["recommendations"]) for z in result]
    a,c,e,f=st.columns(4);a.metric("Records",len(output))
    c.metric("Low",int((output.Risk=="LOW").sum()));e.metric("Medium",int((output.Risk=="MEDIUM").sum()));f.metric("High",int((output.Risk=="HIGH").sum()))
    fig=px.bar(output,x="Record",y="Failure score",color="Risk",color_discrete_map=COLORS)
    fig.update_layout(yaxis_tickformat=".0%",height=330); plot(fig)
    st.dataframe(output.sort_values("Failure score",ascending=False),hide_index=True,width="stretch")
    st.download_button("Export assessed records",output.to_csv(index=False),"batch_assessment.csv","text/csv")

elif page=="Model evaluation":
    heading("Model evaluation","60% train · 20% validation · 20% untouched test | split by row, stratified on failure")
    results=m["test_metrics"]
    selected=results[b["model_name"]]
    a,c,e,f=st.columns(4)
    a.metric("Test recall",f"{selected['recall']:.1%}");c.metric("Test precision",f"{selected['precision']:.1%}")
    e.metric("Test F1",f"{selected['f1']:.3f}");f.metric("Test PR-AUC",f"{selected['pr_auc']:.3f}")
    st.write(f"Selected **{b['model_name']}** by validation PR-AUC; classification threshold selected using validation F2. Test set: {m['split']['test']:,} rows, including {m['split']['test_failures']} failures.")
    table=pd.DataFrame(results).T[["accuracy","precision","recall","f1","balanced_accuracy","roc_auc","pr_auc","threshold"]]
    st.dataframe(table.style.format("{:.3f}"),width="stretch")
    l,r=st.columns(2)
    with l:
        st.subheader("Precision–recall curve")
        fig=go.Figure()
        for name,values in m["curves"].items(): fig.add_scatter(x=values["recall"],y=values["precision"],mode="lines",name=name)
        fig.update_layout(xaxis_title="Recall",yaxis_title="Precision",height=320)
        plot(fig)
    with r:
        st.subheader("Confusion matrix")
        z=np.array(selected["confusion_matrix"])
        fig=px.imshow(z,text_auto=True,x=["Predicted normal","Predicted failure"],y=["Actual normal","Actual failure"],color_continuous_scale="Blues",aspect="auto")
        fig.update_layout(height=320,coloraxis_showscale=False);plot(fig)
    st.subheader("Independent failure-type classifiers")
    faults=pd.DataFrame(m["fault_metrics"]).T[["precision","recall","f1","pr_auc","positive_support"]]
    faults.index=[FAULTS[x] for x in faults.index]
    st.dataframe(faults.style.format({"precision":"{:.3f}","recall":"{:.3f}","f1":"{:.3f}","pr_auc":"{:.3f}","positive_support":"{:.0f}"}),width="stretch")
    st.warning("Rare tool-wear faults and random failures are difficult to infer. The synthetic benchmark is not evidence of performance in a real factory. The row-wise split does not test future time periods or unseen factories.")
    st.download_button("Download evaluation metrics",json.dumps(m,indent=2),"metrics.json","application/json")

elif page=="Vibration diagnosis":
    heading("Bearing vibration diagnosis","Separate experimental bearing-condition classification; not fused with AI4I.")
    try:
        from src.vibration import render
        render(st,plot)
    except Exception as exc:
        st.info("Vibration module not available: "+str(exc)+". The main AI4I model does not use vibration.")

else:
    heading("About this project","AI-Based Industrial Machine Failure Prediction and Predictive Maintenance System")
    st.markdown("""
**Workflow:** Sensor measurements → validation & feature engineering → Random Forest / XGBoost → risk scoring → independent fault flags → TreeSHAP → maintenance review.

- **Data:** [UCI AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), CC BY 4.0. Synthetic data.
- **Inputs:** Product quality type, air/process temperature, rotational speed, torque, tool wear. Additional engineered features: heat difference, mechanical power, and wear × torque. Identifiers and failure labels are excluded.
- **Model selection:** Validation PR-AUC. Thresholds use validation F2 to emphasize recall. Low/medium boundary is half the high threshold (a presentation heuristic).
- **Limitations:** No time-to-failure label, live sensors, certified maintenance procedures, calibrated risk probabilities, or prospective factory validation. Maintenance text is rule-based, not generative AI.
- **Safety:** Use the dashboard for research and demonstration only. A qualified engineer must verify all suspected faults and maintenance actions.
""")
