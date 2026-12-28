"""Export data audit summaries and interactive HTML EDA plots.
Run: python -m src.eda
"""
import json
import pandas as pd
import plotly.express as px
from .core import ROOT,DATA,INPUTS,TARGET,FAULTS,features

def main():
    d=pd.read_csv(DATA)
    out=ROOT/"reports"/"eda";out.mkdir(parents=True,exist_ok=True)
    audit={"rows":len(d),"columns":len(d.columns),"missing_by_column":d.isna().sum().to_dict(),
           "duplicates":int(d.duplicated().sum()),"target_counts":{str(k):int(v) for k,v in d[TARGET].value_counts().items()},
           "fault_counts":{f:int(d[f].sum()) for f in FAULTS}}
    (out/"audit.json").write_text(json.dumps(audit,indent=2))
    d.describe(include="all").to_csv(out/"descriptive_statistics.csv")
    faults=pd.DataFrame({"type":list(FAULTS.values()),"count":[d[f].sum() for f in FAULTS]})
    chart=px.bar(faults,x="type",y="count",title="Recorded fault labels")
    chart.write_html(out/"failure_type_distribution.html",include_plotlyjs="cdn")
    dx=d.copy();dx["Condition"]=dx[TARGET].map({0:"Normal",1:"Failure"})
    px.scatter(dx,x=INPUTS[3],y=INPUTS[4],color="Condition",title="Rotational speed versus torque").write_html(out/"speed_torque.html",include_plotlyjs="cdn")
    for col in INPUTS[1:]:
        px.histogram(dx,x=col,color="Condition",barmode="overlay",opacity=.7,title=col).write_html(out/(col.split(" [")[0].lower().replace(" ","_")+".html"),include_plotlyjs="cdn")
    z=features(dx);z[TARGET]=dx[TARGET]
    z.corr().to_csv(out/"correlations.csv")
    px.imshow(z.corr(),text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1,title="Feature correlations").write_html(out/"correlation.html",include_plotlyjs="cdn")
    print("EDA outputs:",out)
if __name__=="__main__": main()
