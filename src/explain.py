"""Local TreeSHAP explanations (signed score contributions)."""
import numpy as np
import pandas as pd
from .core import features

def explain(frame,bundle):
    import shap
    z=features(frame)
    model=bundle["model"]
    explainer=shap.TreeExplainer(model)
    values=explainer.shap_values(z)
    if isinstance(values,list):
        values=values[1]
    values=np.asarray(values)
    if values.ndim==3:
        values=values[:,:,1]
    values=values[0]
    return pd.DataFrame({"feature":z.columns,"contribution":values,"value":z.iloc[0].values})        .sort_values("contribution",key=lambda s:s.abs(),ascending=False)
