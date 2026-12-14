"""Leave each source family out together, including all related labels, tags and perturbations."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent/"evidence"
FAMILY = {"LSY":"UTIAS","UTIL":"UTIAS","STAR-loc-2":"STAR-loc"}
# Prior for development, not an estimate of the frequency of field failures.
WEIGHTS = {0:.75,-30:.10,30:.10,-60:.025,60:.025}
BALANCED = {0:.50,-30:.20,30:.20,-60:.05,60:.05}


def calibrate(rows,names,prior=WEIGHTS):
    df = rows[rows.fault.isin(prior)].copy()
    x = df[names].to_numpy(float)
    y = df.good.to_numpy(float)
    # Total weight one per physical restart. Repeated ticks are not independent samples.
    weight = df.fault.map(prior).to_numpy()/df["at"].nunique()
    # Weak Gaussian prior for slopes. Avoid separation with few bad natural prompts.
    def objective(coef):
        u = x@coef
        reg = coef.copy()
        reg[0] = 0.
        loss = weight@(np.logaddexp(0.,u)-u*y)+.5*(reg@reg)
        return loss,x.T@(weight*(expit(u)-y))+reg
    result = minimize(objective,np.zeros(len(names)),jac=True,method="L-BFGS-B",
                      bounds=[(None,None) if name in ["bias","agreement"] else (0.,None) for name in names])
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def measure(df,field):
    y = df.good.to_numpy(bool)
    p = df[field].to_numpy(float)
    bad = ~y
    auc = (rankdata(p)[y].mean()-(y.sum()+1.)/2)/bad.sum() if y.any() and bad.any() else np.nan
    return dict(n=len(df),bad=sum(bad),detected=sum((p<.5)&bad),rejected=sum((p<.5)&y),
                brier=np.mean((p-y)**2),auc=auc)


def fit():
    df = pd.read_csv(OUT/"features.csv")
    names = list(df.columns[df.columns.get_loc("bias"):df.columns.get_loc("advantage")+1])
    df["family"] = df.dataset.replace(FAMILY)
    rows = []
    for family in [*sorted(df.family.unique()),"External"]:
        train = df[(df.family!=family)&(df.group!="Tag")]
        test = df.family==family
        assert not set(train.file)&set(df.loc[test,"file"])
        for method,terms,prior in [("cal",names,WEIGHTS),("natural",names,{0:1.}),
                                   ("balanced",names,BALANCED),
                                   ("reduced",["bias","history","conflict","advantage"],WEIGHTS)]:
            coef = calibrate(train,terms,prior)
            rows.append(dict(family=family,method=method,train=train.file.nunique(),
                             **dict(zip(terms,coef))))
            df.loc[test,method] = expit(df.loc[test,terms].to_numpy()@coef)
    pd.DataFrame(rows).fillna(0.).to_csv(OUT/"weights.csv",index=False)
    out = []
    for (group,at,fault),g in df[df.exact].groupby(["group","at","fault"]):
        for method in ["old","cal","natural","reduced","balanced"]:
            out.append(dict(group=group,at=at,fault=fault,method=method,**measure(g,method)))
    report = pd.DataFrame(out)
    report.to_csv(OUT/"detection.csv",index=False)
    print(report.query("fault==0 and at==10").round(3).to_string(index=False))
    print(report.query("abs(fault)==30 and at==10 and method in ['balanced','old']").groupby(
        ["group","method"])[["bad","detected","rejected","brier"]].agg(
        {"bad":"sum","detected":"sum","rejected":"sum","brier":"mean"}).round(3))


if __name__=="__main__":
    fit()
