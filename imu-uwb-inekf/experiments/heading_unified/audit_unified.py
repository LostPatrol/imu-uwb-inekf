"""Describe online detection, paired uncertainty and failures without treating ticks as trials."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent/"evidence"


def detect(df):
    rows = []
    for (group,at,fault),g in df.groupby(["group","at","fault"]):
        bad = g.error.to_numpy()>15.
        for name in ["prior","evidence","score"]:
            score = g[name].to_numpy()
            # Lower values indicate an unreliable cue. Ties receive average ranks.
            auc = np.nan
            if bad.any() and not bad.all():
                auc = (rankdata(-score)[bad].mean()-(bad.sum()+1)/2)/(~bad).sum()
            reject = score<0.
            rows.append(dict(group=group,at=at,fault=fault,signal=name,n=len(g),bad=sum(bad),
                             auc=auc,reject_bad=sum(reject&bad),reject_good=sum(reject&~bad),
                             accept_bad=sum(~reject&bad),accept_good=sum(~reject&~bad)))
    return pd.DataFrame(rows)


def paired(data,method,ref,group,case,rng):
    """Macro-bootstrap paired recording effects, with simultaneous people clustered by session."""
    df = data[(data.group==group)&(data.method.isin([method,ref]))]
    index = ["dataset","unit","name","file"]
    p = df.pivot(index=index,columns="method",values="joint")
    if method not in p or ref not in p:
        return []
    assert not p.isna().any().any()
    unit = (p[method]-p[ref]).groupby(level=[0,1,2]).mean().groupby(level=[0,1]).mean()
    pools = [x.to_numpy() for _,x in unit.groupby(level=0)]
    mean = np.mean([a.mean() for a in pools])
    draws = np.mean([rng.choice(a,(20000,len(a))).mean(axis=1) for a in pools],axis=0)
    # A lone unit inside an otherwise empty stratum cannot inform its own uncertainty.
    lo,hi = np.quantile(draws,[.025,.975]) if min(map(len,pools))>1 else (np.nan,np.nan)
    return [dict(group=group,case=case,method=method,reference=ref,windows=len(p),units=len(unit),
                 delta=mean,lo=lo,hi=hi,wins=sum(unit>1e-10),losses=sum(unit<-1e-10))]


def coverage(old,new):
    """Check the full roster without a fictitious zero cue, plus the disjoint-handoff subset."""
    fields = ["file","group","dataset","unit","name","method","joint","confirm","xy","yaw"]
    cold = old[(~old.restart)&(old.source=="None")][fields]
    def stack(name,base,warm):
        return pd.concat([cold[cold.method==base],new[new.method==warm][fields]]).assign(method=name)
    both = pd.concat([stack("OldMix","Frozen","OldMix"),stack("Unified","Unified","Unified"),
                      stack("Four","Unified","Four")])
    assert len(both)==3*548 and not both.duplicated(["file","method"]).any()
    def group(df):
        keys = ["group","method"]
        values = df.groupby(keys+["dataset","unit","name"])[["joint","confirm","xy","yaw"]].mean()
        for depth in [4,3,2]:
            values = values.groupby(level=list(range(depth))).mean()
        return values.join(df.groupby(keys).size().rename("n"))
    group(both).to_csv(OUT/"available.csv")
    check = new[new.group=="TWR"].copy()
    check["group"] = np.where(check.history==30,"adjacent","overlapping")
    group(check).to_csv(OUT/"separation.csv")


def report():
    rng = np.random.default_rng(20261214)
    old = pd.read_csv(OUT/"starts.csv",keep_default_na=False)
    new = pd.read_csv(OUT/"paired.csv")
    check = pd.read_csv(OUT/"decisions.csv")
    assert old.file.nunique()==548 and new.file.nunique()==348
    assert len(check)==348*7*5 and not check.duplicated(["file","fault","at"]).any()
    assert not new.duplicated(["file","method"]).any()
    assert not old.duplicated(["file","source","method"]).any()
    coverage(old,new)
    for data in (old,new):
        assert data.joint.between(0,1).all()
        assert np.isfinite(data[["xy","yaw","joint","confirm"]].to_numpy(float)).all()
    detect(check).to_csv(OUT/"detection.csv",index=False)
    labels = pd.read_csv(OUT/"labels.csv").dropna(subset=["endpoint"])
    matched = check[check.fault==0].merge(labels[["file","endpoint"]],on="file")
    assert len(matched)==311*5
    detect(matched.assign(error=matched.endpoint)).to_csv(OUT/"endpoint_detection.csv",index=False)
    effects = []
    for group in ["TWR","UTIL","Myhal","Tag","Alt"]:
        for source in ["None","Axis"]:
            effects += paired(old[old.source==source],"Unified","Frozen",group,source,rng)
        for method,refs in [("Unified",["OldMix","AdaptiveQ","Four","Past","Narrow","EE"]),
                            ("Fixed",["Centered","KimCue","GBcue","MixCentered","OldMix"])]:
            for ref in refs:
                effects += paired(new,method,ref,group,"restart",rng)
        for ref in ("AdaptiveQ","Four"):
            effects += paired(new[new.error>15],"Unified",ref,group,"off",rng)
    effects = pd.DataFrame(effects)
    effects.to_csv(OUT/"effects.csv",index=False)
    metrics = ["joint","confirm","xy","yaw"]
    means = new.groupby(["group","dataset","unit","name","method"])[metrics].mean()
    units = means.groupby(level=[0,1,2,4]).mean()
    independent = units.groupby(level=[0,1,3]).mean().groupby(level=[0,2]).mean().sort_index()
    recorded = pd.read_csv(OUT/"restart_summary.csv").query("condition=='all'")
    recorded = recorded.set_index(["group","method"])[metrics].sort_index()
    assert independent.index.equals(recorded.index)
    np.testing.assert_allclose(independent.to_numpy(),recorded.to_numpy(),atol=1.e-10)
    units.to_csv(OUT/"unit.csv")
    units.groupby(level=[0,1,3]).mean().to_csv(OUT/"dataset.csv")
    print(effects.query("group in ['TWR','Myhal','UTIL'] and reference in ['OldMix','AdaptiveQ','Frozen','Centered','EE']").round(4).to_string(index=False))


if __name__=="__main__":
    report()
