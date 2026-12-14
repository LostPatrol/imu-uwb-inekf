"""Independent tabulation from portable CSV files, with recordings rather than ticks resampled."""
from fit_confidence import np,pd,OUT,FAMILY,expit,measure


def diagnostic():
    x = pd.read_csv(OUT/"features.csv")
    assert len(x)==348*7*7 and not x.duplicated(["file","at","fault"]).any()
    x = x[x.exact].copy()
    weights = pd.read_csv(OUT/"weights.csv").query("method=='cal'")
    terms = list(weights.columns[3:])
    x["family"] = x.dataset.replace(FAMILY)
    x = x.merge(weights,on="family",suffixes=["","_w"],validate="many_to_one")
    logit = sum(x[name]*x[name+"_w"] for name in terms)
    x["confidence"] = expit(logit)
    old = np.clip(x.old.to_numpy(),1.e-12,1.-1.e-12)
    x["pooled"] = expit(.5*(logit-np.log(2.)+np.clip(np.log(old/(1-old)),-4.,4.)))
    x["pooled"] *= np.exp(np.minimum(0.,2*np.sinh(x.advantage)+12.))
    x["test"] = np.where(x.fault==0,"natural",np.where(x.fault.abs()==30,"medium","large"))
    stats = []
    for kind,g in [("all",x),*x.groupby("group")]:
        for (test,at),f in g.groupby(["test","at"]):
            for name,cut in [("old",.5),("confidence",2/3),("pooled",.5),("confidence",.5)]:
                result = measure(f,name)
                hit = f[name]<cut
                result.update(detected=sum(hit&~f.good),rejected=sum(hit&f.good))
                ece = sum(len(b)*abs(b[name].mean()-b.good.mean()) for _,b in f.groupby(
                    np.minimum((f[name]*10).astype(int),9)))/len(f)
                stats.append(dict(group=kind,test=test,at=at,method=name,cut=cut,ece=ece,**result))
    frame = pd.DataFrame(stats)
    frame.to_csv(OUT/"operating.csv",index=False)
    print(frame.query("group=='all' and at==10 and test!='large'").round(4).to_string(index=False))
    selected = x[(x["at"]==10)&(x.fault==0)]
    assert len(selected)==311
    return selected


def effects(table,source,rng):
    keys = ["group","dataset","unit","name","file","fault"]
    frame = table[table.method.isin(["Old","Pooled"])]
    data = frame.pivot(index=keys,columns="method",values="joint").reset_index()
    assert not data.isna().any().any()
    data["test"] = np.where(data.fault==0,"natural",np.where(data.fault.abs()==30,"medium","large"))
    effects = []
    for (g,condition),subset in data.groupby(["group","test"]):
        unit = subset.groupby(["dataset","unit","name"])[["Old","Pooled"]].mean().groupby(
            level=[0,1]).mean()
        delta = unit.Pooled-unit.Old
        draw = []
        for _,part in delta.groupby(level=0):
            draw.append(rng.choice(part.to_numpy(),(20000,len(part))).mean(1))
        avg = unit.groupby(level=0).mean().mean()
        lo,hi = np.quantile(np.mean(draw,axis=0),[.025,.975])
        if unit.groupby(level=0).size().min()<2:
            lo,hi = np.nan,np.nan
        effects.append(dict(source=source,group=g,test=condition,n=len(subset),units=len(delta),
                   old=avg.Old,pooled=avg.Pooled,gain=avg.Pooled-avg.Old,lo=lo,hi=hi))
    return effects


def score():
    x = diagnostic()
    rng = np.random.default_rng(20261214)
    replay = pd.read_csv(OUT/"replay.csv")
    chains = pd.read_csv(OUT/"chains.csv")
    rapid = pd.read_csv(OUT/"rapid.csv")
    assert len(rapid)==851*6 and len(chains)==348*6
    assert np.isfinite(rapid[["xy","joint","yaw"]].to_numpy()).all()
    assert rapid.depth.max()==11 and rapid.name.nunique()==79
    summary = rapid.groupby(["method","fault","depth"]).agg(n=("joint","size"),
                    joint=("joint","mean"),xy=("xy","mean"),worst=("xy","max"),
                    yaw=("yaw","mean"),over45=("over45","mean"))
    summary.to_csv(OUT/"rapid_summary.csv")
    rapid["file"] = rapid.name+"_"+rapid.depth.astype(str)
    rapid = rapid.assign(group="UTIL",dataset="UTIL",unit=rapid.name)
    results = []
    for name,data in [("single",replay),("chains",chains),("later",chains[chains.depth>=2]),
                      ("rapid",rapid),("rapid_later",rapid[rapid.depth>=2])]:
        results.extend(effects(data,name,rng))
    df = pd.DataFrame(results)
    df.to_csv(OUT/"effects.csv",index=False)
    print(df.query("group!='Tag' and source in ['single','rapid','rapid_later'] and test!='large'").round(4).to_string(index=False))
    adjusted = pd.read_csv(OUT/"natural_predictions.csv").query("at==10").set_index("file")
    assert len(adjusted)==len(x)
    delta = (x.confidence-x.good)**2-(x.old-x.good)**2
    calibrated = (x.file.map(adjusted.adjusted)-x.good)**2-(x.old-x.good)**2
    pd.DataFrame([effect(x,delta,"score"),effect(x,calibrated,"adjusted")]).to_csv(
        OUT/"brier_effect.csv",index=False)


def effect(x,delta,method):
    rng = np.random.default_rng(20261214)
    units = x.assign(diff=delta).groupby(["dataset","unit"]).agg(delta=("diff","sum"),n=("diff","size"))
    total = np.zeros(20000)
    counts = np.zeros_like(total)
    for _,part in units.groupby(level=0):
        draw = rng.integers(len(part),size=(len(total),len(part)))
        total += part.delta.to_numpy()[draw].sum(axis=1)
        counts += part.n.to_numpy()[draw].sum(axis=1)
    lo,hi = np.quantile(total/counts,[.025,.975])
    return dict(method=method,n=len(x),mean=delta.mean(),lo=lo,hi=hi)


if __name__=="__main__":
    score()
