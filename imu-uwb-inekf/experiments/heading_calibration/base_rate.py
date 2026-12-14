"""Fit a natural-use probability intercept on out-of-source scores within each outer training set."""
from scipy.optimize import brentq
from fit_confidence import OUT,pd,np,FAMILY,calibrate,expit,measure


def solve():
    data = pd.read_csv(OUT/"features.csv")
    df = data[data.group!="Tag"].copy()
    df["family"] = df.dataset.replace(FAMILY)
    weights = pd.read_csv(OUT/"weights.csv").query("method=='cal'").set_index("family")
    terms = list(weights.columns[2:])
    rows,all_test,by_folds = [],[],{}
    for outer in weights.index:
        train = df[df.family!=outer]
        scores = []
        for inner,g in train.groupby("family"):
            key = tuple(sorted((outer,inner)))
            if key not in by_folds:
                by_folds[key] = calibrate(train[train.family!=inner],terms)
            nat = g[g.exact&(g.fault==0)].copy()
            nat["logit"] = nat[terms].to_numpy()@by_folds[key]
            scores.append(nat)
        scores = pd.concat(scores)
        assert outer not in set(scores.family)
        # Penalize a large source-prior correction with a unit-variance logit prior.
        f = lambda a:np.sum(expit(scores.logit+a)-scores.good.astype(float))/7+a
        shift = brentq(f,-12,12)
        rows.append(dict(family=outer,offset=shift,windows=scores.file.nunique()))
        held = df[(df.family==outer)&df.exact].copy()
        held["raw"] = held[terms].to_numpy()@weights.loc[outer,terms].to_numpy(float)
        held["adjusted"] = expit(held.raw+shift)
        held["score"] = expit(held.raw)
        all_test.append(held)
    pd.DataFrame(rows).to_csv(OUT/"intercept.csv",index=False)
    df = pd.concat(all_test)
    assert df.file.nunique()==311
    stats = []
    for (at,fault),g in df.groupby(["at","fault"]):
        for method in ["old","score","adjusted"]:
            result = measure(g,method)
            ece = sum(len(b)*abs(b[method].mean()-b.good.mean()) for _,b in g.groupby(
                      np.minimum((g[method]*10).astype(int),9)))/len(g)
            stats.append(dict(at=at,fault=fault,method=method,ece=ece,**result))
    report = pd.DataFrame(stats)
    report.to_csv(OUT/"base_rate.csv",index=False)
    df[df.fault==0][["file","at","family","good","score","adjusted","old"]].to_csv(
        OUT/"natural_predictions.csv",index=False)
    print(pd.DataFrame(rows).round(3))
    print(report.query("fault==0 and at in [5,10,20]").round(4).to_string(index=False))


if __name__=="__main__":
    solve()
