"""Sensor-only score construction, followed by separate reference scoring and aggregation."""
from streams_unified import np, pd, OUT, NARROW, combine, observed, load
from trajectories import source, BANK
from support import TARGET, weighted
from width_trial import cases, TRIAL


def macro(rows,condition=None,keys=("method",),cols=("joint","confirm","xy","yaw")):
    """Equal datasets, then recordings (Myhal sessions), then tracked units and starts."""
    index = ["group",*keys]
    data = rows if condition is None else rows[condition]
    avg = data.groupby(index+["dataset","unit","name"])[list(cols)].mean()
    for more in [["dataset","unit"],["dataset"],[]]:
        avg = avg.groupby(index+more).mean()
    return avg


def full():
    return cases().merge(pd.read_csv(OUT/"support.csv"),on="file",validate="one_to_one")


def label(cue,gt):
    return abs((cue-np.degrees(gt[0,3])+180.)%360.-180.)


def components(r):
    with np.load(source(r.file)) as f:
        wide = f["wide"]
    narrow = np.load(BANK/(r.file+"_live.npy"))
    with np.load(TRIAL/(r.file+".npz")) as f:
        return wide,dict(N=narrow,D=f["D"],P=f["P"])


def dev():
    rows = []
    data = full()
    for r in data.itertuples():
        wide,tracks = components(r)
        gt = load(r.file)[3]
        def add(method,path):
            rows.append(dict(file=r.file,method=method,error=label(r.cue,gt),**observed(path,gt)))
        add("Four",combine(wide,"soft"))
        add("Narrow",tracks["N"])
        for key,track in tracks.items():
            bank = np.concatenate((track[None],wide))
            for feature,s in [("D",r.half),("P",r.total)]:
                for power in (0,2,4):
                    if not power and feature=="P":
                        continue
                    logit = power*np.log(TARGET/max(NARROW,s))
                    add(f"{key}{feature}{power}",weighted(bank,logit)[0])
    results = pd.DataFrame(rows).merge(data,on="file")
    results.to_csv(OUT/"development.csv",index=False)
    return results


def overview(data):
    table = []
    for subset in (None,data.error<=15,data.error>15):
        a = macro(data,subset,cols=["joint"]).joint.unstack(0)
        table.append(a[["TWR","UTIL","Myhal"]])
    print(pd.concat(table,axis=1).round(4).to_string())


if __name__=="__main__":
    overview(dev())
