"""Compare no-cue and nominal-axis starts on all 548 windows under the same clock."""
from streams_unified import (pd, np, OUT, OLD, ID, stem, roster, load, combine, observed, allocate)
from allocation import read
from trajectories import BANK, source
from cue_diagnostics import macro

FIELDS = ["joint","confirm","tight","loose","xy","yaw","rate","xy_ok","yaw_ok","late"]


def summarize(df,keys):
    main = macro(df,keys=keys,cols=FIELDS)
    tags = ["group",*keys]
    tail = df.groupby(tags).xy.agg(n="size",worst="max",over1=lambda x:(x>1.).sum())
    return main.join(tail).reset_index()


def field_file(r):
    return stem(("field",f"L{r.layout}S{r.trial}",r.name,r.start))


def run():
    old = pd.read_csv(OLD/"myhal/motion.csv")
    rows = []
    for r in old[old.method.isin(["Four","Mix"])].itertuples():
        rows.append(dict(file=field_file(r),method=r.variant,source="None" if r.method=="Four" else "Axis",
                         **{k:getattr(r,k) for k in FIELDS}))
    for r in roster().itertuples():
        gt = load(r.file)[3]
        def record(method,wide,axis):
            for source_name,path in (("None",combine(wide,"soft")),
                                     ("Axis",allocate(np.concatenate([axis[None],wide]))[0])):
                rows.append(dict(file=r.file,method=method,source=source_name,**observed(path,gt)))
        if r.group!="Myhal":
            b,reference = read(tuple(getattr(r,k) for k in ID))
            np.testing.assert_allclose(reference,gt)
            record("Frozen",b[1:],b[0])
        for method,target in (("AdaptiveQ",BANK/(r.file+".npz")),("Unified",source(r.file))):
            with np.load(target) as f:
                record(method,f["wide"],f["axis"])
    results = pd.DataFrame(rows).merge(roster(),on="file")
    assert not results.duplicated(["file","method","source"]).any()
    results.to_csv(OUT/"starts.csv",index=False)
    table = summarize(results,["source","method"])
    table.to_csv(OUT/"start_summary.csv",index=False)
    print(table[table.group.isin(["TWR","Myhal","UTIL"])][
        ["group","source","method","joint","confirm","n","worst","over1"]].round(4).to_string(index=False))


if __name__=="__main__":
    run()
