"""Show a late motion onset and a moving start. No selection enters the score tables."""
from streams_unified import load, np, pd, OUT, combine, align
from motion_filter import pilot, LOW_SD, prepare
from trajectories import source, BANK


def examples():
    rows = []
    for file in ("field_L1S2_Antman_0","field_L2S1_Emuman_30"):
        sensors,state,sd,gt = load(file)
        adjusted,scale,_ = prepare(sensors,state)
        flat = np.full_like(scale,LOW_SD)
        baseline = pilot(sensors,state,sd,flat)
        with np.load(source(file)) as f, np.load(BANK/(file+".npz")) as b:
            cases = dict(Frozen=baseline,AdaptiveQ=b["wide"],Unified=f["wide"])
        part = pd.DataFrame(dict(file=file,t=gt[:,0],scale=np.interp(gt[:,0],sensors[0],scale)))
        for method,bank in cases.items():
            out = align(combine(bank,"soft"),gt)[0]
            part[method] = np.linalg.norm(out[:,1:3]-gt[:,1:3],axis=1)
        rows.append(part)
    df = pd.concat(rows)
    df.to_csv(OUT/"traces.csv",index=False)
    print(df[df.t>=5].groupby("file")[["Frozen","AdaptiveQ","Unified"]].agg(
        lambda x:np.sqrt(np.nanmean(x*x))).round(4))


if __name__=="__main__":
    examples()
