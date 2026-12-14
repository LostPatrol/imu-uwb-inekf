"""Publish paired results under frozen cues, live recomputation and sensor fault injection."""
from streams_unified import (pd, np, OUT, OLD, ID, stem, roster, load, combine, observed,
                             allocate, inherited)
from allocation import read
from unified import resolve, log_support
from support import strength, weighted
from cue_diagnostics import components, full, label
from motion_panel import summarize, field_file, FIELDS
from matched_controls import EXPERIMENTS, CONTROLS
from fault_tracks import FAULTS, OFFSETS
from trajectories import source

CHECKS = (2,5,10,20,29.95)


def reference():
    """Keep original methods and cue conventions separate from live history."""
    records = []
    for filename,names in [("carried",{"Four":"OldFour","Narrow":"OldNarrow","Mix":"OldMix"}),
                           ("matched",{"Centered":"Centered","MixCentered":"MixCentered","MixEE":"OldEE"}),
                           ("cue_baselines",{"GBcue":"GBcue","KimCue":"KimCue"})]:
        df = pd.read_csv(OLD/(filename+".csv"))
        if "fault" in df:
            df = df[df.fault==0]
        for r in df[df.method.isin(names)].itertuples():
            key = stem(tuple(getattr(r,k) for k in ID))
            records.append(dict(file=key,method=names[r.method],**{k:getattr(r,k) for k in FIELDS}))
    mobile = pd.read_csv(OLD/"myhal/mobile.csv")
    for r in mobile.query("variant=='Frozen' and method in ['Four','Mix','Narrow']").itertuples():
        records.append(dict(file=field_file(r),method="Old"+r.method,**{k:getattr(r,k) for k in FIELDS}))
    return records


def controls(r,default):
    """Matched downstream control. Vary a single factor with the same incoming prompt."""
    for name in EXPERIMENTS:
        with np.load(CONTROLS/(name+"_"+r.file+".npz")) as f:
            bank = default if f["reuse"] else np.concatenate([f["local"][None],f["wide"]])
        yield name,bank


def run():
    rows = reference()
    decisions,stress,errors = [],[],[]
    data = full()
    keys = {stem(k):k for k in roster()[ID].itertuples(index=False,name=None)}
    for i,r in enumerate(data.itertuples(),1):
        gt = load(r.file)[3]
        wide,tracks = components(r)
        errors.append(dict(file=r.file,error=label(r.cue,gt),old_error=label(r.old_cue,gt)))
        def record(method,path):
            rows.append(dict(file=r.file,method=method,**observed(path,gt)))
        def bank(track):
            return np.concatenate([track[None],wide])
        live = bank(tracks["N"])
        record("Four",combine(wide,"soft"))
        record("Narrow",live[0])
        record("AdaptiveQ",allocate(live)[0])
        record("Past",weighted(live,log_support(r.spread))[0])
        for limit in (12,18):
            record("Limit"+str(limit),resolve(live,r.spread,limit)[0])
        if r.group in ("TWR","Myhal"):
            for name,b in controls(r,live):
                record(name,resolve(b,r.spread)[0])
        if r.group!="Myhal":
            with np.load(source(r.file)) as f:
                prompt = bank(f["carry"])
            previous = read(keys[r.previous])[0][1:]
            spread = np.degrees(inherited(previous,r.history))
            record("Fixed",resolve(prompt,spread)[0])
        faults = np.load(FAULTS/(r.file+".npy"))
        for offset,track in [(0,live[0]),*zip(OFFSETS,faults)]:
            b = bank(track)
            path,diag = resolve(b,r.spread)
            first = diag["prior"]-max(0.,diag["prior"])*diag["agreement"]*np.clip(
                diag["distance"]/15.-1.,0.,1.)
            initial_rule = weighted(b,first)[0]
            if offset==0:
                record("Unified",path)
                record("First",initial_rule)
            evidence = strength(b)
            for at in CHECKS:
                j = np.searchsorted(b[0,:,0],at+1.e-8)-1
                assert j>=0
                decisions.append(dict(file=r.file,fault=offset,at=at,error=label(r.cue+offset,gt),
                                      prior=diag["prior"],spread=r.spread,evidence=evidence[j],
                                      score=diag["score"][j],mass=diag["mass"][j],
                                      challenge=diag["challenge"][j]))
            for name,p in [("Unified",path),("AdaptiveQ",allocate(b)[0]),
                           ("Past",weighted(b,diag["prior"])[0]),("First",initial_rule)]:
                stress.append(dict(file=r.file,fault=offset,method=name,**observed(p,gt)))
        if i%80==0:
            print("paired",i,flush=True)
    df = pd.DataFrame(rows).merge(data,on="file",validate="many_to_one").merge(
        pd.DataFrame(errors),on="file",validate="many_to_one")
    assert not df.duplicated(["file","method"]).any()
    assert len(df[df.method=="Unified"])==len(data)==348
    df.to_csv(OUT/"paired.csv",index=False)
    decision = pd.DataFrame(decisions).merge(roster(),on="file")
    decision.to_csv(OUT/"decisions.csv",index=False)
    stress = pd.DataFrame(stress).merge(roster(),on="file")
    stress.to_csv(OUT/"faults.csv",index=False)
    summarize(stress,["fault","method"]).to_csv(OUT/"fault_summary.csv",index=False)
    results = []
    for condition,subset in [("all",df),("near",df[df.error<=15]),("off",df[df.error>15]),
                             ("fixed-near",df[df.old_error<=15]),("fixed-off",df[df.old_error>15])]:
        results.append(summarize(subset,["method"]).assign(condition=condition))
    table = pd.concat(results)
    table.to_csv(OUT/"restart_summary.csv",index=False)
    print(table.query("condition=='all'").pivot(index="method",columns="group",values="joint").round(4))


if __name__=="__main__":
    run()
