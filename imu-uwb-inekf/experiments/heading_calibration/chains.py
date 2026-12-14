"""Replay immutable cached global branches and regenerate the local branch at every actual reset."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from time import perf_counter
from frozen_panel import (np,pd,OUT,BANK,roster,load,combine,resolve,wrap,previous_wide,
                          full,prepare,local,observed,macro,WORKERS,align,frozen,lock)
from replay_calibration import FAMILY,coefficients
from calibrated_handoff import carry_pose,decision,transport


def chains(data):
    """Follow the explicit predecessor keys, splitting at an unsupported gap or device change."""
    for _,group in data.groupby(["dataset","unit","name"]):
        chain = []
        for r in group.sort_values("start").itertuples():
            if not r.restart:
                if len(chain)>1:
                    yield chain
                chain = []
            else:
                assert chain[-1].file==r.previous
            chain.append(r)
        if len(chain)>1:
            yield chain


def segment(path,gt,end):
    y = align(path,gt)[0]
    ok = (np.linalg.norm(y[:,1:3]-gt[:,1:3],axis=1)<=.20)&(
        np.degrees(abs(frozen.wrap(frozen.heading(y)-gt[:,3])))<=15.)
    use = (gt[:,0]>=5)&(gt[:,0]<end)
    return dict(success=ok[use].sum(),ticks=use.sum(),active=ok[use].mean())


def sequence(chain,coef,truth):
    first = chain[0]
    initial = combine(previous_wide(first.file),"soft")
    last = {(m,f): initial for m in ("Old","Pooled") for f in (0,-30,30)}
    rows = []
    for depth,r in enumerate(chain[1:],1):
        s,state,sd,gt = load(r.file)
        state,scale,_ = prepare(s,state)
        wide = previous_wide(r.file)
        back = transport(s,state,wide)
        end = chain[depth+1].history if depth+1<len(chain) else 30.
        narrow = {}
        for (method,shock),previous in last.items():
            cue = carry_pose(previous,r.history,s,state)+(shock if depth==1 else 0.)
            if depth==1:
                assert abs(wrap(cue-r.cue-shock))<1.e-6
            if cue not in narrow:
                if depth==1 and shock==0:
                    narrow[cue] = np.load(BANK/(r.file+"_live.npy"))
                elif depth==1:
                    from fault_tracks import FAULTS,OFFSETS
                    narrow[cue] = np.load(FAULTS/(r.file+".npy"))[OFFSETS.index(shock)]
                else:
                    narrow[cue] = local(s,state,sd,scale,cue)
            bank = np.concatenate([narrow[cue][None],wide])
            if method=="Old":
                path = resolve(bank,r.spread)[0]
            else:
                path = decision(bank,r.spread,cue,back,coef)[0]
            last[method,shock] = path
            rows.append(dict(file=r.file,root=first.file,depth=depth,links=len(chain)-1,
                             method=method,fault=shock,cue=cue,error=abs(wrap(cue-truth[r.file])),
                             **observed(path,gt),**segment(path,gt,end)))
    return rows


def run():
    lock()
    data = roster().merge(full()[["file","cue","spread"]],on="file",how="left")
    panel = list(chains(data))
    labels = pd.read_csv(OUT/"reference.csv").set_index("file").reference.to_dict()
    coefs = coefficients()
    start = perf_counter()
    records = []
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(sequence,c,coefs[FAMILY.get(c[0].dataset,c[0].dataset),"cal"],labels)
                for c in panel]
        for j,task in enumerate(as_completed(jobs),1):
            records.extend(task.result())
            if j%30==0:
                print(j,len(panel),round(perf_counter()-start,1),flush=True)
    df = pd.DataFrame(records).merge(roster(),on="file").sort_values(["file","fault","method"])
    assert len(df)==348*6 and not df.duplicated(["file","method","fault"]).any()
    df.to_csv(OUT/"chains.csv",index=False)
    results = []
    for phase,part in [("all",df),("first",df[df.depth==1]),("later",df[df.depth>=2]),
                       ("third",df[df.depth>=3])]:
        keys = ["fault","method"]
        avg = macro(part,keys=keys,cols=["joint","active","confirm","xy","yaw","error"])
        extra = part.groupby(["group",*keys]).agg(n=("file","size"),worst=("xy","max"),
                        over1=("xy",lambda x:(x>1.).sum()),runs=("root","nunique"))
        results.append(avg.join(extra).reset_index().assign(phase=phase))
    result = pd.concat(results)
    result.to_csv(OUT/"chain_summary.csv",index=False)
    print(result.query("phase=='later'")[["group","method","fault","n","runs","joint","active","worst"]].round(4).to_string(index=False))


if __name__=="__main__":
    run()
