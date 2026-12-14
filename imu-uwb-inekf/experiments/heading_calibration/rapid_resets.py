"""Stress every complete UTIL block with 10 s resets. No per-flight tuning or skipping."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from time import perf_counter
from frozen_panel import (np,pd,WORKERS,load,roster,OUT,frozen,prepare,pilot,local,
                          inherited,resolve,combine,align,lock)
from streams_unified import m,slices
from calibrated_handoff import carry_pose,transport,decision
from replay_calibration import coefficients


def subdivide(r):
    raw,_,sd,gt = load(r.file)
    time,imu,z,anchors,lever = raw
    for start in (0,10,20):
        select = (time>=start)&(time<start+10)
        obs = z[(z[:,0]>=start)&(z[:,0]<start+10)].copy()
        obs[:,0] -= start
        t = np.arange(1000)/100.
        sensors = (t,imu[select],obs,anchors,lever)
        data = dict(times=t,imu=imu[select],radio=obs,anchors=anchors)
        _,X,bias = m.util.initial_state(data)
        init = X[:3,:3],np.r_[X[:3,4]+X[:3,:3]@lever,X[:3,3]],bias
        state = init,slices.__globals__["prefix"](sensors,init,sd),False
        truth = gt[(gt[:,0]>=start+5.)&(gt[:,0]<start+10.)].copy()
        truth[:,0] -= start
        assert len(truth)==100
        yield sensors,state,sd,truth


def run_chain(group,coef):
    last = {}
    rows = []
    depth = 0
    for r in group.sort_values("start").itertuples():
        assert r.start==depth*10
        for s,st,sd,gt in subdivide(r):
            state,scales,_ = prepare(s,st)
            wide = pilot(s,state,sd,scales)
            if not last:
                first = combine(wide,"soft")
                last = {(m,a):first for m in ("Old","Pooled") for a in (0,30,-30)}
            else:
                back = transport(s,state,wide)
                narrow = {}
                for (model,a),prev in last.items():
                    cue = carry_pose(prev,10.,s,state)+(a if depth==1 else 0)
                    if cue not in narrow:
                        narrow[cue] = local(s,state,sd,scales,cue)
                    b = np.concatenate((narrow[cue][None],wide))
                    path = resolve(b,spread)[0] if model=="Old" else decision(b,spread,cue,back,coef)[0]
                    last[model,a] = path
                    out = align(path,gt)[0]
                    xy = np.linalg.norm(out[:,1:3]-gt[:,1:3],axis=1)
                    yaw = np.degrees(abs(frozen.wrap(frozen.heading(out)-gt[:,3])))
                    rows.append(dict(name=r.name,depth=depth,method=model,fault=a,
                        joint=((xy<=.2)&(yaw<=15)).mean(),xy=np.sqrt(np.mean(xy**2)),
                        yaw=np.sqrt(np.mean(yaw**2)),over45=(yaw>45).mean()))
            spread = np.degrees(inherited(wide,10.))
            depth += 1
    return rows


def run():
    lock()
    data = roster().query("group=='UTIL'")
    coef = coefficients()["UTIAS","cal"]
    start = perf_counter()
    records = []
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(run_chain,g,coef) for _,g in data.groupby("unit")]
        for i,job in enumerate(as_completed(jobs),1):
            records.extend(job.result())
            if i%10==0:
                print("rapid",i,round(perf_counter()-start,1),flush=True)
    df = pd.DataFrame(records).sort_values(["name","depth","method","fault"])
    assert len(df)==(3*310-79)*6
    df.to_csv(OUT/"rapid.csv",index=False)
    print(df.groupby(["method","fault","name"]).joint.mean().groupby(level=[0,1]).mean())
    print(df.groupby(["method","fault"]).xy.max())


if __name__=="__main__":
    run()
