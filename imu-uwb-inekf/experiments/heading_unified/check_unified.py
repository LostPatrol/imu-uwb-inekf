"""End-to-end cache parity, prefix invariance, and no-prompt and flat-motion checks."""
from streams_unified import (np, pd, OUT, load, combine, allocate, lock, NARROW, BIAS, branch)
from trajectories import source
from unified import resolve, estimate
from cue_diagnostics import full,components
from motion_filter import check, one, LOW_SD


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-8,rtol=1.e-9)


def verify(r):
    sensors,state,sd,_ = load(r.file)
    check(sensors,state,sd)
    init,seed,wait = state
    flat = np.full(len(sensors[0]),LOW_SD)
    ee = one(sensors,state,sd,flat,0.,NARROW,mode=0)
    ref = branch(sensors,init,0.,seed,np.radians(NARROW),BIAS,"EE",LOW_SD,sd=sd)
    close(ee[:,:20],ref[-len(ee):])
    with np.load(source(r.previous)) as f:
        previous = f["wide"]
    path,wide,info = estimate(sensors,state,sd,previous=previous,gap=r.history)
    cached,tracks = components(r)
    close(cached,wide)
    close([r.cue,r.spread],[info["cue"],info["spread"]])
    b = np.concatenate([tracks["N"][None],cached])
    close(resolve(b,r.spread)[0],path)
    close(resolve(b,None)[0],allocate(b)[0])
    t,u,z,a,l = sensors
    short = t<=8.
    cut = (t[short],u[short],z[z[:,0]<=8.],a,l)
    past = previous[:,previous[0,:,0]<r.history-1.e-8]
    p,w,d = estimate(cut,state,sd,previous=past,gap=r.history)
    close(p,path[:len(p)])
    close(w,wide[:,:len(p)])
    for key in ("mass","score","distance","challenge","scale"):
        close(d[key],info[key][:len(d[key])])
    blind = estimate(cut,state,sd)[0]
    close(blind,combine(w,"soft"))
    plain = estimate(cut,state,sd,cue=r.cue)[0]
    close(plain,allocate(b[:,:len(p)])[0])
    return dict(file=r.file,ticks=len(p),max_delta=abs(p-path[:len(p)]).max())


if __name__=="__main__":
    lock()
    data = full().merge(pd.read_csv(OUT/"activity.csv"),on="file")
    tests = data.sort_values("mean").groupby("dataset").tail(1)
    results = [verify(r) for r in tests.itertuples()]
    print(pd.DataFrame(results).to_string(index=False))
    pd.DataFrame(results).to_csv(OUT/"prefix_check.csv",index=False)
