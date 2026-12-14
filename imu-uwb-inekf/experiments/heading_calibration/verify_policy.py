"""Check time causality against shortened IMU/radio inputs and truncated previous publications."""
from frozen_panel import (np,pd,OLD,OUT,combine,previous_wide,full,load,observed,project,resolve,
                          lock,prepare,trials)
from calibrated_handoff import estimate,natural_probability
from replay_calibration import coefficients,FAMILY


def test(r):
    s,state,sd,gt = load(r.file)
    t,u,z,a,l = s
    prev = previous_wide(r.previous)
    pub = combine(prev,"soft")
    coef = coefficients()[FAMILY.get(r.dataset,r.dataset),"cal"]
    (path,wide),info = estimate(s,state,sd,coef,previous=(pub,prev),gap=r.history)
    np.testing.assert_allclose(info["cue"],r.cue,atol=1.e-7)
    cutoff = prev[0,:,0]<r.history-1.e-8
    history = pub[cutoff],prev[:,cutoff]
    end = t<=8.
    limited = t[end],u[end],z[z[:,0]<=8.],a,l
    (short,_),check = estimate(limited,state,sd,coef,previous=history,gap=r.history)
    offsets = pd.read_csv(OUT/"intercept.csv").set_index("family").offset
    offset = offsets[FAMILY.get(r.dataset,r.dataset)]
    p_short = natural_probability(check["features"],coef,offset)
    p_full = natural_probability(info["features"],coef,offset)
    for x,y in [(short,path),(p_short,p_full),(check["mass"],info["mass"])]:
        np.testing.assert_allclose(x,y[:len(x)],atol=1.e-8)
    _,b = next(trials(r))
    np.testing.assert_allclose(b[1:],wide,atol=1.e-8)
    old,ref = resolve(b,r.spread)
    # allocate() overwrites column 19 with log weights; compare every physical state instead.
    np.testing.assert_allclose(old[:,:19],project(ref["mass"],b)[:,:19],atol=1.e-7)
    return dict(file=r.file,joint=observed(path,gt)["joint"],n=len(short),
                delta=np.max(abs(short-path[:len(short)])))


if __name__=="__main__":
    lock()
    panel = full().merge(pd.read_csv(OLD/"activity.csv"),on="file")
    sample = panel.sort_values("mean").groupby("dataset").tail(1)
    report = pd.DataFrame(test(r) for r in sample.itertuples())
    records = pd.read_csv(OUT/"replay.csv").query("method=='Pooled' and fault==0")
    check = report.merge(records,on="file",validate="one_to_one")
    np.testing.assert_allclose(check.joint_x,check.joint_y)
    assert len(check)==8
    report.to_csv(OUT/"causality.csv",index=False)
    print(report.to_string(index=False))
