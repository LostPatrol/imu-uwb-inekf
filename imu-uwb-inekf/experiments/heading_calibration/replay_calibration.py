"""Same-cue counterfactuals. Hold the existing motion, wide bank and narrow branch fixed."""
from scipy.special import expit
from frozen_panel import (np,pd,OUT,OLD,full,trials,load,observed,resolve,macro,project,wrap)
from fit_confidence import FAMILY
from reobserve import features,transport,predict,mix,NAMES
from support import strength
from calibrated_handoff import decision


def coefficients():
    df = pd.read_csv(OUT/"weights.csv")
    return {(r.family,r.method): np.array([getattr(r,k) for k in NAMES]) for r in df.itertuples()}


def evaluate():
    models = coefficients()
    rows = []
    labels = pd.read_csv(OUT/"reference.csv").set_index("file")
    for i,r in enumerate(full().itertuples(),1):
        s,state,_,gt = load(r.file)
        family = FAMILY.get(r.dataset,r.dataset)
        for offset,b in trials(r):
            if offset==0:
                back = transport(s,state,b[1:])
            x = features(b,r.spread,r.cue+offset,back)
            def save(method,path):
                rows.append(dict(file=r.file,method=method,fault=offset,
                                 error=abs(wrap(labels.loc[r.file,"signed"]+offset)),**observed(path,gt)))
            base,info = resolve(b,r.spread)
            save("Old",base)
            path,diag = decision(b,r.spread,r.cue+offset,back,models[family,"cal"])
            save("Pooled",path)
            for method in ["cal","balanced","reduced","natural"]:
                if offset not in [0,-30,30] and method in ["natural","reduced"]:
                    continue
                p = predict(x,models[family,method])
                save(method,mix(b,p)[0])
        if i%80==0:
            print("replay",i,flush=True)
    out = pd.DataFrame(rows).merge(full()[["file","group","dataset","unit","name","history"]],on="file")
    old = pd.read_csv(OLD/"faults.csv").query("method=='Unified'")
    c = out[out.method=="Old"].merge(old,on=["file","fault"],validate="one_to_one")
    assert len(c)==348*7
    np.testing.assert_allclose(c.joint_x,c.joint_y)
    out.to_csv(OUT/"replay.csv",index=False)
    tab = macro(out,keys=["fault","method"])
    tab.to_csv(OUT/"replay_summary.csv")
    print(tab.joint.unstack(0).loc[[-30,0,30]].round(4))


if __name__=="__main__":
    evaluate()
