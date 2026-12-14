"""Explore corroboration by the current global solution against the inherited prior."""
from scipy.special import softmax
from streams_unified import np, pd, frozen, OUT, load, observed
from cue_diagnostics import full, label, components, overview, macro
from support import weighted, strength
from fault_tracks import OFFSETS,FAULTS


def conflict(bank):
    """Studentize disagreement by within- and between-branch yaw uncertainty."""
    w = bank[1:]
    p = softmax(-w[:,:,19],axis=0)
    yaw = frozen.heading(bank)
    center = np.angle((p*np.exp(1j*yaw[1:])).sum(0))
    diff = frozen.wrap(yaw[1:]-center)
    var = (p*(w[:,:,20]+diff**2)).sum(0)+bank[0,:,20]
    return abs(frozen.wrap(yaw[0]-center))/np.sqrt(np.maximum(var,1.e-9))


def challenge(r,bank):
    a = np.clip(4*np.log(15/max(3,r.half)),-6.,6.)
    e = strength(bank)
    z = conflict(bank)
    return {"Neutral":0.,"Past":a,"Capped":min(a,2.),
            "Gate":a-max(a,0.)*np.clip(z-1,0.,1.),
            "Test":a-.5*np.maximum(z-1.,0.)**2,
            "Decay":a+max(a,0.)*np.expm1(np.minimum(0.,e/2)),
            "Fresh":a+max(a,0.)*np.expm1(-.5*np.maximum(z-1.,0.)**2)}


def experiment():
    rows = []
    for r in full().itertuples():
        wide,tracks = components(r)
        gt = load(r.file)[3]
        faults = np.load(FAULTS/(r.file+".npy"))
        for offset,track in [(0,tracks["N"]),(90,faults[OFFSETS.index(90)])]:
            bank = np.concatenate((track[None],wide))
            for name,l in challenge(r,bank).items():
                path,w = weighted(bank,l)
                rows.append(dict(file=r.file,fault=offset,method=name,error=label(r.cue+offset,gt),
                                 **observed(path,gt)))
    results = pd.DataFrame(rows).merge(full(),on="file")
    results.to_csv(OUT/"conflict.csv",index=False)
    overview(results[results.fault==0])
    print(macro(results[results.fault==90]).joint.unstack(0).round(4))


if __name__=="__main__":
    experiment()
