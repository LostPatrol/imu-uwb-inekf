"""Paired width variants for a transported cue, with fixed global branches."""
from streams_unified import np, pd, OUT, CACHE, NARROW, lock, roster, load
from trajectories import execute, BANK, source
from motion_filter import prepare, local
from support import TARGET, support

TRIAL = CACHE/"study"
TRIAL.mkdir(exist_ok=True)


def cases():
    return roster().merge(pd.read_csv(OUT/"history.csv"),on="file",validate="one_to_one")


def analyze(task):
    """Estimate multiscale prior precision from the four broad history branches."""
    r,_ = task
    with np.load(source(r.previous)) as f:
        u = support(f["wide"],r.history)
    np.testing.assert_allclose(r.spread,u["half"],atol=1.e-7)
    sensors,state,sd,_ = load(r.file)
    state,scale,_ = prepare(sensors,state)
    widths = {"D":np.clip(u["half"],NARROW,TARGET),
              "P":np.clip(u["total"],NARROW,TARGET)}
    tracks = {NARROW:np.load(BANK/(r.file+"_live.npy"))}
    for width in widths.values():
        if width not in tracks:
            tracks[width] = local(sensors,state,sd,scale,r.cue,width=width)
    np.savez(TRIAL/(r.file+".npz"),**{k:tracks[v] for k,v in widths.items()})
    return dict(file=r.file,**u)


if __name__=="__main__":
    lock()
    execute(analyze,cases(),None).to_csv(OUT/"support.csv",index=False)
