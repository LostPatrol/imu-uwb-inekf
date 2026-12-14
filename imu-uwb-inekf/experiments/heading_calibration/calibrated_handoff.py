"""Deploy a fixed classifier using only sensor inputs and prior outputs."""
from scipy.special import expit
from frozen_panel import (np, OUT, pd, Rotation, PREFIX, inherited, prepare, local,
                          pilot, combine, resolve)
from reobserve import features, transport, mix, NAMES

COST = 2.  # Relative cost of accepting an erroneous prompt.
CUTOFF = COST/(COST+1.)


def deployment():
    weights = pd.read_csv(OUT/"weights.csv")
    return weights.query("method=='cal' and family=='External'").iloc[0][list(NAMES)].to_numpy(float)


def natural_probability(x,coef,offset):
    """Probability under the natural restart distribution only. Has no feedback into the filter."""
    return expit(x@coef+offset)


def decision(bank,spread,cue,back,coef):
    x = features(bank,spread,cue,back)
    logit = x@coef
    _,baseline = resolve(bank,spread)
    score = .5*(logit-np.log(COST)+np.clip(baseline["score"],-4.,4.))
    path,mass = mix(bank,expit(score))
    return path,dict(support=expit(logit),mass=mass,score=score,features=x)


def carry_pose(previous,gap,sensors,state):
    """Use only the most recent published rotation before a reset. No retrospective smoothing."""
    stamp = previous[:,0]
    j = np.searchsorted(stamp,gap-1.e-8)-1
    if j<0 or gap-stamp[j]>.051:
        raise ValueError("No fresh pre-restart rotation")
    rotation = Rotation.from_matrix(previous[j,7:16].reshape(3,3))
    t,imu = sensors[:2]
    use = t<=PREFIX
    dt = np.diff(np.r_[stamp[j]-gap,t[use]])
    omega = np.radians(imu[use,3:])-state[0][2][:3]
    for step in Rotation.from_rotvec(dt[:,None]*omega):
        rotation = rotation*step
    return rotation.as_euler("ZYX",degrees=True)[0]


def estimate(sensors,state,sd,coef,previous=None,gap=None,cue=None):
    """Accept the previous (published,wide) tuple for actual recursion, or a scalar cue."""
    adjusted,scale,_ = prepare(sensors,state)
    wide = pilot(sensors,adjusted,sd,scale)
    if previous is None and cue is None:
        return (combine(wide,"soft"),wide),{}
    if previous is not None:
        if cue is not None or gap is None:
            raise ValueError("Supply the preceding estimate with its gap, or one external cue")
        published,old = previous
        cue = carry_pose(published,gap,sensors,adjusted)
        spread = np.degrees(inherited(old,gap))
    else:
        spread = 15.
    narrow = local(sensors,adjusted,sd,scale,cue)
    bank = np.concatenate((narrow[None],wide))
    path,info = decision(bank,spread,cue,transport(sensors,adjusted,wide),coef)
    return (path,wide),dict(cue=cue,spread=spread,**info)
