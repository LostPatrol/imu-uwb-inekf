"""Unified causal replay for a single UWB tag. The interface has no data-set or truth argument."""
from scipy.special import softmax
from streams_unified import np, NARROW, combine, frozen
from support import TARGET, weighted, strength
from motion_filter import prepare, pilot, local
from trajectories import history


def discrepancy(bank):
    """Compute relative yaw and spread for the two interleaved pairs of current wide hypotheses."""
    angles = frozen.heading(bank)
    means = []
    for j in (1,2):
        pairs = slice(j,None,2)
        weight = softmax(-bank[pairs,:,19],axis=0)
        means.append(np.angle((weight*np.exp(1j*angles[pairs])).sum(0)))
    half = .5*np.degrees(abs(frozen.wrap(means[0]-means[1])))
    distance = np.degrees(abs(frozen.wrap(np.array(means)-angles[0]))).min(0)
    return half,distance


def log_support(spread,limit=TARGET,power=4.):
    """A bounded prior score, in log-odds units. None denotes unknown history."""
    if spread is None:
        return 0.
    return np.clip(power*np.log(limit/max(NARROW,spread)),-4.,4.)


def resolve(bank,spread=None,limit=TARGET,power=4.):
    """Use predictive losses at every epoch. Agreement against the cue cancels positive trust."""
    half,distance = discrepancy(bank)
    agreement = np.clip(2.-half/limit,0.,1.)
    challenge = np.clip(2.*distance/limit-1.,0.,1.)*agreement
    prior = log_support(spread,limit,power)
    # A split global bank cannot veto the carry on weak history alone.
    offset = min(0.,prior)*agreement+max(0.,prior)*(1.-challenge)
    path,mass = weighted(bank,offset)
    return path,dict(mass=mass,challenge=challenge,score=offset+strength(bank),
                     prior=prior,agreement=agreement,half=half,distance=distance)


def estimate(sensors,state,sd,*,cue=None,previous=None,gap=None):
    """Replay a causal prefix. Supply either an absolute yaw in degrees at 0.6 s or past wide tracks.

    Pass the previous result's wide bank plus elapsed seconds between block starts for
    automatic carry. A supplied scalar gets neutral support and no prompt uses four branches.
    Return published track, global branches for subsequent use, and sensor-only diagnostics.
    """
    adjusted,scale,activity = prepare(sensors,state)
    spread = None
    if previous is not None:
        if cue is not None or gap is None or previous[0,-1,0]<gap-.051:
            raise ValueError("Require one fresh history ending within 51 ms of the restart.")
        cue,age,rms = history(previous,gap,sensors,adjusted)
        if age>.051 or age<=0 or not np.isfinite(rms):
            raise ValueError("Missing historical samples at handoff.")
        spread = np.degrees(rms)
    wide = pilot(sensors,adjusted,sd,scale)
    info = dict(scale=scale,activity=activity,spread=spread,cue=cue)
    if cue is None:
        return combine(wide,"soft"),wide,info
    narrow = local(sensors,adjusted,sd,scale,cue)
    path,diagnostics = resolve(np.concatenate([narrow[None],wide]),spread)
    return path,wide,{**info,**diagnostics}
