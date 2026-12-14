"""Estimate the support for a transported yaw. No reference poses or scenario labels."""
from scipy.special import expit, softmax, logsumexp
from streams_unified import np, frozen, inherited, combine, allocate

TARGET = 15.  # Nominal error tolerance, degrees.


def support(wide,gap):
    """Summarize uncertainty within and across global hypotheses just before handoff."""
    t = wide[0,:,0]
    w = wide[:,(t>=gap-1.)&(t<gap-1.e-8)]
    p = softmax(-w[:,:,19],axis=0)
    delta = frozen.wrap(frozen.heading(w)-frozen.heading(combine(w,"soft")))
    def rms(v):
        return np.degrees(np.sqrt(np.mean((p*v).sum(0))))
    return dict(half=np.degrees(inherited(wide,gap)),within=rms(w[:,:,20]),
                between=rms(delta**2),total=rms(delta**2+w[:,:,20]))


def strength(bank):
    """Current predictive evidence. Its robust loss does not give calibrated odds."""
    return -bank[0,:,19]-logsumexp(-bank[1:,:,19],axis=0)+np.log(len(bank)-1)


def weighted(bank,logit):
    return allocate(bank,expit(np.clip(logit,-25.,25.)))
