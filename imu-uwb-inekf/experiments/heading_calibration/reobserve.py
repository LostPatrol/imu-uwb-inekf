"""Causal initial-heading re-observation and event probability. Angles in degrees."""
from scipy.special import expit, softmax
from numba import njit
from frozen_panel import np, Rotation, PREFIX, wrap, frozen, project
from support import strength
from unified import discrepancy
from mechanism import k

NAMES = ("bias","history","agreement","displaced","return_angle","conflict","advantage")
LIMIT = 15.


@njit(cache=True,nogil=True)
def integrate(u,dt):
    out = np.zeros((len(u),3,3))
    out[0] = np.eye(3)
    for j in range(1,len(u)):
        step,_ = k.rotation_terms((u[j]+u[j-1])*(.5*dt))
        out[j] = out[j-1]@step
    return out


def transport(sensors,state,wide):
    """Use only IMU increments up to each current publication. Never read a smoothed pose."""
    t,imu = sensors[:2]
    begin = np.searchsorted(t,PREFIX-1.e-8)
    rates = np.radians(imu[begin:,3:])-state[0][2][:3]
    rot = integrate(rates,t[1]-t[0])
    index = np.searchsorted(t,wide[0,:,0]+1.e-9,side="right")-1
    np.testing.assert_allclose(t[index],wide[0,:,0],atol=1.e-8)
    undo = rot[index-begin].transpose(0,2,1)
    restored = wide[:,:,7:16].reshape(4,-1,3,3)@undo
    angles = np.arctan2(restored[:,:,1,0],restored[:,:,0,0])
    p = softmax(-wide[:,:,19],axis=0)
    z = np.sum(p*np.exp(1j*angles),axis=0)
    angle = np.angle(z)
    variance = np.sum(p*(frozen.wrap(angles-angle)**2+wide[:,:,20]),axis=0)
    return np.degrees(angle),np.degrees(np.sqrt(np.maximum(variance,0.)))


def features(bank,spread,cue,back):
    """Bound overconfident evidence. Penalize residuals less when the wide bank is unresolved."""
    angle,sigma = back
    delta = abs(wrap(angle-cue))
    half,nearest = discrepancy(bank)
    evidence = strength(bank)
    quality = LIMIT/np.hypot(LIMIT,sigma)
    hist = np.log(np.clip(LIMIT/max(3.,spread),.2,5.))
    return np.column_stack([np.ones(len(angle)),np.full(len(angle),hist),
        quality, -quality*np.minimum(delta/LIMIT,4.),
        -np.log1p(np.minimum(delta/LIMIT,8.)),
        -np.minimum(nearest/np.hypot(LIMIT,half),4.),
        np.arcsinh(np.clip(evidence,-50.,50.)/2.)])


def predict(x,coef):
    return expit(x@coef)


def mix(bank,p):
    """Re-use the prior estimator's output projection. Protect against runaway local states."""
    # Confidence concerns the initial cue. A failed branch must not keep control of the solution.
    penalty = np.minimum(0.,strength(bank)+12.)
    mass = p*np.exp(penalty)
    return project(mass,bank),mass
