"""One causal IMU activity schedule for all heading hypotheses and sensor layouts."""
from numba import njit
from streams_unified import (np, m, Rotation, PREFIX, FOUR, LOCAL, NARROW, BIAS, DECISION,
                             branch, tilt_state)
from invariant import advance, epoch

# Thresholds describe normalized gravity deviation or rotation within 100 ms.
QUIET = .10  # Lower endpoint for the activity ramp.
ACTIVE = .25  # Upper endpoint, beyond which the original full process noise applies.
HORIZON = .10  # Smoothing and angular travel interval in seconds.
MEMORY = .5  # Exponential mean-square activity time constant in seconds.
LOW_SD = .2  # Existing quiet noise multiplier.
ACC_PRIOR = .2  # Physical accelerometer bias uncertainty in m/s².
STRIDE = m.STRIDE  # Native five-tick publication interval.


def motion(sensors, factor=1.):
    """Normalize force and angular travel, then map a trailing RMS to process variance."""
    t,imu = sensors[:2]
    from scipy.signal import lfilter
    dt = t[1]-t[0]
    n = int(round(HORIZON/dt))
    # No centered convolution. Only samples already delivered can affect each output.
    cs = np.vstack((np.zeros(6),np.cumsum(imu,axis=0)))
    right = np.arange(1,len(imu)+1)
    left = np.maximum(right-n,0)
    avg = (cs[right]-cs[left])/(right-left)[:,None]
    force = np.linalg.norm(avg[:,:3],axis=1)-1.
    turn = HORIZON*np.linalg.norm(np.radians(avg[:,3:]),axis=1)
    decay = np.exp(-dt/MEMORY)
    ms = lfilter([1-decay],[1.,-decay],force**2+turn**2)
    ramp = np.clip((np.sqrt(ms)/factor-QUIET)/(ACTIVE-QUIET),0.,1.)
    # Interpolate standard deviations; the inherited propagation squares this factor.
    return LOW_SD+(1.-LOW_SD)*ramp, ramp[t<=PREFIX].max()


def prepare(sensors, state, factor=1.):
    """Only tilt initialization uses the prefix peak. The propagation scale remains dynamic."""
    scale,activity = motion(sensors,factor)
    if activity>0:
        init,seed,wait = state
        base = Rotation.from_matrix(init[0])
        endpoint = Rotation.from_matrix(tilt_state(sensors,state)[0][0])
        relative = (base.inv()*endpoint).as_rotvec()
        aligned = base*Rotation.from_rotvec(relative*activity)
        state = (aligned.as_matrix(),init[1],init[2]),seed,wait
    return state,scale,float(activity)


@njit(cache=True,nogil=True)
def trace(t,u,z,anchors,lever,X,P,bias,variance,mode,scales):
    """Use the frozen advance/epoch kernels with a scale per prediction and expose yaw variance."""
    cursor = np.searchsorted(z[:,0],PREFIX,side="right")
    out = np.empty((len(t)//STRIDE+1,21))
    loss = 0.
    count = 0
    for i in range(np.searchsorted(t,PREFIX,side="right"),len(t)):
        X,P = advance(X,P,bias,.5*(u[i-1]+u[i]),t[i]-t[i-1],scales[i])
        while cursor<len(z) and z[cursor,0]<=t[i]:
            end = cursor+1
            while end<len(z) and z[end,0]==z[cursor,0]:
                end += 1
            X,P,bias,_,value = epoch(X,P,bias,z[cursor:end],anchors,lever,t[i],variance,mode,mode)
            cursor = end
            loss += value
        if i%STRIDE==0:
            out[count,0] = t[i]
            out[count,1:4] = X[:3,4]
            out[count,4:7] = X[:3,3]
            out[count,7:16] = X[:3,:3].flatten()
            out[count,16:19] = bias[3:]
            out[count,19] = loss
            # Jacobian of atan2(R21,R11) under a world-left infinitesimal rotation.
            x,y,h = X[0,0],X[1,0],X[2,0]
            r2 = max(1.e-10,x*x+y*y)
            j = np.array([-x*h/r2,-y*h/r2,1.])
            out[count,20] = j@P[:3,:3].copy()@j
            count += 1
    return out[:count].copy()


def one(sensors,state,sd,scale,angle,width,mode=1,expand=True):
    """Keep the exact physical antenna prior and transform it to invariant coordinates."""
    t,imu,_,_,lever = sensors
    (tilt,_,bias),(pv,cov),wait = state
    R = Rotation.from_euler("z",angle,degrees=True).as_matrix()@tilt
    rate = np.radians(imu[t<=PREFIX,3:].mean(axis=0))-bias[:3]
    arm_rate = R@np.cross(rate,lever)
    X = np.eye(5)
    X[:3,:3] = R
    X[:3,3] = pv[3:]-arm_rate
    X[:3,4] = pv[:3]-R@lever
    prior = m.util.PHYSICAL.copy()
    if expand:
        # Unknown transverse acceleration contaminates both gravity tilt components.
        level = (scale[t<=PREFIX].max()-LOW_SD)/(1.-LOW_SD)
        prior[:2,:2] += np.eye(2)*(ACTIVE*level)**2
    prior[2,2] = np.radians(width)**2
    prior[3:9,3:9] = cov
    prior[9:12,9:12] = np.eye(3)*BIAS**2
    prior[12:15,12:15] = np.eye(3)*ACC_PRIOR**2
    T = np.eye(15)
    T[:3,:3] = R.T
    T[3:6,:3] = m.k.skew(arm_rate)
    T[3:6,9:12] = -R@m.k.skew(lever)
    T[6:9,:3] = m.k.skew(R@lever)
    A = m.k.mapping(X)@T
    path = trace(*sensors,X,A@prior@A.T,bias,sd**2,mode,scale)
    return path[path[:,0]>=DECISION-1e-8] if wait else path


def pilot(sensors,state,sd,scale,mode=1,expand=True):
    """Build the same four wide hypotheses whether a heading cue exists or not."""
    return np.stack([one(sensors,state,sd,scale,a,LOCAL,mode,expand) for a in FOUR])


def local(sensors,state,sd,scale,cue,mode=1,width=NARROW,expand=True):
    """A supplied heading refers to the endpoint, in degrees around the vertical."""
    R = state[0][0]
    angle = cue-np.degrees(np.arctan2(R[1,0],R[0,0]))
    return one(sensors,state,sd,scale,angle,width,mode,expand)


def check(sensors,state,sd):
    """A flat schedule must reproduce the original branch at every published tick."""
    init,seed,wait = state
    reference = branch(sensors,init,0.,seed,np.radians(LOCAL),BIAS,"GG",LOW_SD,sd=sd)
    if wait:
        reference = reference[reference[:,0]>=DECISION-1e-8]
    flat = np.full(len(sensors[0]),LOW_SD)
    actual = one(sensors,state,sd,flat,0.,LOCAL)
    np.testing.assert_allclose(actual[:,:20],reference,atol=1.e-9,rtol=1.e-9)
