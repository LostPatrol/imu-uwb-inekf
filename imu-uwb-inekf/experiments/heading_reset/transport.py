"""Finite SE_2(3) corrections using the existing estimator's prior and packet conditioner."""
from pathlib import Path
import sys
from numba import njit
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'heading_observability'))
from opportunity import (np, m, advance, correction, estimate, PREFIX, STRIDE, backward, design, TAU)
from observational_trials import (pd, legacy, extra, data, align, frozen, observed,
                                  lock, run, OUT as PREVIOUS, HELD, INDOOR)
from scipy.special import softmax

OUT = ROOT/'evidence'
OUT.mkdir(exist_ok=True)
# Groups of controls. Post-only swaps are flagged externally by the start argument.
GROUP, PHYSICAL, DROP_P, DROP_V, DIAGONAL, TRANSLATE, MOMENT, BOUNDED, SPLIT, POLAR = range(10)
MODES = {'GG':GROUP,'EE':PHYSICAL,'NoP':DROP_P,'NoV':DROP_V,'Diag':DIAGONAL,
         'GE':TRANSLATE,'Moment':MOMENT,'Bounded':BOUNDED,'Split':SPLIT,'Polar':POLAR}
LIMIT, SEPARATE, SCHMIDT, PROTECTED, INFLATE, PARTIAL_E = range(10,16)
RECOVER_E, RECOVER_M = 16,17
ONLINE = {'Recover':RECOVER_E,'Adaptive':RECOVER_M}
TRIAL = {'Limit':LIMIT,'Separate':SEPARATE,'Schmidt':SCHMIDT,
         'Protected':PROTECTED,'Inflate':INFLATE,'PartialE':PARTIAL_E}


@njit(cache=True)
def shear(B,post,j):
    """Ratio of shear-induced RMS to the conditional block RMS, before any cross term."""
    block = B[j:j+3,:3].copy()
    power = np.trace(block@post[:3,:3].copy()@block.T)
    ref = np.trace(post[j:j+3,j:j+3])
    return np.sqrt(max(0.,power)/max(1.e-15,ref))


@njit(cache=True)
def reset(X,d,post,mode,measure,var):
    """Map the accepted physical increment once. Bias updates are handled by the caller."""
    if mode in (PHYSICAL,PARTIAL_E) and not measure:
        Y,A = m.apply_step(X,d,0,0)
        return Y,A@post@A.T,0.,0.
    if mode in (GROUP,SCHMIDT) and not measure:
        Y,A = m.apply_step(X,d,1,1)
        return Y,A@post@A.T,0.,0.
    e,g,De,Dg = m.maps(X,d)
    rp,rv = 0.,0.
    if measure or mode==BOUNDED:
        rp,rv = shear(Dg,post,6),shear(Dg,post,3)
    Y,D = g,Dg
    if mode in (PHYSICAL,PARTIAL_E):
        Y,D = e,De
    elif mode==DROP_P:
        D[6:9,:3] = 0.
    elif mode==DROP_V:
        D[3:6,:3] = 0.
    elif mode==DIAGONAL:
        D[3:9,:3] = 0.
    elif mode in (TRANSLATE,MOMENT,SEPARATE,PROTECTED):
        D = De
    elif mode==LIMIT:
        # Smooth position retraction with its own exact differential.
        r = d[6:9]
        s = 1./np.sqrt(1.+(r@r)/var)
        Y[:3,4] = e[:3,4]+s*(g[:3,4]-e[:3,4])
        J = D[6:9,6:9].copy()
        D[6:9,:3] *= s
        D[6:9,6:9] = np.eye(3)+(J-np.eye(3))@(s*np.eye(3)-s**3*np.outer(r,r)/var)
    elif mode==BOUNDED:
        # Smooth RMS cap, no scenario label or future return time.
        D[6:9,:3] *= 1./np.sqrt(1.+rp*rp)
        D[3:6,:3] *= 1./np.sqrt(1.+rv*rv)
    elif mode==SPLIT:
        # Keep the exact group velocity correction, retract position independently.
        Y[:3,4] = e[:3,4]
        D[6:9,:] = De[6:9,:]
    elif mode==POLAR:
        Q,_ = m.k.rotation_terms(.5*(X[:3,:3].copy()@d[:3]))
        D = De
        D[3:6,3:6] = Q
        D[6:9,6:9] = Q
    M = m.k.mapping(Y)
    A = M@D
    cov = A@post@A.T
    if mode in (MOMENT,SEPARATE,PROTECTED,INFLATE):
        # Retain the group endpoint. Include physical posterior centering error as MSE.
        b = np.zeros(15)
        b[3:6] = e[:3,3]-g[:3,3]
        b[6:9] = e[:3,4]-g[:3,4]
        cov += np.outer(b,b)
        if mode!=MOMENT:
            # Treat displacement attributable to the choice of chart as extra scatter.
            C = (Dg[3:9]-De[3:9]).copy()
            cov[3:9,3:9] += C@post@C.T
    return Y,cov,rp,rv


@njit(cache=True)
def partial(X,P,d,post,var):
    # Accept position and velocity. Temporarily attenuate attitude and bias response.
    f = var/(var+d[6:9]@d[6:9])
    A = m.k.inverse_mapping(X)
    prior = A@P@A.T
    scale = np.full(15,f)
    scale[3:9] = 1.
    diff = 1.-scale
    return d*scale,post+np.outer(diff,diff)*(prior-post)


@njit(cache=True,nogil=True)
def trace(t,u,z,anchors,arm,X,P,bias,var,scales,mode,measure,start):
    """Only the two online timing controls require the fading information calculation."""
    cursor = np.searchsorted(z[:,0],PREFIX,side='right')
    out = np.empty((len(t)//STRIDE+1,31))
    blank = np.empty((0,0))
    online = mode==RECOVER_E or mode==RECOVER_M
    G = np.zeros((15,15)) if online else blank
    had_support,weak_ticks,until = False,0,0.
    loss,count = 0.,0
    peaks = np.zeros(5)
    for i in range(np.searchsorted(t,PREFIX,side='right'),len(t)):
        imu,dt = .5*(u[i-1]+u[i]),t[i]-t[i-1]
        if online:
            B = backward(X[:3,:3].copy(),imu,bias,dt)
            G = np.exp(-dt/TAU)*(B.T@G@B)
        X,P = advance(X,P,bias,imu,dt,scales[i])
        while cursor<len(z) and z[cursor,0]<=t[i]:
            end = cursor+1
            while end<len(z) and z[end,0]==z[cursor,0]:
                end += 1
            d,post,value,n = correction(X,P,z[cursor:end],anchors,arm,t[i],var,
                                         G,blank,0.,0,blank)
            if n:
                use = mode if z[cursor,0]>=start else GROUP
                if online:
                    use = (MOMENT if mode==RECOVER_M else PHYSICAL) if t[i]<=until else GROUP
                if use in (SCHMIDT,PROTECTED,PARTIAL_E):
                    d,post = partial(X,P,d,post,var)
                X,cov,rp,rv = reset(X,d,post,use,measure,var)
                P = .5*(cov+cov.T)
                bias = bias+d[9:]
                peaks[0] = max(peaks[0],rp)
                peaks[1] = max(peaks[1],rv)
                peaks[2] = max(peaks[2],np.sqrt(d[:3]@d[:3]))
                peaks[3] = max(peaks[3],np.sqrt(d[6:9]@d[6:9]))
                peaks[4] += n
            loss += value
            cursor = end
        if i%STRIDE==0:
            if online:
                # Same test and delay as opportunity.monitor with RECOVER.
                _,weak = design(G)
                if weak<=.5:
                    had_support,weak_ticks = True,0
                elif had_support:
                    weak_ticks += 1
                    if weak_ticks>=20:
                        until = t[i]+1.
            out[count,0] = t[i]
            out[count,1:4] = X[:3,4]
            out[count,4:7] = X[:3,3]
            out[count,7:16] = X[:3,:3].flatten()
            out[count,16:19] = bias[3:]
            out[count,19] = loss
            x,y,h = X[0,0],X[1,0],X[2,0]
            den = max(1.e-10,x*x+y*y)
            j = np.array([-x*h/den,-y*h/den,1.])
            L = m.k.inverse_mapping(X)[6:8].copy()
            H = np.zeros((3,15))
            H[:2] = L
            H[2,:3] = j
            S = H@P@H.T
            out[count,20:26] = np.array([S[2,2],S[0,0],S[0,1],S[1,1],S[0,2],S[1,2]])
            out[count,26:31] = peaks
            peaks[:] = 0.
            count += 1
    return out[:count].copy()


def replay(r,s,x,sd,method,start=0.,measure=False):
    cue,spread = (r.cue,r.spread) if r.restart else (None,None)
    path,bank = estimate(s,x,sd,cue,spread,(MODES|TRIAL|ONLINE)[method],int(measure),float(start),runner=trace)
    if not np.isfinite(bank).all():
        raise ArithmeticError((method,r.file))
    return path,bank
