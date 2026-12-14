"""Local, fading information and gain control for the existing SE_2(3) branch.

The score uses world attitude perturbations and physical delta-v, delta-p.
Only the correction is expressed in the filter's body-right physical tangent.
"""
import sys
from pathlib import Path
from numba import njit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"heading_calibration"))
from frozen_panel import np, Rotation, PREFIX, prepare, combine, resolve
from motion_filter import (m, BIAS, ACC_PRIOR, LOW_SD, ACTIVE, STRIDE, DECISION,
                           LOCAL, NARROW, FOUR, advance)
from absolute import coupled_step

# Scales for a *separate* design calculation. They are never added to P.
D = np.array([.08,.08,np.pi/12, .7,.7,.7, .2,.2,.2,
              BIAS,BIAS,BIAS, ACC_PRIOR,ACC_PRIOR,ACC_PRIOR])
TAU = 1.0
BASE, GUARD, CURVE = 0, 1, 2
REPEAT, DIRECTION, SPEED, ALWAYS = 4, 8, 16, 32
# The three phase swaps are retrospective mechanisms, never deployable triggers.
EARLY, DURING, AFTER, HYBRID = 64,128,256,512
MEAN_ONLY, RESET_ONLY, RECOVER = 1024,2048,4096


@njit(cache=True)
def backward(R, imu, bias, dt):
    """Jacobian of inverse discrete motion in a fixed world tangent, frozen biases."""
    f = R@(m.k.GRAVITY*imu[:3]-bias[3:])
    dR,J = m.k.rotation_terms(dt*(np.pi/180*imu[3:]-bias[:3]))
    L = dt*(R@dR@J)
    S = m.k.skew(f)
    B = np.eye(15)
    B[:3,9:12] = L
    B[3:6,:3] = dt*S
    B[3:6,9:12] = dt*S@L
    B[3:6,12:15] = dt*R
    B[6:9,3:6] = -dt*np.eye(3)
    B[6:9,:3] = -.5*dt*dt*S
    B[6:9,9:] = -.5*dt*B[3:6,9:]
    return B


@njit(cache=True)
def design(G):
    C = np.linalg.inv(np.eye(15)+D[:,None]*(.5*(G+G.T))*D)
    weak = .5*(C[6,6]+C[7,7]+np.hypot(C[6,6]-C[7,7],2*C[6,7]))
    return C, min(1.,max(0.,weak))


@njit(cache=True)
def guard_matrix(R,C,weak):
    """Retain direct range information. Dampen uncertain cross-corrections."""
    W = np.eye(15)
    # No attenuation if the worst horizontal variance has at least halved.
    a = .5*max(0., 2.*weak-1.)
    if a>0.:
        W[:3,:3] -= a*(R.T@C[:3,:3].copy()@R)
        W[3:6,3:6] -= a*C[3:6,3:6]
        W[6:9,6:9] -= a*C[6:9,6:9]
        W[9:,9:] -= a*C[9:,9:]
    return W


@njit(cache=True)
def curvature(direction,radius,V):
    return (np.trace(V)-direction@(V@direction))/(2.*radius)


@njit(cache=True)
def correction(X,P,obs,anchors,arm,t,var,G,C,weak,method,counts):
    """Same fixed epoch linearization and robust likelihood as absolute.epoch.

    The contraction applies to the entire batch once. The covariance adds back
    exactly the variance lost relative to a full update in this linearization.
    """
    R = X[:3,:3].copy()
    off = R@arm
    back = m.k.inverse_mapping(X)
    prior = back@P@back.T
    post = prior.copy()
    d = np.zeros(15)
    Hrot = -R@m.k.skew(arm)
    world = -m.k.skew(off)
    used,loss = 0,0.
    for z in obs:
        lag = z[0]-t
        q = X[:3,4]+lag*X[:3,3]+off
        delta = q-anchors[int(z[1])]
        r = max(np.sqrt(delta@delta),1.e-9)
        g = delta/r
        shift = 0.
        # Include lever and timing sensitivity in the antenna covariance.
        V = np.zeros((3,3))
        if method & CURVE:
            H = np.zeros((3,15))
            H[:,:3] = Hrot
            H[:,3:6] = lag*np.eye(3)
            H[:,6:9] = np.eye(3)
            V = H@prior@H.T
            shift = curvature(g,r,V)
        if obs.shape[1]==4:
            b = q-anchors[int(z[2])]
            rb = max(np.sqrt(b@b),1.e-9)
            if method & CURVE:
                shift = curvature(b/rb,rb,V)-shift
            g = b/rb-g
            r = rb-r
        row = np.zeros(15)
        row[:3] = g@Hrot
        row[3:6] = lag*g
        row[6:9] = g
        # Clip the second-order approximation outside its local regime.
        e = z[-1]-r-max(-np.sqrt(var),min(np.sqrt(var),shift))
        Rz = var
        if method & REPEAT:
            a = int(z[1])
            bidx = int(z[2]) if obs.shape[1]==4 else a
            key = min(a,bidx)*len(anchors)+max(a,bidx)
            age = z[0]-counts[key,0]
            n = np.exp(-age/.2)*counts[key,1]
            counts[key,0],counts[key,1] = z[0],n+1.
            weight = 1.
            if method & DIRECTION:
                # Prior evidence along this ray after marginalizing the other states.
                remaining = g@(C[6:9,6:9].copy()@g)/max(g@g,1.e-12)
                weight = min(1.,max(0.,1.-remaining))**2
            Rz *= 1.+.25*n*weight
        S = row@(prior@row)+Rz
        u = abs(e)/np.sqrt(S)
        loss += .5*np.log(S)+(.5*u*u if u<=m.HUBER else m.HUBER*(u-.5*m.HUBER))
        if u*u>m.GATE_NIS:
            continue
        noise = Rz*max(1.,u/m.HUBER)
        c = post@row
        s = row@c+noise
        d += c*((e-row@d)/s)
        post -= np.outer(c,c)/s
        if G.size:
            row[:3] = g@world
            G += np.outer(row,row)/noise
        used += 1
    if used and method & GUARD and weak>.5:
        W = guard_matrix(R,C,weak)
        d = W@d
        L = np.eye(15)-W
        post += L@(prior-post)@L.T
    return d,post,loss,used


@njit(cache=True)
def condition(X,P,bias,obs,anchors,arm,t,var,G,C,weak,method,kind,counts):
    d,post,loss,used = correction(X,P,obs,anchors,arm,t,var,G,C,weak,method,counts)
    if not used:
        return X,P,bias,loss,used
    # Crossed controls intervene in only one block. They are not proposed filters.
    mean = 0 if (method & MEAN_ONLY) and obs[0,0]>=20. else kind
    reset = 0 if (method & RESET_ONLY) and obs[0,0]>=20. else kind
    result,A = coupled_step(X,d,mean,reset)
    cov = A@post@A.T
    return result,.5*(cov+cov.T),bias+d[9:],loss,used


@njit(cache=True)
def velocity_prior(X,P,bias,C,weak,method,kind,scale):
    """Sensitivity experiment: broad velocity regularizer, one opportunity per second."""
    a = 1. if method & ALWAYS else max(0.,2.*weak-1.)
    if a<=0.:
        return X,P,bias
    H = np.zeros((3,15))
    H[:,3:6] = np.eye(3) if method & ALWAYS else C[6:9,6:9].copy()
    back = m.k.inverse_mapping(X)
    physical = back@P@back.T
    U = physical@H.T
    # 1 m/s when quiet. Broaden to 5 m/s during strong motion.
    S = H@U+np.eye(3)*(5.*scale)**2/a
    K = np.linalg.solve(S,U.T).T
    d = -K@(H[:,3:6].copy()@X[:3,3].copy())
    result,A = coupled_step(X,d,kind,kind)
    post = A@(physical-K@U.T)@A.T
    return result,.5*(post+post.T),bias+d[9:]


@njit(cache=True,nogil=True)
def monitor(t,u,z,anchors,arm,X,P,bias,var,scales,method,kind,tau):
    cursor = np.searchsorted(z[:,0],PREFIX,side="right")
    G = np.zeros((15,15))
    C = np.eye(15)
    weak = 1.
    out = np.empty((len(t)//STRIDE+1,31))
    counts = np.zeros((len(anchors)**2,2))
    loss,count,used,seen = 0.,0,0,0
    last = PREFIX
    had_support,weak_ticks,until = False,0,0.
    for i in range(np.searchsorted(t,PREFIX,side="right"),len(t)):
        dt = t[i]-t[i-1]
        imu = .5*(u[i-1]+u[i])
        B = backward(X[:3,:3].copy(),imu,bias,dt)
        G = np.exp(-dt/tau)*(B.T@G@B)
        X,P = advance(X,P,bias,imu,dt,scales[i])
        while cursor<len(z) and z[cursor,0]<=t[i]:
            end = cursor+1
            while end<len(z) and z[end,0]==z[cursor,0]:
                end += 1
            phase = EARLY if z[cursor,0]<8. else (DURING if z[cursor,0]<20. else AFTER)
            physical = ((method & phase)!=0 or ((method & HYBRID)!=0 and weak>.5)
                        or ((method & RECOVER)!=0 and t[i]<=until))
            X,P,bias,value,n = condition(X,P,bias,z[cursor:end],anchors,arm,t[i],
                                           var,G,C,weak,method,0 if physical else kind,counts)
            if n:
                last = z[cursor,0]
            used += n
            seen += end-cursor
            cursor = end
            loss += value
        if i%STRIDE==0:
            C,weak = design(G)
            if method & RECOVER:
                if weak<=.5:
                    had_support,weak_ticks = True,0
                elif had_support:
                    weak_ticks += 1
                    if weak_ticks>=20:
                        until = t[i]+1.
            if method & SPEED and i%100==0 and i>=200:
                X,P,bias = velocity_prior(X,P,bias,C,weak,method,kind,scales[i])
            out[count,0] = t[i]
            out[count,1:4] = X[:3,4]
            out[count,4:7] = X[:3,3]
            out[count,7:16] = X[:3,:3].flatten()
            out[count,16:19] = bias[3:]
            out[count,19] = loss
            x,y,h = X[0,0],X[1,0],X[2,0]
            r2 = max(1.e-10,x*x+y*y)
            j = np.array([-x*h/r2,-y*h/r2,1.])
            out[count,20] = j@P[:3,:3].copy()@j
            out[count,21] = 1.-weak
            out[count,22] = 1.-C[2,2]
            out[count,23] = 1.-np.trace(C[9:12,9:12])/3.
            out[count,24] = 1.-np.trace(C[12:,12:])/3.
            out[count,25] = t[i]-last
            out[count,26] = used
            out[count,27] = seen
            out[count,28] = G[6,6]+G[7,7]+G[8,8]
            A = m.k.inverse_mapping(X)
            pos = A[6:8].copy()
            out[count,29] = np.sqrt(max(np.trace(pos@P@pos.T),0.))
            out[count,30] = .5*(G[6,6]+G[7,7]-np.hypot(G[6,6]-G[7,7],2*G[6,7]))
            count += 1
    return out[:count].copy()


def branch(sensors,state,sd,scale,angle,width,method,kind=1,tau=TAU,runner=monitor):
    """Use the frozen antenna prior from motion_filter.one with an instrumented trace."""
    t,imu,_,_,arm = sensors
    (tilt,_,bias),(pv,cov),wait = state
    R = Rotation.from_euler('z',angle,degrees=True).as_matrix()@tilt
    rate = np.radians(imu[t<=PREFIX,3:].mean(axis=0))-bias[:3]
    speed = R@np.cross(rate,arm)
    X = np.eye(5)
    X[:3,:3],X[:3,3],X[:3,4] = R,pv[3:]-speed,pv[:3]-R@arm
    prior = m.util.PHYSICAL.copy()
    level = (scale[t<=PREFIX].max()-LOW_SD)/(1.-LOW_SD)
    prior[:2,:2] += np.eye(2)*(ACTIVE*level)**2
    prior[2,2] = np.radians(width)**2
    prior[3:9,3:9] = cov
    prior[9:12,9:12] = np.eye(3)*BIAS**2
    prior[12:,12:] = np.eye(3)*ACC_PRIOR**2
    T = np.eye(15)
    T[:3,:3],T[3:6,:3] = R.T,m.k.skew(speed)
    T[3:6,9:12],T[6:9,:3] = -R@m.k.skew(arm),m.k.skew(R@arm)
    A = m.k.mapping(X)@T
    path = runner(*sensors,X,A@prior@A.T,bias,sd**2,scale,method,kind,tau)
    return path[path[:,0]>=DECISION-1e-8] if wait else path


def estimate(sensors,state,sd,cue=None,spread=None,method=BASE,kind=1,tau=TAU,runner=monitor):
    """Publish with the inherited four-wide plus optional narrow mixture."""
    state,scale,_ = prepare(sensors,state)
    angles = list(FOUR)
    widths = [LOCAL]*4
    if cue is not None:
        R = state[0][0]
        angles.insert(0,cue-np.degrees(np.arctan2(R[1,0],R[0,0])))
        widths.insert(0,NARROW)
    bank = np.stack([branch(sensors,state,sd,scale,a,w,method,kind,tau,runner)
                     for a,w in zip(angles,widths,strict=True)])
    path = combine(bank,'soft') if cue is None else resolve(bank,spread)[0]
    return path,bank
