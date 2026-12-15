"""A per-branch information budget for real range / range-difference updates."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gyro_boundary'))
from replay import njit, propagate, radio, retract, cross

SD = np.repeat([.08,.45,.30,.015,.15,0.],3)
SD[2] = .55
P0 = np.diag(SD**2)
Q = .01*np.diag(np.repeat([.005,.08,0.,.0001,.002,0.],3)**2)
ARMS = ('EE','GG','GN','EN')


@njit(cache=True)
def orbit(x,origin,t):
    # (yaw about origin, translation, velocity shift)
    n = np.zeros((18,7))
    n[2,0] = 1.
    n[3,0],n[4,0] = -x[1],x[0]
    n[6,0],n[7,0] = origin[1]-x[4],x[3]-origin[0]
    for j in range(3):
        n[6+j,1+j],n[3+j,4+j],n[6+j,4+j] = 1.,1.,t
    return n


@njit(cache=True)
def invariant_shift(delta):
    # No coordinate reset in right-invariant errors, expressed in physical errors.
    L = np.eye(18)
    L[3:6,:3] = -cross(delta[:3])
    L[6:9,:3] = -cross(delta[3:6])
    return L


@njit(cache=True)
def project(P,N,A,D):
    # A = inv(chol(info)); D = A N.T inv(P) N A.T, using the physical 15-state block.
    vals,U = np.linalg.eigh(.5*(D+D.T))
    rank = 0
    cost = 0.
    for i in range(len(vals)):
        if vals[i]>1.+1.e-10:
            z = N@(A.T@U[:,i].copy())
            P[:15,:15] += (1.-1./vals[i])*np.outer(z,z)
            rank += 1
            cost += .5*(vals[i]-1.-np.log(vals[i]))
    return rank,cost


@njit(cache=True,nogil=True)
def branch(R,x,P,Q,u,lever,idx,a,b,diff,y,sigma,group,transport,check,clip,
           snapshots=None,decay=0,alternate=None,tape=None,cauchy_scale=2.,lag=None):
    n = len(u)+1
    origin = x[3:6].copy()
    info = np.diag(1./np.array([P[2,2],P[6,6],P[7,7],P[8,8],P[3,3],P[4,4],P[5,5]]))
    history = np.zeros((n,9))
    audit = np.zeros((n,5))
    j = 0
    score = 0.
    score_alt = 0.
    # Optional one-second fixed-lag readout in the *original* physical
    # tangent. The frozen state never feeds back into the live filter.
    if lag is not None:
        cov = np.zeros_like(P)
        increment = np.zeros(len(P))
    for k in range(n):
        if k>0:
            R,x,F = propagate(R,x,u[k-1])
            P = F@P@F.T+Q
            if lag is not None:
                cov = cov@F.T
        while j<len(idx) and idx[j]==k:
            pred,h = radio(R,x,lever,a[j],b[j],diff)
            r = y[j]-pred
            l = P@h
            nominal = sigma**2+h@l
            z2 = r*r/nominal
            if tape is not None:
                tape[j,0],tape[j,1],tape[j,2] = r,nominal,score
            if decay==1:
                # Optional contamination control. Identical below two nominal SD.
                S = nominal*max(1.,z2/4.)
                score += .5*np.log(nominal)+(.5*z2 if z2<=4. else 2.+2.*np.log(z2/4.))
            elif decay==2:  # Huber on the standardized innovation
                S = nominal*max(1.,np.sqrt(z2)/2.)
                score += .5*np.log(nominal)+(.5*z2 if z2<=4. else 2.*np.sqrt(z2)-2.)
            elif decay==3:  # Cauchy M-loss, default cutoff shared with the other variants
                c2 = cauchy_scale**2
                S = nominal*(1.+z2/c2)
                score += .5*np.log(nominal)+.5*c2*np.log1p(z2/c2)
            elif decay==4:  # Gaussian core, integrable log-Pareto tail, C1 at |z|=2
                tail = .5*np.log(max(1.,z2/4.))
                S = nominal*max(1.,z2/(1.+3./(1.+tail)))
                score += .5*np.log(nominal)+(.5*z2 if z2<=4. else 2.+tail+3.*np.log1p(tail))
            else:
                noise = sigma**2*max(1.,abs(r)/(2.*np.sqrt(nominal)))
                S = noise+h@l
                score += .5*(np.log(S)+r*r/S)
            if decay:
                noise = S-h@l
            if alternate is not None:
                if decay==0:
                    score_alt += .5*np.log(nominal)+(.5*z2 if z2<=4. else 2.+2.*np.log(z2/4.))
                else:
                    old = sigma**2*max(1.,abs(r)/(2.*np.sqrt(nominal)))+h@l
                    score_alt += .5*(np.log(old)+r*r/old)
            if check:
                row = h@orbit(x,origin,.01*k)
                info += np.outer(row,row)/noise
            inc = l*(r/S)
            A,w,L = retract(R,x,inc,group)
            if transport:
                L = invariant_shift(w-x)
            R,x = A,w
            if lag is not None:
                cross_h = cov@h
                increment += cross_h*(r/S)
                cov = (cov-np.outer(cross_h,l)/S)@L.T
            post = P-np.outer(l,l)/S
            P = L@post@L.T
            P = .5*(P+P.T)
            j += 1
        history[k,:3] = x[3:6]
        history[k,3] = np.arctan2(R[1,0],R[0,0])
        history[k,4] = score
        if alternate is not None:
            alternate[k] = score_alt
        history[k,5] = np.sqrt(P[2,2])
        history[k,6:] = x[:3]
        if check and k%5==0:
            N = orbit(x,origin,.01*k)[:15].copy()
            restricted = N.T@np.linalg.solve(P[:15,:15].copy(),N)
            A = np.linalg.inv(np.linalg.cholesky(info))
            D = A@restricted@A.T
            if clip and k:
                rank,cost = project(P,N,A,D)
                audit[k,3],audit[k,4] = rank,cost
                if rank:
                    restricted = N.T@np.linalg.solve(P[:15,:15].copy(),N)
                    D = A@restricted@A.T
                    history[k,5] = np.sqrt(P[2,2])
            audit[k,0] = np.linalg.eigvalsh(.5*(D+D.T))[-1]
            audit[k,1] = np.sqrt(A[:,0]@A[:,0])
            # Compare only the yaw component after eliminating translation and boost.
            audit[k,2] = np.sqrt(np.linalg.inv(restricted)[0,0])
        if lag is not None and (k+60)%100==0:
            slot = (k+60)//100
            if slot>=2:
                lag[slot-1] = increment[:9]
            cov = P.copy()
            increment[:] = 0.
        if snapshots is not None and (k+60)%100==0:
            # Optional one-second readout for the cross-recording ambiguity audit.
            slot = (k+60)//100
            snapshots[slot,:9] = R.reshape(9)
            snapshots[slot,9:24] = x
            snapshots[slot,24] = np.sqrt(P[6,6]+P[7,7])
            snapshots[slot,25] = score
    assert j==len(idx)
    return history,audit


def run(d,arm,angles=(0,1,2,3),check=True):
    histories,audits = [],[]
    for angle in angles:
        c,s = np.cos(angle*np.pi/2),np.sin(angle*np.pi/2)
        R = np.array([[c,-s,0],[s,c,0],[0,0,1]])@d.tilt
        x = np.r_[np.zeros(3),d.tag-R@d.lever,np.zeros(9)]
        path,audit = branch(R,x,P0,Q,d.imu,d.lever,d.idx,d.a,d.b,d.diff,d.y,
                            d.sigma,int(arm[0]=='G'),arm[1]=='N',check,arm[1]=='P')
        if check:
            assert np.isfinite(path).all()
        histories.append(path)
        audits.append(audit)
    paths = np.stack(histories)
    winner = paths[:,:,4].argmin(axis=0)
    best = paths[winner,np.arange(len(winner))]
    broken = np.flatnonzero(~np.isfinite(paths).all(axis=(0,2)))
    if len(broken):
        best[broken[0]:] = np.nan
    return paths,np.stack(audits),winner,best
