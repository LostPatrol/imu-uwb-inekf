"""Real-time, tightly coupled inertial and colored radio error filter."""
import sys
from dataflow import CACHE, JOBS, ARMS, np, njit, P0, Q, propagate, radio, retract, run, read

# (bias representation, fraction of original variance, time constant, sigma scale)
CONFIG = dict(B=('node',0.,1.,1.),G=('node',.25,1.,1.),L=('pair',.25,1.,1.),
              W=('node',0.,1.,1.5),fast=('node',.25,.2,1.),slow=('node',.25,5.,1.),
              weak=('node',.0625,1.,1.),strong=('node',.5,1.,1.))


def design(d,kind):
    n = len(d.y)
    if kind=='pair' and d.diff:
        Z = np.zeros((n,len(d.edges)))
        Z[np.arange(n),d.pair] = np.where(d.a<d.b,1.,-1.)
    else:
        Z = np.zeros((n,len(d.nodes)))
        Z[np.arange(n),d.a] = 1.
        if d.diff:
            Z[np.arange(n),d.b] = -1.
            Z *= -1./np.sqrt(2.)
    return Z


CONFIG['narrow'] = ('node',0.,1.,.7)
SCALE = {'U':1,'R':2,'H':3,'X':4,'S':5,'short':2,'long':2,'contrast':6,'rate':7,'match':8}


@njit(cache=True)
def forecast(history,a,b,e,method):
    # Global, same unordered edge, shared endpoints, endpoints excluding e.
    total = history[0,1]/(1.+history[0,0])
    if method==1:
        return total
    if method in (6,7):
        if history[0,0]==0.:
            return 0.
        same = history[e,0]/(1.+history[e,0])*history[0,1]/history[0,0]
        if method==7:
            return same-total
        return history[e,1]/(1.+history[e,0])-same
    if method==5:
        return history[e,1]/(1.+history[e,0])
    if method==2 or (a==b and method==3):
        return history[e,1]/(1.+history[e,0])-total
    if method==3:
        return .5*(history[a,1]/(1.+history[a,0])+history[b,1]/(1.+history[b,0]))-total
    if a==b:
        return 0.
    other = (history[0,1]-history[e,1])/(1.+history[0,0]-history[e,0])
    va = (history[a,1]-history[e,1])/(1.+history[a,0]-history[e,0])
    vb = (history[b,1]-history[e,1])/(1.+history[b,0]-history[e,0])
    return .5*(va+vb)-other


@njit(cache=True)
def update(history,a,b,e,z2):
    s = 4.*z2/(4.+z2)-1.
    for key in (0,a,e):
        history[key,0] += 1.
        history[key,1] += s
    if a!=b:
        history[b,0] += 1.
        history[b,1] += s


def identifiers(d):
    return np.ascontiguousarray(np.c_[d.a+1,d.b+1,d.pair+len(d.nodes)+1])


@njit(cache=True,nogil=True)
def track(R,x,P,Q,group,imu,lever,idx,aa,bb,diff,y,Z,sigma,fraction,T,ids,model,tape=None,exchange=None,
          states=None,position_step=None,snapshots=None,resume=None,probe=None):
    # C and V are the cross and radio blocks in the same physical tangent
    # used by both branches. Time update of the radio process is exact.
    n = Z.shape[1]
    colored = sigma*sigma*fraction
    white = sigma*sigma-colored
    V0 = colored*np.eye(n)
    V = V0.copy()
    mean = np.zeros(n)
    C = np.zeros((len(P),n))  # the legacy covariance includes three inactive slots
    history = np.zeros((1+ids.max() if ids.size else 1,2))
    hist = np.empty((max(0,(len(imu)-440+4)//5),10))
    j,last = 0,0
    # R has uncolored observation noise. Checkpoint only its causal adaptation state.
    if resume is not None:
        assert fraction==0. and model==2
        history[:] = resume[0][:len(history)]
        last = resume[1]
    score,dev,count,component = 0.,0.,0.,0.
    for k in range(len(imu)+1):
        if k>0:
            R,x,F = propagate(R,x,imu[k-1])
            P = F@P@F.T+Q
            if fraction>0.:
                C = F@C
        while j<len(y) and idx[j]==k:
            pred,h = radio(R,x,lever,aa[j],bb[j],diff)
            l = P@h
            r0 = y[j]-pred
            r = r0
            var = white+h@l
            bias = 0.
            if fraction>0.:
                if k!=last:
                    decay = np.exp(-.01*(k-last)/T)
                    mean *= decay
                    C *= decay
                    V = decay**2*V+(1.-decay**2)*V0
                    last = k
                z = Z[j]
                bias = z@mean
                r -= bias
                l += C@z
                t = C.T@h+V@z
                var = white+h@l+z@t
            if model:
                if k!=last:
                    history *= np.exp(-.01*(k-last)/T)
                    last = k
                a,b,e = ids[j]
                if model==8:
                    # Per-edge innovation covariance matching with a nominal
                    # pseudo-observation and the same log range as S.
                    ratio = (1.+history[e,1])/(1.+history[e,0])
                    logvar = np.log(min(np.exp(3.),max(np.exp(-1.),ratio)))
                    history[e,0] += 1.
                    history[e,1] += (r*r-(var-white))/white
                else:
                    logvar = forecast(history,a,b,e,model)
                    update(history,a,b,e,r*r/var)
                if exchange is not None:
                    if model==-1:
                        logvar = exchange[j]
                    else:
                        exchange[j] = logvar
                var += white*np.expm1(logvar)
            assert var>0.
            score += .5*np.log(var)+2.*np.log1p(.25*(r*r/var))
            dev += np.log1p(.25*(r*r/var))
            count += 1.
            component += bias*bias
            S = var*(1.+.25*(r*r/var))
            if tape is not None:
                tape[j,0],tape[j,1],tape[j,2],tape[j,3] = pred,bias,var,r
            R,x,L = retract(R,x,l*(r/S),group)
            if fraction>0.:
                mean += t*(r/S)
                C = L@(C-np.outer(l,t)/S)
                V -= np.outer(t,t)/S
            P = L@(P-np.outer(l,l)/S)@L.T
            P = .5*(P+P.T)
            # Paired feedback diagnostic. Record nominal posterior means, or
            # constrain selected non-position means to that unperturbed run.
            if probe is not None:
                flags,reference = probe
                if flags==0:
                    reference[j,:9] = R.reshape(9)
                    reference[j,9:24] = x
                else:
                    if flags&1:
                        x[:3] = reference[j,9:12]
                    if flags&2:
                        R = reference[j,:9].copy().reshape(3,3)
                    if flags&4:
                        x[6:] = reference[j,15:24]
            j += 1
        if snapshots is not None and k>=440 and k<len(imu) and (k-440)%100==0:
            assert fraction==0. and model==2
            rec = (k-440)//100
            snapshots[0][rec] = P
            snapshots[1][rec] = history
            snapshots[2][rec] = last-k
        # Experimental one-time intervention, after this epoch's packets.
        # Translate only the world horizontal position, in the physical tangent.
        if position_step is not None and k==position_step[0]:
            x[3] += position_step[1]
            x[4] += position_step[2]
        # Optional every-50-ms posterior and proper prequential score.
        # The same kernel can also follow a freshly initialized short segment.
        if states is not None and k%5==0:
            row = states[k//5]
            row[:9] = R.reshape(9)
            row[9:24] = x
            row[24] = score
            row[25] = np.sqrt(P[6,6]+P[7,7])
        if k>=440 and k<len(imu) and k%5==0:
            row = hist[(k-440)//5]
            row[:3] = x[3:6]
            row[3] = np.arctan2(R[1,0],R[0,0])
            row[4] = score
            row[5] = np.sqrt(P[6,6]+P[7,7])
            row[6] = dev
            row[7] = count
            row[8] = component
            row[9] = np.sqrt(P[2,2])
    assert j==len(idx)
    return hist


def initial(d,j):
    angle = .5*np.pi*j
    c,s = np.cos(angle),np.sin(angle)
    R = np.array([[c,-s,0],[s,c,0],[0,0,1]])@d.tilt
    return R,np.r_[np.zeros(3),d.tag-R@d.lever,np.zeros(9)]


def arguments(d,spec):
    kind,f,T,scale = CONFIG['B' if spec in SCALE else spec]
    T = {'short':.2,'long':5.}.get(spec,T)
    return (d.imu,d.lever,d.idx,d.nodes[d.a],d.nodes[d.b],d.diff,d.y,
            design(d,kind),d.sigma*scale,f,T,identifiers(d),SCALE.get(spec,0))


def replay(d,spec,arm,tape=None):
    pars = arguments(d,spec)
    paths = np.stack([track(*initial(d,j),P0,Q,int(arm=='GG'),*pars,
                            None if tape is None else tape[j]) for j in range(4)])
    assert np.isfinite(paths).all()
    return paths


def execute(spec):
    def record(i):
        d = read(i)
        if spec in ('L','X','H') and not d.diff:
            # Equality is also tested with a real pair rerun in check.py.
            return
        data = {arm:replay(d,spec,arm) for arm in ARMS}
        np.savez(CACHE/f'{spec}_{i}.npz',**data)
    print(spec,flush=True)
    run(record)


def get(i,d,spec):
    same = {'L':'G','H':'R','X':'B'}
    return read(i,spec if d.diff else same.get(spec,spec))


if __name__=='__main__':
    for spec in sys.argv[1:] or ['B','G','L','W']:
        execute(spec)
