"""Fixed-horizon design and paired ESKF / SE_2(3) evaluation."""
from geometry import *
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import argparse
from numba import njit
from replay import rotation as gexp

T = 6.
GOAL = np.array([4.,0.,0.])
RMS = 1.5
B,BASE,SHAPE = future(T, GOAL, Z, RMS)
SIG = .15
COUNT = 48
IDX = np.arange(2,501,2)
IDS = np.column_stack([np.arange(len(IDX))%8,(np.arange(len(IDX))+1)%8])
POS = [[0.,0.,1.3],[-1.2,.7,1.1],[1.4,-.8,1.7]]
COSTS = ['D','E','Bias','Now','Nominal','Robust']
EXT = False


def configure(extension):
    global T,GOAL,B,BASE,SHAPE,EXT,COSTS
    EXT = extension
    T,GOAL = (10.,Z) if EXT else (6.,np.array([4.,0.,0.]))
    B,BASE,SHAPE = future(T, GOAL, Z, RMS)
    COSTS = ['D','E','Bias','Now','Nominal','Robust']+(['Mean'] if EXT else [])


def actions():
    # Same rest-to-rest smooth translation pulse and angular excursion budgets.
    t = np.linspace(0,1,501)
    pulse = np.sin(np.pi*t)**4
    a = np.diff(pulse,n=2)/dt**2
    a = np.r_[a[0]/2,a]
    # Enforce exact zero velocity and position residual for the discrete pulse.
    s = np.arange(500)+.5
    C = np.stack([np.ones(500),s]).T
    a -= C@np.linalg.lstsq(C,a,rcond=None)[0]
    a /= np.max(abs(dt**2*np.cumsum(np.cumsum(a)-.5*a)))
    yield 'idle',np.tile(np.r_[-G,Z],(500,1))
    for i,axis in enumerate([I[0],I[1],I[2],np.ones(3)/np.sqrt(3)]):
        phi = np.deg2rad(38)*np.sin(2*np.pi*t)*np.sin(np.pi*t)**2
        omega = np.diff(phi)[:,None]*axis/dt
        mid = exp(.5*(phi[:-1]+phi[1:])[:,None]*axis)
        for j,h in enumerate(np.arange(4)*np.pi/4):
            acc = a[:,None]*np.array([np.cos(h),np.sin(h),0.])
            yield f'r{i}t{j}',np.ascontiguousarray(np.c_[mv(mid.transpose(0,2,1),acc-G),omega])


def scenes():
    for layout in range(1,5):
        anchor = np.load(g.UTIL/'survey-results'/f'anchor_const{layout}.npz')['an_pos']
        for i,p0 in enumerate(POS):
            for k in range(2):
                sd = np.repeat([.035,.18,.15,.008,.08],3)
                sd[2],sd[11] = [(.12,.008),(.55,.025)][k]
                if EXT and k==0:
                    sd[:2],sd[9:11],sd[12:],sd[11] = .004,.0005,.008,.025
                yield f'L{layout}P{i}S{k}',anchor,np.array(p0),sd


def plan(scene):
    name,anchors,p0,sd = scene
    rows = []
    for a,obs in actions():
        tick = perf_counter()
        P,Pi,info,ys,R,x = planned(I,p0,obs,anchors,IDS,IDX,sd,SIG)
        assert np.linalg.norm(x[3:6]-p0)+np.linalg.norm(R-I)+np.linalg.norm(x[:3])<1.e-8
        score,nom,vec = design(P,B)
        inv,_,_ = design(Pi,B)
        e = np.linalg.eigvalsh(sd[:,None]*info*sd)
        rows.append(dict(scene=name,act=a,D=-np.log(e).sum(),E=-e[0],
            Bias=np.trace(P[9:,9:]/sd[9:]**2),Now=np.sqrt(np.trace(P[6:9,6:9])),
            Nominal=nom,Robust=score,Group=inv,gap=np.max(abs(P-Pi)),
            Mean=np.sqrt(nom**2+np.sum((B[1:]@np.linalg.cholesky(P))**2)/3),
            ux=vec[0],uy=vec[1],uz=vec[2],ms=1000*(perf_counter()-tick)))
    return rows


def policies(frame):
    sel = {key:frame[key].idxmin() for key in COSTS}
    assert sel['Robust']==frame.Group.idxmin()
    return dict(Idle='idle',Fixed='r0t0',**sel)


@njit(cache=True,nogil=True)
def outage(R,x,base,shape):
    # Closed linear dependence on the future acceleration, even for finite bias.
    D = np.zeros((3,3))
    p = x[3:6]+len(base)*dt*x[:3]
    w = -dt*x[6:9]
    A = gexp(w)[0]
    mid = R@gexp(.5*w)[0]
    for i in range(len(base)):
        factor = (len(base)-i-.5)*dt*dt
        p += factor*(mid@(base[i]-G-x[9:12])+G)
        D += (factor*shape[i])*mid
        mid = mid@A
    return p,D


@njit(cache=True,nogil=True)
def ideal(p0,u,a,b,idx,lever):
    R = np.eye(3)
    x = np.zeros(15)
    x[3:6] = p0
    y = np.zeros(len(idx))
    j = 0
    for i in range(len(u)):
        R,x,F = propagate(R,x,u[i])
        if j<len(idx) and idx[j]==i+1:
            y[j],_ = radio(R,x,lever,a[j],b[j],True)
            j+=1
    return y


def evaluate(args,offset=0,reset=None):
    scene,act,stress,mode,N = args
    name,anchors,p0,sd = scene
    rng = np.random.default_rng(8421+offset+int(name[1])*100+int(name[3])*10+int(name[5]))
    prior = rng.normal(size=(N,15))*sd
    noise = SIG*rng.normal(size=(N,len(IDX)))
    u = dict(actions())[act]
    if stress:
        noise += rng.normal(0,.09,(N,8))[:,IDS[:,0]]
        noise += .6*(rng.random(noise.shape)<.04)*rng.choice([-1,1],noise.shape)
    start = exp(prior[:,:3])
    P = np.diag(np.r_[sd,Z]**2)
    Q = np.zeros((18,18))
    sig = np.full(len(IDX),SIG)
    a,b = [np.ascontiguousarray(anchors[c]) for c in IDS.T]
    y = ideal(p0,u,a,b,IDX,arm)
    raw = []
    for i in range(N):
        x0 = np.r_[prior[i,3:6],p0+prior[i,6:9],prior[i,9:],Z]
        R,x,C,_,rob,_ = forward(start[i],x0,P,Q,u,arm,IDX,a,b,True,y+noise[i],sig,mode,mode if reset is None else reset)
        p,L = outage(R,x,BASE,SHAPE)
        data = np.c_[p-p0-GOAL,L]
        raw.append(np.r_[data.ravel(),np.linalg.norm(x[3:6]-p0),g.angle(R),rob])
    raw = np.array(raw)
    assert np.isfinite(raw).all()
    return pd.DataFrame(raw,columns=[f'e{i}' for i in range(12)]+['p5','angle','down']).assign(
        scene=name,act=act,noise=['white','mixed'][stress],method=['ESKF','InEKF'][mode],seed=np.arange(N))


def run(mode,N):
    tick = perf_counter()
    suffix = '_closed' if EXT else ''
    if mode=='plan':
        rows = []
        for scene in scenes():
            rows.extend(plan(scene))
            print(scene[0],round(perf_counter()-tick,1),flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(OUT/f'plans{suffix}.csv',index=False,float_format='%.15g')
        print(df.gap.max(),df.ms.median())
        return
    plans = pd.read_csv(OUT/f'plans{suffix}.csv').set_index('act')
    jobs = []
    for scene in scenes():
        frame = plans[plans.scene==scene[0]]
        sel = policies(frame)
        for stress in [0,1]:
            for armno in [0,1]:
                for action in sorted(set(sel.values())):
                    jobs.append((scene,action,stress,armno,N))
    results = [evaluate(jobs[0])]
    print(len(jobs),'jobs, warm',perf_counter()-tick,flush=True)
    with ThreadPoolExecutor(5) as pool:
        for k,frame in enumerate(pool.map(evaluate,jobs[1:])):
            results.append(frame)
            if k%50==0: print(k,round(perf_counter()-tick,1),flush=True)
    df = pd.concat(results,ignore_index=True)
    df.to_csv(OUT/f'draws{suffix}.csv.gz',index=False,float_format='%.10g',compression={'method':'gzip','mtime':0})
    print(len(df),perf_counter()-tick)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step',choices=['plan','sample'])
    parser.add_argument('--closed',action='store_true')
    args = parser.parse_args()
    configure(args.closed)
    run(args.step,COUNT)
