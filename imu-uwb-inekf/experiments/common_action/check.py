"""Independent checks for convex geometry, group transport and frozen-state updates."""
import sys
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from bank import CACHE, OUT, ARMS, np, pd, read, trajectory, rotation
from align import normal, predict, window, paths
from score import norm, gap
from blocks import decision
from transport import P0, Q, branch
from replay import radio, propagate, retract


def geometry():
    gen = np.random.default_rng(881)
    for i in range(120):
        p = gen.normal(size=(4,2))
        u = gen.normal(size=(2,2))
        if i%3==0:
            p[1:] = p[0]
        elif i%3==1:
            p[:,1] = 0.
        if i%2==0:
            u[1] = u[0]
        z = decision(p,u)
        v = (u[None]-p[:,None]).reshape(-1,2)
        f = minimize(lambda a: norm(a@v)**2,np.ones(8)/8,bounds=[(0.,1.)]*8,
                     constraints={'type':'eq','fun':lambda a:a.sum()-1.},method='SLSQP',
                     options={'ftol':1.e-13})
        assert f.success and abs(f.fun-z@z)<1.e-9
        np.testing.assert_allclose(2*np.min(v@z)-z@z,z@z,atol=1.e-9)
        x,y = u
        rx,ry = gap(p,x),gap(p,y)
        value = ry@ry-rx@rx-2*rx@(y-x)
        assert norm(rx-ry)**2-1.e-9<=value<=norm(x-y)**2+1.e-9
    print('set projection and marginal value bounds OK')


def action(d,arm):
    j = 4
    k = 100*d.t[j]-60
    st,w,q,args,_ = window(d,arm,j,100)
    src = paths(d,k,st)
    t = .01*np.arange(-200,101)[:,None,None]
    phi = np.array([.30,-.12,1.4])
    R = Rotation.from_rotvec(phi).as_matrix()
    u,v = np.array([.18,-.16,.35]),np.array([-.44,.32,-.18])
    new = st.copy()
    new[:,:9] = (R@st[:,:9].reshape(-1,3,3)).reshape(-1,9)
    for l,a in [(9,v),(12,u)]:
        p = st[:,l:l+3]
        new[:,l:l+3] = p.mean(0)+(p-p.mean(0))@R.T+a
    center = st[:,12:15].mean(0)+t*st[:,9:12].mean(0)+.5*t**2*np.array([0.,0.,-9.81])
    np.testing.assert_allclose(paths(d,k,new),center+(src-center)@R.T+u+t*v,atol=1.e-10,rtol=0)
    # Compare analytical gradient at nonzero rotation against independent
    # direct radio costs. This uses no measurements beyond the release.
    idx = (args[0]*100).round().astype(int)+200
    off = np.broadcast_to(center[idx],q.shape).copy()
    x = np.r_[u,v,phi]
    _,_,rhs = normal(x,9,off,q-off,*args)
    def loss(a):
        from align import SD
        t,b,c,diff,y,sigma = args
        tag = off+(q-off)@Rotation.from_rotvec(a[6:]).as_matrix().T+a[:3]+t[:,None,None]*a[3:6]
        h = norm(tag-b[:,None])
        if diff:
            h = norm(tag-c[:,None])-h
        return 2.*np.log1p(.25*((h-y[:,None])/sigma)**2).sum()/4+.5*norm(a/SD)**2
    num = np.array([(loss(x+e)-loss(x-e))/2.e-6 for e in np.eye(9)*1.e-6])
    np.testing.assert_allclose(num,-rhs,rtol=2.e-6,atol=5.e-6)
    before = [predict(st,w,q,args,m) for m in 'GADVW']
    d.imu[k:] += 1.8
    d.y[d.idx>k] -= 8.4
    st,w,q,args,_ = window(d,arm,j,100)
    after = [predict(st,w,q,args,m) for m in 'GADVW']
    np.testing.assert_array_equal(before,after)


def smooth(d,arm):
    # Independent augmented 36-dimensional covariance using Joseph updates.
    # Start at a real readout and index the branch kernel as if it were 0.6 s.
    st = getattr(d,arm)[0,2]
    R = st[:9].copy().reshape(3,3)
    x = st[9:24].copy()
    k = 100*d.t[2]-60
    part = slice(*np.searchsorted(d.idx,[k,k+140],side='right'))
    idx = d.idx[part]-k
    a,b,y = d.a[part],d.b[part],d.y[part]
    imu = d.imu[k:k+140]
    group = int(arm=='GG')
    tape = np.zeros((3,9))
    branch(R,x,P0,Q,imu,d.lever,idx,a,b,d.diff,y,d.sigma,group,
           False,False,False,decay=3,lag=tape)
    C = np.zeros((36,36))
    C[18:,18:] = P0
    z = np.zeros(18)
    I = np.eye(36)
    l = 0
    for k,obs in enumerate(imu,1):
        R,x,F = propagate(R,x,obs)
        B = I.copy()
        B[18:,18:] = F
        C = B@C@B.T
        C[18:,18:] += Q
        while l<len(idx) and idx[l]==k:
            pred,h = radio(R,x,d.lever,a[l],b[l],d.diff)
            h = np.r_[np.zeros(18),h]
            r = y[l]-pred
            V = d.sigma**2+.25*r*r
            K = C@h/(V+h@C@h)
            z += K[:18]*r
            R,x,L = retract(R,x,K[18:]*r,group)
            M = I-np.outer(K,h)
            B[18:,18:] = L
            C = B@(M@C@M.T+np.outer(K,K)*V)@B.T
            l += 1
        if k==40:
            C = np.tile(C[18:,18:],(2,2))
            z[:] = 0.
    np.testing.assert_allclose(z[:9],tape[1],rtol=1.e-8,atol=1.e-10)
    A,J = rotation(z[:3])
    p = st[12:15]
    np.testing.assert_allclose(p+J@z[6:9],A@p+J@(z[6:9]-np.cross(z[:3],p)),atol=1.e-11)
    assert norm((J-np.eye(3))@z[6:9])<=.5*norm(z[:3])*norm(z[6:9])+1.e-10


def archive():
    df = pd.read_csv(OUT/'panel.csv.gz')
    a = df.query('start==5 and case=="past1"')
    assert len(a)==7140 and len(a[['source','unit']].drop_duplicates())==129
    assert a.defect.max()<1.e-8 and (a.torque<=a.bound+1.e-8).all()
    assert (a.h<=a.allerr+1.e-9).all() and (a.allerr<=a.win+1.e-9).all()
    c = pd.read_csv(OUT/'counts.csv')
    assert (c.common+c.created-c.rescued==c.remaining).all()
    assert (c.ok<=c.move).all()
    v = pd.read_csv(OUT/'value.csv')
    assert (v.real<=v.ceiling+1.e-9).all()
    print('archive:',len(df),'rows, maximum gradient identity discrepancy',a.defect.max())


if __name__=='__main__':
    geometry()
    archive()
    if '--raw' in sys.argv:
        for i in [0,17,36,53,132]:
            for arm in ARMS:
                d = read(i)
                smooth(d,arm)
                action(d,arm)
            print(d.source,'kinematics, derivative, no lookahead, augmented Joseph OK',flush=True)
