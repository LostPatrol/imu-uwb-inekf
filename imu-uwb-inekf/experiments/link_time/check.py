"""Algebra checks and equivalence tests on real recordings. No synthetic navigation case."""
from dataflow import ARMS, OUT, Q, P0, np, pd, read, truth, njit, radio, retract, propagate, perf_counter
from network import replay, track, arguments, initial, design, identifiers, forecast, update
from cycles import separate
from scipy.spatial.transform import Rotation
from copy import deepcopy


def algebra():
    rng = np.random.default_rng(20261215)
    A = np.eye(5)[[1,2,3,4,0,4]]-np.eye(5)[[0,1,2,3,4,0]]
    g = np.tile(np.arange(len(A)),8)
    y = rng.normal(size=(len(g),6))
    w = rng.uniform(.1,1.,size=len(g))
    for weights in [w,np.ones(len(g))]:
        W = np.sqrt(weights[:,None])
        within,cycle,rank = separate(g,A,y,weights)
        assert rank==2
        Z = W*A[g]
        res = W*y-Z@np.linalg.lstsq(Z,W*y,rcond=1.e-10)[0]
        np.testing.assert_allclose(res.T@res,within.T@within+cycle.T@cycle,atol=1.e-10)
    # Identical temporal distributions per edge, arbitrary potential functions.
    data = np.vstack([A@f for f in rng.normal(size=(8,5,6))])
    _,c,_ = separate(g,A,data,np.ones(len(g)))
    assert abs(c).max()<1.e-12
    history = np.zeros((10,2))
    for x in rng.normal(size=100):
        history *= .93
        update(history,1,2,6,x*x)
        update(history,1,3,7,2.*x*x)
        pred = lambda m: forecast(history,1,2,6,m)
        assert abs(pred(2)-pred(6)-pred(7))<1.e-12
    print('weighted Gram, synchronized zero and score identities OK')


def dense(d,arm):
    # Dense physical+node augmented Joseph update, first 100 packets.
    Z = design(d,'node')
    n = len(d.nodes)
    I = np.eye(18+n)
    P = I.copy()
    P[:18,:18] = P0
    tau2 = d.sigma**2*.25
    P[18:,18:] *= tau2
    b = np.zeros(n)
    R,x = initial(d,0)
    group = int(arm=='GG')
    trace = np.empty((len(d.y),4))
    track(R,x,P0,Q,group,*arguments(d,'G'),trace)
    t = 0
    for j in range(100):
        while t<d.idx[j]:
            R,x,F = propagate(R,x,d.imu[t])
            decay = np.exp(-.01)
            B = I.copy()
            B[:18,:18] = F
            B[18:,18:] *= decay
            P = B@P@B.T
            P[:18,:18] += Q
            P[18:,18:] += tau2*(1-decay**2)*np.eye(n)
            b *= decay
            t += 1
        value,h = radio(R,x,d.lever,d.nodes[d.a[j]],d.nodes[d.b[j]],d.diff)
        row = np.r_[h,Z[j]]
        err = d.y[j]-value-Z[j]@b
        var = row@P@row+d.sigma**2*.75
        np.testing.assert_allclose([value,Z[j]@b,var,err],trace[j],atol=2.e-9)
        noise = d.sigma**2*.75+err**2*.25
        K = P@row/(row@P@row+noise)
        R,x,L = retract(R,x,K[:18]*err,group)
        b += K[18:]*err
        B = I.copy()
        B[:18,:18] = L
        M = I-np.outer(K,row)
        P = B@(M@P@M.T+noise*np.outer(K,K))@B.T


def check_raw(i):
    d = read(i)
    from bank import read as old
    s = old(i)
    for arm in ARMS:
        dense(d,arm)
        for method in ['B','G','R','X','H','S','match']:
            z = replay(d,method,arm)
            from network import get
            np.testing.assert_allclose(z,getattr(get(i,d,method),arm),atol=1.e-10)
            if method=='B':
                np.testing.assert_allclose(z[:,::20,:3],getattr(s,arm)[:,:,12:15],atol=1.e-10)
                np.testing.assert_allclose(z[:,::20,4],getattr(s,arm)[:,:,25],atol=1.e-9)
        group = int(arm=='GG')
        for method in ['R','X','G']:
            before = track(*initial(d,0),P0,Q,group,*arguments(d,method))
            mod = deepcopy(d)
            mod.y[d.idx>940] += 4.
            mod.imu[940:,:3] += .4
            now = track(*initial(mod,0),P0,Q,group,*arguments(mod,method))
            np.testing.assert_array_equal(now[:101],before[:101])
            # Re-express the same trajectory in a different world frame.
            A = Rotation.from_rotvec([0.,0.,1.134]).as_matrix()
            b = np.array([4.,-2.,.3])
            mod = deepcopy(d)
            mod.nodes = mod.nodes@A.T+b
            mod.tilt = A@mod.tilt
            mod.tag = A@mod.tag+b
            now = track(*initial(mod,0),P0,Q,group,*arguments(mod,method))
            np.testing.assert_allclose(now[:,:3],before[:,:3]@A.T+b,atol=1.e-7,rtol=1.e-7)
            if d.diff:
                mod = deepcopy(d)
                mod.a,mod.b,mod.y = d.b,d.a,-d.y
                rev = track(*initial(mod,0),P0,Q,group,*arguments(mod,method))
                np.testing.assert_allclose(rev,before,atol=1.e-9)
    print(d.name,'dense, archive, no lookahead, coordinate and sign OK',flush=True)


def archive():
    c = pd.read_csv(OUT/'counts.csv')
    assert np.all(c.baseBad-c.rescue+c.create==c.bad)
    assert np.all(c.hit0<=c.move0)
    assert np.all(c.improved<=c.move)
    assert c.query('start==5 and hz==20').n.eq(71407).all()
    for arm,number in [('GG',179),('EE',173)]:
        assert c.query('start==5 and hz==1 and arm==@arm').baseBad.eq(number).all()
    frame = pd.read_csv(OUT/'cycles.csv.gz')
    for p in ('plain','rob'):
        np.testing.assert_allclose(frame[p+'node'],frame[p+'link']+frame[p+'extra'],atol=1.e-8)
        assert (frame[p+'extra']<=frame[p+'Bound']+1.e-8).all()
    print(len(frame),'geometry windows and both output rates OK')


def timing():
    rows = []
    for i in [0,17,36,53,54,132]:
        d = read(i)
        for method in ['B','R','X','G']:
            replay(d,method,'GG')
            times = []
            for j in range(3):
                start = perf_counter()
                replay(d,method,'GG')
                times.append(perf_counter()-start)
            rows.append(dict(name=d.name,method=method,packets=len(d.y),seconds=len(d.imu)/100.,
                             median=np.median(times),fraction=np.median(times)*100/len(d.imu)))
    pd.DataFrame(rows).to_csv(OUT/'timing.csv',index=False,float_format='%.9g')


if __name__=='__main__':
    import sys
    algebra()
    archive()
    if '--raw' in sys.argv:
        for i in [0,17,36,53,54,132]:
            check_raw(i)
        timing()
