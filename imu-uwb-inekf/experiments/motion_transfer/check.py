"""Deterministic algebra checks plus an archive audit and raw-file spot replays."""
from inputs import OUT, np, pd, names, prepare
from transport import orbit, invariant_shift, project, propagate, retract, radio, run, P0
from evaluate import evaluate
from scipy.spatial.transform import Rotation
import sys


def algebra():
    rng = np.random.default_rng(1215)
    worst = np.zeros(6)
    for i in range(100):
        R = Rotation.random(random_state=rng).as_matrix()
        x = np.r_[rng.normal(size=12),np.zeros(3)]
        a,b,c,l = rng.normal(size=(4,3))
        u = rng.normal(size=6)
        t = rng.uniform(0,20.)
        _,xp,F = propagate(R,x,u)
        n = orbit(x,c,t)
        # The empty virtual-bias dimensions have no contribution.
        residual = F@n-orbit(xp,c,t+.01)
        inc = np.r_[rng.normal(0,.2,15),np.zeros(3)]
        _,w,_ = retract(R,x,inc,i%2)
        delta = invariant_shift(w-x)@n-orbit(w,c,t)
        _,h = radio(R,x,l,a,b,False)
        null = h@orbit(x,a,0.)[:,0]
        yaw = Rotation.from_rotvec([0.,0.,rng.uniform(-np.pi,np.pi)]).as_matrix()
        center = a+t*b
        alt = x.copy()
        alt[3:6] = center+yaw@(x[3:6]-center)
        alt[:3] = b+yaw@(x[:3]-b)
        _,other,_ = propagate(yaw@R,alt,u)
        pivot = center+.01*b
        finite = other[3:6]-pivot-yaw@(xp[3:6]-pivot)
        P = P0.copy()
        z = rng.normal(size=(15,15))
        P[:15,:15] = z@z.T+.1*np.eye(15)
        N = n[:15].copy()
        B = rng.normal(size=(7,7))
        A = np.linalg.inv(np.linalg.cholesky(B@B.T+np.eye(7)))
        D = A@N.T@np.linalg.solve(P[:15,:15],N)@A.T
        old = P[:15,:15].copy()
        rank,_ = project(P,N,A,D)
        cap = A@N.T@np.linalg.solve(P[:15,:15],N)@A.T
        eig = np.linalg.eigvalsh(cap)-np.minimum(1.,np.linalg.eigvalsh(D))
        # Independent 15-dimensional covariance-whitened formula.
        root = np.linalg.cholesky(old)
        U = np.linalg.solve(root,N@A.T)
        lam,V = np.linalg.eigh(U@U.T)
        target = root@(V*np.maximum(1.,lam))@V.T@root.T
        assert rank==np.sum(lam>1.+1.e-10)
        errs = [np.max(abs(r)) for r in (residual,delta,null,finite,eig,P[:15,:15]-target)]
        worst = np.maximum(worst,errs)
    assert worst.max()<1.e-8
    print('max absolute residuals',worst)


def archive():
    def read(s):
        return pd.read_csv(OUT/(s+'.csv'))
    s,a,p,m,g,r = map(read,['startup','audit','packets','matched','gaps','recovery'])
    assert s.name.nunique()==96 and len(s)==96*6*2 and s.valid.min()>=475
    assert len(a)==96*6*4 and a[a.arm.isin(['GN','EN','GP','EP'])].peak.max()<1.000001
    assert a.query('arm=="EP"')['rank'].max()==1
    assert len(g)==4*40 and len(r)==4*38 and g.reference.sum()==4*35
    assert p.t.nunique()==161 and len(p)==161*4*4 and len(m)==161*4*2
    assert m.identity_error.max()<1.e-7
    z = p[p.t.between(133.75,147.26)]
    assert len(z)==48*16 and z.null.abs().max()<1.e-12
    assert z[z.arm.isin(['GN','EN'])].delta.abs().max()<1.e-10
    assert p[p.arm=='GN'].delta.abs().max()<1.e-9
    assert read('tails').unit_test.max()<1.e-10
    print('archive OK, sign identity, max',m.identity_error.max())


def raw_check():
    for f in names():
        if f.stem not in ('transition_3','loop-2d_s3','const1-trial1-tdoa2'):
            continue
        actual = evaluate(f,('EE','GG') if f.stem=='transition_3' else ('GG','EP','GP'))
        for key in ['gaps','startup','audit']:
            new = pd.DataFrame([v for k,v in actual if k==key])
            if len(new):
                saved = pd.read_csv(OUT/(key+'.csv'))
                selected = saved[(saved.name==f.stem)&saved.arm.isin(new.arm)]
                pd.testing.assert_frame_equal(new,selected.reset_index(drop=True),check_dtype=False,
                                              rtol=1.e-7,atol=1.e-8)
        # Changing the reference has no effect on sensor inputs or output.
        d = prepare(f)
        a = run(d,'GG',(0,),False)[-1]
        d.q[:] = np.nan
        b = run(d,'GG',(0,),False)[-1]
        np.testing.assert_array_equal(a,b)
        print('raw OK',f.stem)


if __name__=='__main__':
    algebra()
    archive()
    if '--raw' in sys.argv:
        raw_check()
