"""Independent finite-set, motion, projection, archive and causal replay checks."""
import sys
import itertools
from scipy.optimize import minimize
from audit import np,pd,OUT,load,files,trajectory,estimate,sample,profiles,TIMES
from analyze import data
from geometry import balls,ambiguity,curve
from common import projectors,contrast,design
from transport import run


def enclosing(x):
    """Convex epigraph solver. Independent of pair/triple formulas."""
    if len(x)==1:
        return 0.
    if len(x)==2:
        return np.linalg.norm(x[0]-x[1])/2
    def con(z):
        return z[-1]-np.sum((z[:-1]-x)**2,axis=1)
    start = np.r_[x.mean(0),np.ptp(x,axis=0)@np.ptp(x,axis=0)+1.]
    fit = minimize(lambda z:z[-1],start,method='SLSQP',constraints={'type':'ineq','fun':con},
                   options={'ftol':1.e-11,'maxiter':300})
    assert con(fit.x).min()>-1.e-7
    return np.sqrt(fit.x[-1])


def algebra():
    rng = np.random.default_rng(12152026)
    errors = []
    for j in range(10):
        k = 4+j%2
        p = rng.normal(size=(k,2))
        m = rng.normal(size=(k,6))
        rp,rm = [balls(np.linalg.norm(x[:,None]-x[None,:],axis=2)) for x in (p,m)]
        cases = []
        for size in range(2,k+1):
            for idx in itertools.combinations(range(k),size):
                cases.append((enclosing(p[list(idx)]),enclosing(m[list(idx)])))
        for eta in [.3,.75,1.2,1.55,2.0,2.5,5.]:
            brute = max([z for z,b in cases if b<=eta]+[0.])
            errors.append(abs(ambiguity(rp,rm,eta)-brute))
    # Sharp Jung limit from three equidistant points with identical signatures.
    d = np.ones((3,3))-np.eye(3)
    r = balls(d)
    assert abs(r.max()-1./np.sqrt(3.))<1.e-13
    assert abs(curve(r,np.zeros_like(r),3)[1]-2./np.sqrt(3.))<1.e-13
    assert max(errors)<1.e-6
    print('exhaustive vs support, max m',max(errors))


def archive():
    x,p = data()
    assert len(x)==132*12*2*2*3 and x.name.nunique()==132
    assert x.unit.nunique()==118
    for v in p.values():
        assert np.isfinite(v).all()
    assert (np.diff(p['D'],axis=1)<1.e-7).all() and p['dof'].min()>0
    assert np.max(abs(x.miss-p['xy'].min(1)))<1.e-9
    for mode in range(3):
        r = balls(p['sep'])
        a = balls(p['D'][:,mode])
        assert np.max(curve(r,a,6)[1])<=2/np.sqrt(3)+1.e-8
    dense = pd.read_csv(OUT/'density.csv').query('count==4')
    base = x[(x.direction=='back')&(x.H==2)]
    ref = base.merge(dense,on=['name','arm','t'],validate='one_to_one')
    assert len(ref)==len(base)
    np.testing.assert_allclose(ref.best_xy,ref.err,atol=1.e-8)
    prev = pd.read_csv(OUT.parents[1]/'motion_transfer/evidence/startup.csv')
    prior = prev[(prev['mode']=='bank')&prev.arm.isin(['EE','GG'])]
    fresh = pd.read_csv(OUT/'continuous.csv')
    joined = prior.merge(fresh,on=['name','arm'],validate='one_to_one')
    assert len(joined)==192
    np.testing.assert_allclose(joined.J_x,joined.J_y,atol=1.e-8)
    np.testing.assert_allclose(joined.xy_x,joined.xy_y,atol=1.e-8)
    controls = pd.read_csv(OUT/'controls.csv')
    for method,ref in [('base',fresh),('decay',pd.read_csv(OUT/'decay.csv'))]:
        use = controls[(controls.source!='AAU')&(controls.method==method)]
        both = use.merge(ref,on=['arm','name'],validate='one_to_one')
        assert len(both)==132
        for col in ['xy','J']:
            np.testing.assert_allclose(both[col+'_x'],both[col+'_y'],atol=1.e-9)
    extra = controls[controls.source=='AAU']
    assert len(extra)==11*6*2*2 and extra.n.min()>0
    print('paired archive and historical metrics OK',len(x),len(joined),'AAU min support',extra.n.min())


def verify(job):
    d = load(job)
    paths,snaps = estimate(d,'GG')
    original = run(d,'GG',check=False)[0]
    np.testing.assert_array_equal(paths,original)
    from controls import cases
    from tails import process
    def compare(items,source):
        saved = pd.read_csv(OUT/source)
        saved = saved[saved.name==d.name].reset_index(drop=True)
        actual = pd.DataFrame(items)
        pd.testing.assert_frame_equal(saved,actual,check_dtype=False,rtol=1.e-8,atol=1.e-9)
    compare(cases(job),'controls.csv')
    extra,detail = process(job)
    compare(extra,'tails.csv')
    if detail:
        compare(detail,'extreme_packet.csv')
    t = 7
    i = t*100-60
    j = i-200
    segment = d.imu[j:i]
    start = np.ascontiguousarray(snaps[:,t-2])
    tag,end = trajectory(start,segment,d.lever,False)
    from replay import propagate
    final = start.copy()
    for r in final:
        R,x = r[:9].copy().reshape(3,3),r[9:24].copy()
        for u in segment:
            R,x,_ = propagate(R,x,u)
        r[:9],r[9:24] = R.ravel(),x
    back,first = trajectory(final,segment,d.lever,True)
    np.testing.assert_allclose(back,tag,atol=1.e-10)
    np.testing.assert_allclose(first,start[:,12:15],atol=1.e-10)
    a,b = np.searchsorted(d.idx,[j,i],side='right')
    s = slice(a,b)
    _,D,cost,dof = sample(d,snaps,t,2,False)
    q = tag[d.idx[s]-j]
    dist = np.linalg.norm(q-d.a[s,None],axis=-1)
    if d.diff:
        dist = np.linalg.norm(q-d.b[s,None],axis=-1)-dist
    _,link = np.unique(d.link[s],return_inverse=True)
    B = np.eye(link.max()+1)[link]
    C = np.c_[B,B*((d.idx[s]-j)*.01)[:,None]]
    for m,A in enumerate([np.zeros((len(link),0)),B,C]):
        y = (dist-d.y[s,None])/d.sigma
        residual = y-A@np.linalg.lstsq(A,y,rcond=1.e-10)[0]
        np.testing.assert_allclose(np.linalg.norm(residual,axis=0),cost[m],atol=1.e-8)
        diff = residual[:,:,None]-residual[:,None,:]
        np.testing.assert_allclose(np.linalg.norm(diff,axis=0),D[m],atol=1.e-8)
    v = np.array([.16,.12,0.])
    def h(x):
        da = np.linalg.norm(x-d.a[s],axis=1)
        return np.linalg.norm(x-d.b[s],axis=1)-da if d.diff else da
    delta = h(q[:,0]+v)-h(q[:,0]-v)
    np.testing.assert_allclose(delta,contrast(q[:,0],d.a[s],d.b[s],d.diff,v),atol=1.e-12)
    # Deliberately perturb *later* samples and remove scoring poses only in this noninterference test.
    d.y = d.y.copy()
    d.y[d.idx>i] += .3
    d.imu[i:,0] += .25
    d.q[:] = np.nan
    _,test = estimate(d,'GG')
    np.testing.assert_array_equal(test[:,:t+1],snaps[:,:t+1])
    print('round-trip, projection, no lookahead',d.name)


if __name__=='__main__':
    algebra()
    archive()
    if '--raw' in sys.argv:
        from controls import aau
        decoded,cached = aau(2,force=True),aau(2)
        for key in ['imu','a','y','idx','q']:
            np.testing.assert_allclose(getattr(decoded,key),getattr(cached,key),atol=1.e-10)
        print('AAU seq2 ROS bag decode OK')
        for job in files():
            if job[0].stem in ('UTIAS_auto_2','Myhal_1-3_Dogman','loop-2d_s3','const1-trial5-tdoa3'):
                verify(job)
