"""Exact identity for the difference of attitude gradients at a common origin."""
from bank import ARMS, CACHE, np, pd, read, run
from align import normal, window
from score import norm


def vector(q,a):
    d = q-a[:,None]
    size = norm(d).clip(min=1.e-10)
    return size,d/size[:,:,None]


def gradients(st,q,args):
    t,a,b,diff,y,sigma = args
    tau = t[:,None,None]
    p,v = st[:,12:15],st[:,9:12]
    offset = p+tau*v+.5*tau**2*np.array([0.,0.,-9.81])
    center = offset.mean(1,keepdims=True)
    z = offset-center
    h,L = vector(q,a)
    if diff:
        m,M = vector(q,b)
        h,L = m-h,M-L
    err = h-y[:,None]
    g = (err/(sigma**2+err**2/4.))[:,:,None]*L
    dg = g-g.mean(1,keepdims=True)
    per = np.cross(z,dg).mean(1)
    bd = np.sqrt(np.mean(norm(z)**2,1)*np.mean(norm(dg)**2,1))
    assert (norm(per)<=bd+1.e-10).all()
    # Independent calculation through the solver's full normal equations.
    fields = []
    for pivot in [offset, np.ascontiguousarray(np.broadcast_to(center,q.shape))]:
        _,H,r = normal(np.zeros(9),9,pivot,q-pivot,*args)
        fields.append((H,r))
    (Ha,ra),(Hg,rg) = fields
    np.testing.assert_allclose(ra[:6],rg[:6],atol=2.e-8)
    np.testing.assert_allclose(Ha[:6,:6],Hg[:6,:6],atol=2.e-8)
    discrepancy = norm(ra[6:]-rg[6:]-per.sum(0))
    assert discrepancy<1.e-7
    ga = np.linalg.solve(Ha,ra)[:2]-np.linalg.solve(Hg,rg)[:2]
    return dict(zrms=np.sqrt(np.mean(norm(z)**2)),qrms=np.sqrt(np.mean(norm(q-q.mean(1,keepdims=True))**2)),
                torque=norm(per.sum(0)),bound=bd.sum(),defect=discrepancy,first=norm(ga))


def calc(i):
    d = read(i)
    v = read(i,'ref').valid
    rows = []
    for arm in ARMS:
        for j in np.flatnonzero(v):
            st,w,q,args,part = window(d,arm,j,100)
            assert len(q)>0
            rows.append(dict(gradients(st,q,args),arm=arm,name=d.name,t=d.t[j]))
    return rows


if __name__=='__main__':
    data = pd.DataFrame([r for seq in run(calc,2) for r in seq])
    vals = pd.read_pickle(CACHE/'scored.pkl').query('length==100').reset_index(drop=True)
    assert vals[['name','arm','t']].equals(data[['name','arm','t']])
    print('identity error',data.defect.max())
    data.to_pickle(CACHE/'coupling.pkl')
