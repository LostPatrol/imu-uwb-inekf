"""Post-protocol test. A separating half-space for the entire horizontal bank plus a disk."""
import warnings
from scipy.optimize import linprog,OptimizeWarning
from stream import ARMS,CACHE,OUT,np,pd,read,samples,run,gap,norm,perf_counter
from finite import preintegrate,G
from trial import LIMIT

RADIUS = .2


def planes(d,k,state,scale,details=False):
    # A trajectory passing through the proposed seed must remain feasible.
    part = slice(*np.searchsorted(d.idx,[k-200,k],side='right'))
    index = d.idx[part]-k
    tau = index*.01
    z = preintegrate(d.imu[k-200:k],d.lever)[200+index]
    g = .5*tau[:,None]**2*G
    R = state[:9].reshape(3,3)
    tag = state[12:15]+tau[:,None]*state[9:12]+g+z@R.T
    a,b = d.nodes[d.a[part]],d.nodes[d.b[part]]
    y = d.y[part]
    if d.diff:
        # Orient the difference as far minus near. Only a positive lower limit
        # yields this convex side of the two-sheeted hyperboloid.
        a,b = np.where(y[:,None]<0,b,a),np.where(y[:,None]<0,a,b)
        y = np.abs(y)
    ra = norm(tag-a)
    pred = norm(tag-b)-ra if d.diff else ra
    tol = np.maximum(scale*d.sigma,np.abs(y-pred))
    direction = (tag-a)/np.maximum(ra[:,None],1.e-14)
    if d.diff:
        c = y-tol
        A = b-a+c[:,None]*direction
        rhs = .5*((b*b-a*a).sum(1)-c*c)+c*(direction*a).sum(1)
        valid = (c>0.)&(norm(A)>1.e-9)
    else:
        A = direction
        rhs = y+tol+(A*a).sum(1)
        valid = ra>1.e-9
    n = A[valid]/norm(A[valid])[:,None]
    upper = rhs[valid]/norm(A[valid])
    slack = upper-(n*tag[valid]).sum(1)
    assert np.all(slack>-1.e-8)
    stats = n,upper-(n*g[valid]).sum(1),tau[valid],z[valid]
    if details:
        return stats,d.pair[part][valid],index[valid],part,tol
    return stats


def lower_rotation(A):
    U,s,V = np.linalg.svd(A)
    return -U@np.diag([1.,1.,-np.sign(np.linalg.det(U@V))])@V


def exclude(hull,state,stats,joint=True,radius=RADIUS,iters=40):
    n,b,tau,z = stats
    if not len(n):
        return -1.,0.,0,0.
    M = np.c_[np.ones(len(n)),n[:,2],tau[:,None]*n]
    eq = np.vstack([M,np.zeros(5)]).T
    obj = np.r_[np.zeros(len(n)),-1.]
    # Reduce coordinates to a local origin for conditioning.
    center = hull.mean(0)
    hull = hull-center
    b = b-n[:,:2]@center
    xy = state[12:14]-center
    r = gap(hull,xy)
    p = xy-r+radius*r/max(norm(r),1.e-12)
    R = state[:9].reshape(3,3)
    cuts = []
    best = -np.inf
    denom = 0.
    err = 0.
    independent = -norm(z)
    for step in range(1,iters+1):
        shift = (n*(z@R.T)).sum(1) if joint else independent
        cuts.append(np.r_[b-n[:,:2]@p-shift,1.])
        sol = linprog(obj,A_ub=np.asarray(cuts),b_ub=np.zeros(step),A_eq=eq,
                      b_eq=[1.,0.,0.,0.,0.],bounds=[(0.,None)]*len(n)+[(None,None)],
                      method='highs',options={'threads':1,'primal_feasibility_tolerance':1.e-9})
        if not sol.success:
            return (-1. if best==-np.inf else best),denom,-sol.status,err
        w = np.maximum(0.,sol.x[:-1])
        err = max(err,np.max(np.abs(w@M-[1.,0.,0.,0.,0.])))
        g = w@n[:,:2]
        p = hull[np.argmin(hull@g)]-radius*g/max(norm(g),1.e-15)
        if joint:
            R = lower_rotation((w[:,None]*n).T@z)
            shift = (n*(z@R.T)).sum(1)
        lb = np.min(hull@g)-radius*norm(g)+w@(shift-b)
        if lb>best:
            best,denom = lb,norm(g)
        if best>1.e-7 or sol.x[-1]<=1.e-7 or sol.x[-1]-best<1.e-8:
            break
    if err>1.e-7:
        raise ValueError(err)
    return best,denom,step,err


def audit(i):
    d,banks,tr = read(i),read(i,'bank'),read(i,'trial')
    rows = []
    for arm in ARMS:
        b = getattr(banks,arm)
        for j,t in enumerate(samples(d)):
            k = t*100-60
            hull = np.ascontiguousarray(b[:,k//5,12:14])
            state = getattr(tr,arm+'_finite')[j,10]
            if not np.isfinite(state[0]) or norm(gap(hull,state[12:14]))<=RADIUS:
                continue
            for scale in [2.,1.,3.]:
                begin = perf_counter()
                stats = planes(d,k,state,scale)
                lb,g,steps,err = exclude(hull,state,stats)
                dt = perf_counter()-begin
                # A witness with unrelated attitude at every time is also valid
                # with shared attitude. Test this control whenever the latter fires.
                loose = exclude(hull,state,stats,False)[0] if lb>1.e-7 else np.nan
                rows.append(dict(record=i,t=t,arm=arm,scale=scale,margin=lb,slope=g,
                                 steps=steps,eqerr=err,independent=loose,seconds=dt))
    return pd.DataFrame(rows)


if __name__=='__main__':
    warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options.*')
    rows = pd.concat(run(audit,workers=3),ignore_index=True)
    rows.to_csv(OUT/'exclusion.csv',float_format='%.12g',index=False)
