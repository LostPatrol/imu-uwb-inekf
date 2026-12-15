"""Additional sufficient tests on positive witnesses. Reference data enter only after the tests."""
import warnings
from scipy.optimize import OptimizeWarning
from stream import np,pd,read,OUT,norm,gap,P0
from exclude import exclude,planes
from finite import G


def budget(imu,lever,ba,bg):
    # Deterministic norm limits on the specific force and angular rate mismatch
    # on every 10 ms interval, not componentwise standard deviations.
    h = .01
    t = np.arange(1,len(imu)+1)*h
    acceleration = ba+norm(imu[::-1,:3])*np.minimum(2.,(t-.5*h)*bg)
    v = np.cumsum(acceleration)*h
    p = np.cumsum(v-.5*h*acceleration)*h
    return np.r_[0.,p+norm(lever)*np.minimum(2.,t*bg)]


def stress(row):
    i,t,arm = row.record,row.t,row.arm
    d,tr,banks = read(i),read(i,'trial'),read(i,'bank')
    k = t*100-60
    hull = np.ascontiguousarray(getattr(banks,arm)[:,k//5,12:14])
    state = getattr(tr,arm+'_finite')[t-5,10]
    stats,edge,idx,part,tol = planes(d,k,state,row.scale,True)
    n,b,tau,z = stats
    guard = budget(d.imu[k-200:k],d.lever,np.sqrt(P0[12,12]),np.sqrt(P0[9,9]))[-idx]
    conservative = exclude(hull,state,(n,b+guard,tau,z))[0]
    margins = []
    for link in np.unique(edge):
        subset = tuple(x[edge!=link] for x in stats)
        margins.append(exclude(hull,state,subset)[0])
    # Audit the conditional premise at the true position and attitude.
    ref = read(i,'ref')
    c = k//5
    v = (ref.p[c+2]-ref.p[c-2])/.2
    tag = ref.p[c]+tau[:,None]*v+.5*tau[:,None]**2*G+z@ref.R[c].T
    violation = (n*(tag-.5*tau[:,None]**2*G)).sum(1)-b
    h = norm(gap(hull,ref.p[c,:2]))
    return dict(record=i,t=t,arm=arm,scale=row.scale,imu=conservative,leave=min(margins),
                joint=row.margin,independent=row.independent,edges=len(margins),
                essential=sum(m<=1.e-7 for m in margins),h=h,
                required=.2+row.margin/row.slope,ref_violation=max(violation),
                nviol=(violation>1.e-7).sum(),constraints=len(n),inflated=(tol>row.scale*d.sigma).mean())


if __name__=='__main__':
    warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options.*')
    data = pd.read_csv(OUT/'exclusion.csv')
    out = pd.DataFrame([stress(r) for r in data.query('margin>1.e-7').itertuples()])
    out.to_csv(OUT/'stress.csv',index=False,float_format='%.12g')
