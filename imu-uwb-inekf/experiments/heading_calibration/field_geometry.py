"""INSANE calibration. Only transitions 1 and 2 are admitted to the survey fit."""
from pathlib import Path
from scipy.optimize import least_squares
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Slerp
from frozen_panel import np,pd,Rotation,OUT

ROOT = Path("E:/datasets/insane")
TRAIN = ("transition_1","transition_2")
HELD = "transition_3"


def read(site,name):
    y = np.loadtxt(ROOT/site/(name+".csv"),delimiter=",",skiprows=1)
    assert (np.diff(y[:,0])>=0).all()
    return y


def reference(site):
    g = read(site,"ground_truth/transition_gt_in_moap")
    return g,Rotation.from_quat(g[:,[5,6,7,4]])


def delay(site):
    """Estimate reference minus logger time from a 30-sample rotation increment."""
    assert site in TRAIN
    g,r = reference(site)
    a = read(site,"px4_imu")
    w = uniform_filter1d(a[:,4:],size=45,axis=0)
    n = 30
    omega = (r[:-n].inv()*r[n:]).as_rotvec()/(g[n:,0]-g[:-n,0])[:,None]
    t = .5*(g[n:,0]+g[:-n,0])
    use = np.arange(500,len(t)-500,10)
    def discrepancy(dt):
        measured = np.column_stack([np.interp(t[use]-dt,a[:,0],x) for x in w.T])
        return np.median(np.linalg.norm(measured-omega[use],axis=1))
    return min(np.arange(-.4,.401,.005),key=discrepancy)


def pairs(site,dt):
    """Get raw ranges at reference-supported epochs, for fitting or post-run checks."""
    g,r = reference(site)
    uwb = read(site,"uwb_range")
    i,j = np.nonzero(uwb[:,4:]>0)
    t = uwb[i,0]+dt
    use = (t>=g[0,0])&(t<=g[-1,0])
    i,j,t = i[use],j[use],t[use]
    positions = np.column_stack([np.interp(t,g[:,0],x) for x in g[:,1:4].T])
    rot = Slerp(g[:,0],r)(t).as_matrix()
    return positions,rot,j,uwb[i,j+1]


def residual(x,p,r,j,y):
    anchors = x[:9].reshape(3,3)
    return np.linalg.norm(p+r@x[9:12]-anchors[j],axis=1)+x[12:15][j]-y


def fit(data,survey_only=True):
    """Robustly estimate three anchor coordinates, common lever arm and additive range biases."""
    p,r,j,y = tuple(np.concatenate(v) for v in zip(*data))
    start = np.zeros(15)
    for q in range(3):
        a = p[j==q]
        design = np.column_stack([2*a,np.ones(len(a))])
        start[q*3:q*3+3] = np.linalg.lstsq(design,(a*a).sum(1)-y[j==q]**2,rcond=None)[0][:3]
    if survey_only:
        # With sparse trajectories a free tag offset and three biases trade off against
        # the anchor coordinates. Fix them at zero for the held-out trial.
        def geometry(a):
            return residual(np.r_[a,np.zeros(6)],p,r,j,y)/.2
        return np.r_[least_squares(geometry,start[:9],loss="soft_l1").x,np.zeros(6)]
    def losses(x):
        return np.r_[residual(x,p,r,j,y)/.2,x[9:12]/.15,x[12:]/.2]
    bound = np.r_[np.full(9,np.inf),np.full(3,.35),np.full(3,.5)]
    return least_squares(losses,start,loss="soft_l1",bounds=(-bound,bound)).x


def calibrate():
    shifts = [delay(site) for site in TRAIN]
    dt = np.mean(shifts)
    data = [pairs(site,dt) for site in TRAIN]
    x = fit(data)
    rows = []
    for i,site in enumerate(TRAIN):
        for rule,pars in [("other",fit([data[1-i]])),("joint",x),
                          ("other_free",fit([data[1-i]],False))]:
            e = residual(pars,*data[i])
            rows.append(dict(site=site,mode=rule,clock=shifts[i],count=len(e),
                             median=np.median(abs(e)),p90=np.quantile(abs(e),.9)))
    df = pd.DataFrame(rows)
    print(df.round(4))
    print("calibration",dt,x.round(3))
    df.to_csv(OUT/"insane_survey.csv",index=False)
    np.savetxt(OUT/"insane_geometry.csv",np.r_[dt,x][None],delimiter=",",
               header="dt,x1,y1,z1,x2,y2,z2,x3,y3,z3,lx,ly,lz,b1,b2,b3",comments="")


if __name__=="__main__":
    calibrate()
