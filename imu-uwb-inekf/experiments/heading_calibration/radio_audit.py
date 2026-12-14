"""Post-run geometry diagnostic only. Never supply the reference-derived geometry to a filter."""
from field_trial import *
from scipy.ndimage import uniform_filter1d


def check(site):
    imu = read(site,"px4_imu")
    z = read(site,"uwb_range")
    if site==HELD:
        g,rot = reference(site)
        dt,*x = np.loadtxt(OUT/"insane_geometry.csv",delimiter=",",skiprows=1)
        pars = np.asarray(x)
    else:
        dt = 0.
        pars = np.loadtxt(OUT/"indoor_geometry.csv",delimiter=",")
        g = read(site,"mocap_vehicle_data")
        rot = Rotation.from_quat(g[:,[5,6,7,4]])
        z = z[z[:,0]>=imu[0,0]+60]
    use = (z[:,0]+dt>=g[0,0])&(z[:,0]+dt<=g[-1,0])
    all_rows = z[use]
    triple = all_rows[(all_rows[:,4:]>0).all(axis=1)]
    p = np.column_stack([np.interp(triple[:,0]+dt,g[:,0],u) for u in g[:,1:4].T])
    anchor = pars[:9].reshape(3,3)
    dx = p[:,None]-anchor[None]
    d = np.linalg.norm(dx,axis=2)
    H = dx/d[:,:,None]
    P = SD**2*np.linalg.inv(H.transpose(0,2,1)@H)
    noise = np.sqrt(P[:,0,0]+P[:,1,1])
    e = abs(triple[:,1:4]-d)
    rows = pd.DataFrame(dict(site=site,start=triple[:,0]-imu[0,0],mean_range=d.mean(1),
                             median_error=np.median(e,axis=1),horizontal=noise,
                             condition=np.linalg.cond(H)))
    print(site,len(triple),len(all_rows),np.percentile(noise,[10,50,90]).round(3),
          "median range error",np.median(e).round(3))
    # Check body-frame gyro vs independent orientation increments on the scoring clock.
    times = np.arange(max(imu[0,0]+(60 if site==INDOOR else 0),g[0,0]-dt),min(imu[-1,0],g[-1,0]-dt)-.25,.05)
    interp = Slerp(g[:,0],rot)
    rate = (interp(times+dt).inv()*interp(times+dt+.25)).as_rotvec()/.25
    omega = uniform_filter1d(imu[:,4:],size=49,axis=0)
    sensed = np.column_stack([np.interp(times+.125,imu[:,0],u) for u in omega.T])
    print("gyro increment correlations",np.diag(np.corrcoef(sensed.T,rate.T)[:3,3:]).round(3))
    return rows


if __name__=="__main__":
    pd.concat([check(s) for s in [HELD,INDOOR]]).to_csv(OUT/"radio_geometry.csv",index=False)
    frame = pd.read_csv(OUT/"field.csv")
    supported = frame[frame.coverage==1.]
    summary = supported.groupby(["site","method"]).agg(n=("joint","size"),joint=("joint","mean"),
        xy=("xy","median"),yaw=("yaw","median"),yaw_ok=("yaw_ok","mean"),xy_ok=("xy_ok","mean"),
        max_xy=("xy","max"),turn=("turn","median"))
    summary.to_csv(OUT/"supported_field.csv")
    print(summary.round(3))
