"""INSANE external transfer. Qualify three-anchor starts from radio alone at 1 s strides."""
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial.transform import Slerp
from field_geometry import read,reference,HELD,pairs,residual,fit
from frozen_panel import (np,pd,Rotation,OUT,prepare,pilot,local,combine,resolve,
                          observed,WORKERS,inherited,lock)
from calibrated_handoff import decision,transport,carry_pose,deployment,natural_probability
from streams_unified import setup

INDOOR = "indoor_3"
SD = .15


def indoor_cal(imu,z,gt):
    """Separate geometry. Use the first minute only and withhold the following minute."""
    idx = gt[:,0]<imu[0,0]+60.
    g = gt[idx]
    i,j = np.nonzero(z[:,4:]>0)
    use = (z[i,0]>g[0,0])&(z[i,0]<=g[-1,0])
    i,j = i[use],j[use]
    p = np.column_stack([np.interp(z[i,0],g[:,0],u) for u in g[:,1:4].T])
    return fit([(p,np.repeat(np.eye(3)[None],len(i),axis=0),j,z[i,j+1])])


def inputs(origin,imu,z,pars):
    t = np.arange(3000)/100.
    # Consume trailing samples once, holding the last IMU observation for an empty bin.
    edge = np.searchsorted(imu[:,0],origin+t,side="right")
    first = np.r_[edge[0]-1,edge[:-1]]
    first = np.minimum(first,edge-1)
    total = np.vstack([np.zeros(6),np.cumsum(imu[:,1:],axis=0)])
    u = (total[edge]-total[first])/(edge-first)[:,None]
    u[:,:3] /= 9.81
    u[:,3:] = np.degrees(u[:,3:])
    i,j = np.nonzero(z[:,4:]>0)
    times = z[i,0]-origin
    radio = np.column_stack([times,j,z[i,1+j]-pars[12+j]])
    radio = radio[(times>=0)&(times<30.)].copy()
    return t,u,radio,pars[:9].reshape(3,3).copy(),pars[9:12].copy()


def initialize(sensors):
    t,u,z,anchors,_ = sensors
    f = u[t<.2,:3].mean(0)
    R = Rotation.align_vectors([[0.,0.,1.]],[f/np.linalg.norm(f)])[0].as_matrix()
    seed = np.r_[anchors.mean(0)+[0.,0.,np.median(z[z[:,0]<=.6,2])],np.zeros(3)]
    return setup(sensors,(R,seed,np.zeros(6)))


def run_site(site):
    imu,z = read(site,"px4_imu"),read(site,"uwb_range")
    if site==HELD:
        dt,*values = np.loadtxt(OUT/"insane_geometry.csv",delimiter=",",skiprows=1)
        pars = np.asarray(values)
        start = 0
    else:
        gt = read(site,"mocap_vehicle_data")
        dt,pars,start = 0.,indoor_cal(imu,z,gt),60
        np.savetxt(OUT/"indoor_geometry.csv",pars[None],delimiter=",")
    coef = deployment()
    intercept = pd.read_csv(OUT/"intercept.csv").set_index("family").loc["External","offset"]
    duration = int(np.floor(imu[-1,0]-imu[0,0]))
    starts,avail = [],[]
    for s in range(start,duration-29):
        elapsed = z[:,0]-imu[0,0]-s
        use = (elapsed>=0)&(elapsed<=.6)
        count = int(np.sum(z[use,4:].sum(0)>0))
        slot = (elapsed>=0)&(elapsed<30)
        avail.append(dict(site=site,start=s,fixed=s%30==0,anchors=count,
                          packets=sum(slot),triples=sum(slot&(z[:,4:].sum(1)==3))))
        if count==3:
            starts.append(s)

    def cold(s):
        sensor = inputs(imu[0,0]+s,imu,z,pars)
        state,scale,_ = prepare(sensor,initialize(sensor))
        wide = pilot(sensor,state,SD,scale)
        return s,(sensor,state,scale,wide)
    with ThreadPoolExecutor(WORKERS) as pool:
        banks = dict(pool.map(cold,starts))

    def estimate(s):
        sensor,state,scale,wide = banks[s]
        out = {"Four":combine(wide,"soft")}
        signal = {}
        previous = [j for j in starts if 7<=s-j<=30]
        if previous:
            # Fixed rule maximizes separation without extrapolating over a data gap.
            prev = previous[0]
            old = banks[prev][3]
            cue = carry_pose(combine(old,"soft"),s-prev,sensor,state)
            spread = np.degrees(inherited(old,s-prev))
            narrow = local(sensor,state,SD,scale,cue)
            bank = np.concatenate((narrow[None],wide))
            out["Old"],original = resolve(bank,spread)
            out["Pooled"],info = decision(bank,spread,cue,transport(sensor,state,wide),coef)
            j = np.searchsorted(wide[0,:,0],10.+1.e-8)-1
            signal = dict(cue=cue,spread=spread,old=original["mass"][j],support=info["support"][j],
                          mass=info["mass"][j],natural=natural_probability(info["features"][j],coef,intercept))
            out["Narrow"] = narrow
        return s,out,signal
    with ThreadPoolExecutor(WORKERS) as pool:
        published = list(pool.map(estimate,starts))
    # The withheld reference is first used here, after the final pose has been produced.
    if site==HELD:
        gt,rot = reference(site)
        e = residual(pars,*pairs(site,dt))
        print("held range median/p90",np.quantile(abs(e),[.5,.9]))
        pd.DataFrame(dict(error=e)).to_csv(OUT/"held_residuals.csv",index=False)
    else:
        rot = Rotation.from_quat(gt[:,[5,6,7,4]])
    interp = Slerp(gt[:,0],rot)
    rows = []
    for s,paths,signal in published:
        t = np.arange(13,600)/20.
        at = imu[0,0]+s+t+dt
        valid = (at>=gt[0,0])&(at<=gt[-1,0])
        q = interp(at.clip(gt[0,0],gt[-1,0])).as_euler("ZYX")[:,0]
        truth = np.column_stack([t,np.interp(at,gt[:,0],gt[:,1]),np.interp(at,gt[:,0],gt[:,2]),q])
        truth[~valid,1:] = np.nan
        if signal and valid.all():
            yaw = interp(imu[0,0]+s+.60+dt).as_euler("ZYX",degrees=True)[0]
            signal["error"] = abs((signal["cue"]-yaw+180.)%360.-180.)
        for method,path in paths.items():
            score = observed(path,truth) if valid[t>=5].any() else dict(joint=0.)
            rows.append(dict(site=site,start=s,method=method,coverage=valid[t>=5].mean(),**signal,
                             turn=np.degrees(np.ptp(np.unwrap(q[valid]))) if valid.any() else np.nan,**score))
    results = pd.DataFrame(rows)
    print(site,len(avail),len(starts),flush=True)
    print(results.groupby("method").agg({"joint":["size","mean","max"],"xy":"median","yaw":"median",
                                       "coverage":"mean","turn":"median"}).round(4))
    return pd.DataFrame(avail),results


if __name__=="__main__":
    lock()
    tables = [run_site(s) for s in [HELD,INDOOR]]
    for i,name in enumerate(["access","field"]):
        pd.concat([t[i] for t in tables]).to_csv(OUT/(name+".csv"),index=False)
