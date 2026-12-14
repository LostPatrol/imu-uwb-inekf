"""Privileged diagnostic only. Never used for fitting, timing adjustment, or reported test scores."""
from field_trial import (read, reference, Rotation, Slerp, OUT, np, pd, INDOOR, HELD, SD,
                         inputs, prepare, initialize, observed)
from motion_filter import one, NARROW


def inspect(site):
    z,imu = read(site,"uwb_range"),read(site,"px4_imu")
    if site==HELD:
        dt,*values = np.loadtxt(OUT/"insane_geometry.csv",delimiter=",",skiprows=1)
        pars = np.asarray(values)
        g,rot = reference(site)
    else:
        dt = 0.
        pars = np.loadtxt(OUT/"indoor_geometry.csv",delimiter=",")
        g = read(site,"mocap_vehicle_data")
        rot = Rotation.from_quat(g[:,[5,6,7,4]])
    interp = Slerp(g[:,0],rot)
    xyz = lambda at:np.column_stack([np.interp(at,g[:,0],x) for x in g[:,1:4].T])
    tested = pd.read_csv(OUT/"field.csv")
    windows = tested[(tested.site==site)&(tested.method=="Pooled")&(tested.coverage==1.)]
    records = []
    for r in windows.itertuples():
        origin = imu[0,0]+r.start
        sensors = inputs(origin,imu,z,pars)
        state,scale,_ = prepare(sensors,initialize(sensors))
        ticks = np.arange(13,600)/20.
        at = origin+ticks+dt
        gt = np.column_stack([ticks,xyz(at)[:,:2],interp(at).as_euler("ZYX")[:,0]])
        anchor_time = origin+.60+dt
        ref = interp(anchor_time).as_matrix()
        p = xyz(anchor_time+np.array([-.10,0.,.10]))
        velocity = (p[2]-p[0])/.2
        init,seed,wait = state
        for model in ("Attitude","State","TightState"):
            cov = seed[1].copy()
            pv = seed[0].copy()
            if model!="Attitude":
                pv = np.r_[p[1],velocity]
            if model=="TightState":
                cov = np.diag([.15**2]*3+[.05**2]*3)
            privileged = (ref,init[1],init[2]),(pv,cov),wait
            path = one(sensors,privileged,SD,scale,0.,NARROW)
            records.append(dict(site=site,start=r.start,method=model,
                            startup_error=np.linalg.norm(seed[0][:3]-p[1]),**observed(path,gt)))
    return records


if __name__=="__main__":
    df = pd.DataFrame(inspect(HELD)+inspect(INDOOR))
    df.to_csv(OUT/"oracle_only.csv",index=False)
    print(df.groupby(["site","method"]).agg({"startup_error":"median","joint":"mean",
                    "xy":"median","yaw":"median","xy_ok":"mean"}).round(3).to_string())
