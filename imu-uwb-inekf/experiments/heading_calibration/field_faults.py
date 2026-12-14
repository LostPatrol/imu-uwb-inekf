"""Post-freeze offset challenge, reusing only the published sensor prompt from the field replay."""
from field_trial import (read,reference,Rotation,Slerp,HELD,INDOOR,OUT,pd,np,SD,initialize,inputs,
                         prepare,pilot,local,transport,resolve,decision,deployment,natural_probability)
from frozen_panel import observed,wrap


def site_cases(site,selection):
    imu,z = read(site,"px4_imu"),read(site,"uwb_range")
    if site==HELD:
        dt,*values = np.loadtxt(OUT/"insane_geometry.csv",skiprows=1,delimiter=",")
        pars = np.asarray(values)
        g,rot = reference(site)
    else:
        dt = 0.
        pars = np.loadtxt(OUT/"indoor_geometry.csv",delimiter=",")
        g = read(site,"mocap_vehicle_data")
        rot = Rotation.from_quat(g[:,[5,6,7,4]])
    interp = Slerp(g[:,0],rot)
    coef = deployment()
    off = pd.read_csv(OUT/"intercept.csv").set_index("family").loc["External","offset"]
    for r in selection.itertuples():
        origin = imu[0,0]+r.start
        s = inputs(origin,imu,z,pars)
        state,scale,_ = prepare(s,initialize(s))
        wide = pilot(s,state,SD,scale)
        back = transport(s,state,wide)
        t = np.arange(13,600)/20
        at = origin+t+dt
        gt = np.column_stack([t,np.interp(at,g[:,0],g[:,1]),np.interp(at,g[:,0],g[:,2]),
                              interp(at).as_euler("ZYX")[:,0]])
        truth = interp(origin+.6+dt).as_euler("ZYX",degrees=True)[0]
        for fault in (0,-30,30):
            cue = r.cue+fault
            track = local(s,state,SD,scale,cue)
            bank = np.concatenate([track[None],wide])
            old,diag = resolve(bank,r.spread)
            path,info = decision(bank,r.spread,cue,back,coef)
            j = np.searchsorted(track[:,0],10.+1.e-8)-1
            result = dict(site=site,start=r.start,fault=fault,good=abs(wrap(cue-truth))<=15.,
                          old=diag["mass"][j],score=info["support"][j],mass=info["mass"][j],
                          natural=natural_probability(info["features"][j],coef,off),
                          old_joint=observed(old,gt)["joint"],joint=observed(path,gt)["joint"])
            if fault==0:
                np.testing.assert_allclose([result["old"],result["score"],result["joint"]],
                                           [r.old,r.support,r.joint],atol=1.e-6)
            yield result


if __name__=="__main__":
    df = pd.read_csv(OUT/"field.csv").query("coverage==1 and method=='Pooled'")
    records = [v for site,g in df.groupby("site") for v in site_cases(site,g)]
    frame = pd.DataFrame(records)
    frame.to_csv(OUT/"field_faults.csv",index=False)
    for key,g in frame.groupby(["site",frame.fault.abs()]):
        print(key,len(g),sum(~g.good),
              [(m,sum(~g.good&(g[m]<cut)),sum(g.good&(g[m]<cut))) for m,cut in
               [("old",.5),("score",2/3),("mass",.5)]],g[["old_joint","joint"]].mean().round(3).tolist())
