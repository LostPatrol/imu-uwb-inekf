"""Audit timing of reliability labels without altering the scoring grid or any estimator."""
from scipy.spatial.transform import Rotation, Slerp
from streams_unified import pd, np, OUT, m, load, STARTS, LENGTH, slices, PREFIX
from cue_diagnostics import full, label, macro
from motion_filter import prepare
from audit_unified import detect


def util_reference(name,group):
    data = m.util.load(name,duration=max(STARTS)+LENGTH+.1)
    raw = data["truth"]
    rotations = Slerp(raw[:,0],Rotation.from_quat(raw[:,4:]))
    origins = {start:t0 for start,t0,*_ in slices(data,STARTS)}
    values = {}
    for r in group.itertuples():
        origin = origins[r.start]
        angles = rotations(origin+np.array([PREFIX,.65])).as_euler("xyz")[:,2]
        np.testing.assert_allclose(angles[1],load(r.file)[3][0,3],atol=1.e-7)
        values[r.file] = abs((r.cue-np.degrees(angles[0])+180)%360-180.)
    return values


def audit():
    data = full()
    actual = pd.read_csv(OUT/"timing.csv").set_index("file").endpoint.to_dict()
    for name,g in data[data.group=="UTIL"].groupby("name"):
        actual.update(util_reference(name,g))
    rows = []
    for r in data.itertuples():
        sensors,state,sd,gt = load(r.file)
        if r.history<29.35:
            prev = load(r.previous)[3]
            i = np.flatnonzero(np.isclose(prev[:,0],r.history+PREFIX))[0]
            np.testing.assert_allclose(prev[i+1,3],gt[0,3],atol=1.e-6)
            actual[r.file] = label(r.cue,prev[i:])
        ref = prepare(sensors,state)[0]
        rot = Rotation.from_matrix(ref[0][0])
        origin = rot.as_euler("ZYX",degrees=True)[0]
        rot = Rotation.from_euler("z",r.cue-origin,degrees=True)*rot
        t,imu = sensors[:2]
        rates = np.radians(imu[(t>=PREFIX)&(t<=gt[0,0]+1.e-8),3:])-ref[0][2][:3]
        assert len(rates)==6
        for v in Rotation.from_rotvec(.005*(rates[1:]+rates[:-1])):
            rot = rot*v
        rows.append(dict(file=r.file,legacy=label(r.cue,gt),endpoint=actual.get(r.file,np.nan),
                         propagated=label(rot.as_euler("ZYX",degrees=True)[0],gt)))
    timing = pd.DataFrame(rows).merge(data[["file","group"]],on="file")
    timing.to_csv(OUT/"labels.csv",index=False)
    print(timing.groupby("group").endpoint.count())
    print(timing.groupby("group").apply(lambda g:pd.Series(dict(
        old=sum(g.legacy>15),moved=sum(g.propagated>15),exact=sum(g.endpoint>15),
        changed=sum((g.endpoint>15)!=(g.legacy.where(g.endpoint.notna())>15))))))
    exact = timing[timing.endpoint.notna()][["file","endpoint"]]
    dec = pd.read_csv(OUT/"decisions.csv").query("fault==0").merge(exact,on="file")
    detect(dec.assign(error=dec.endpoint)).to_csv(OUT/"endpoint_detection.csv",index=False)
    paired = pd.read_csv(OUT/"paired.csv").merge(exact,on="file")
    paired["bad"] = paired.endpoint>15
    macro(paired,keys=["bad","method"]).to_csv(OUT/"endpoint_scores.csv")


if __name__=="__main__":
    audit()
