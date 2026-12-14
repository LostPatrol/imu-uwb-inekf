"""Build supervised development rows. References enter labels only, after trace extraction."""
from scipy.spatial.transform import Slerp
from frozen_panel import (pd,np,full,OLD,OUT,load,lock,trials,wrap,Rotation,PREFIX,resolve)
from reobserve import transport,features,NAMES
from streams_unified import calibrated,blocks,m,slices,STARTS,LENGTH

TICKS = [2.,5.,10.,15.,20.,25.,29.95]


def signs(data):
    headings = {}
    for name,g in data[data.group=="UTIL"].groupby("name"):
        d = m.util.load(name,duration=max(STARTS)+LENGTH+.1)
        raw = d["truth"]
        interp = Slerp(raw[:,0],Rotation.from_quat(raw[:,4:]))
        origins = {start:t for start,t,*_ in slices(d,STARTS)}
        for r in g.itertuples():
            headings[r.file] = interp(origins[r.start]+PREFIX).as_euler("xyz",degrees=True)[2]
    for (site,name),g in data[data.group=="Myhal"].groupby(["site","name"]):
        imu,z,anchors,gt,mount = calibrated(int(site[1]),int(site[3]),name)
        zero = next(blocks(imu,z,anchors))[0]
        interp = Slerp(gt[:,0],Rotation.from_quat(gt[:,4:]))
        for r in g.itertuples():
            headings[r.file] = (interp(zero+r.start+PREFIX)*mount).as_euler("ZYX",degrees=True)[0]
    for r in data[data.history<29.35].itertuples():
        gt = load(r.previous)[3]
        at = np.flatnonzero(np.isclose(gt[:,0],r.history+PREFIX))[0]
        headings[r.file] = np.degrees(gt[at,3])
    return headings


def collect():
    lock()
    data = full()
    reference = signs(data)
    records,labels = [],[]
    for i,r in enumerate(data.itertuples(),1):
        sensors,state,_,gt = load(r.file)
        for offset,bank in trials(r):
            if offset==0:
                back = transport(sensors,state,bank[1:])
            x = features(bank,r.spread,r.cue+offset,back)
            _,old = resolve(bank,r.spread)
            for at in TICKS:
                j = np.searchsorted(bank[0,:,0],at+1.e-8)-1
                assert j>=0
                records.append(dict(file=r.file,fault=offset,at=at,old=old["mass"][j],
                                    **dict(zip(NAMES,x[j]))))
        exact = r.file in reference
        yaw = reference.get(r.file,np.degrees(gt[0,3]))
        labels.append(dict(file=r.file,exact=exact,reference=yaw))
        if i%100==0:
            print("samples",i,flush=True)
    labels = pd.DataFrame(labels).merge(data[["file","cue"]],on="file")
    labels["signed"] = wrap(labels.cue-labels.reference)
    valid = labels.merge(pd.read_csv(OLD/"labels.csv"),on="file")
    np.testing.assert_allclose(abs(valid.signed),valid.endpoint.fillna(valid.legacy),atol=1.e-6)
    assert labels.exact.sum()==311 and len(labels)==len(valid)==348
    labels.to_csv(OUT/"reference.csv",index=False)
    result = pd.DataFrame(records).merge(labels,on="file")
    result["good"] = abs(wrap(result.signed+result.fault))<=15.
    result = result.merge(data[["file","dataset","group","unit","name"]],on="file")
    result.to_csv(OUT/"features.csv",index=False)
    print(result.shape)


if __name__=="__main__":
    collect()
