"""Check no-cue motion sensitivity, Myhal prompt timing and session influence."""
from scipy.spatial.transform import Slerp, Rotation
from streams_unified import (pd, np, load, OUT, PREFIX, roster, calibrated, blocks, combine, observed)
from myhal_test import GAP
from trajectories import source
from matched_controls import CONTROLS,EXPERIMENTS
from motion_panel import summarize


def motion_sensitivity():
    data = roster()
    rows = []
    for r in data[data.group.isin(["TWR","Myhal"])].itertuples():
        gt = load(r.file)[3]
        with np.load(source(r.file)) as f:
            base = f["wide"]
        for name in EXPERIMENTS:
            with np.load(CONTROLS/(name+"_"+r.file+".npz")) as f:
                wide = base if f["reuse"] else f["wide"]
            rows.append(dict(file=r.file,method=name,**observed(combine(wide,"soft"),gt)))
    frame = pd.DataFrame(rows).merge(data,on="file")
    frame.to_csv(OUT/"no_cue_controls.csv",index=False)
    table = summarize(frame,["method"])
    table.to_csv(OUT/"control_summary.csv",index=False)
    print(table[["group","method","joint","worst","over1"]].round(4))


def prompt_time():
    """Independently check 0.60 versus the historical 0.65 s scoring convention."""
    rows = []
    data = roster().merge(pd.read_csv(OUT/"history.csv"),on="file")
    for (site,name),g in data[data.group=="Myhal"].groupby(["site","name"]):
        imu,z,anchors,gt,mount = calibrated(int(site[1]),int(site[3]),name)
        zero = next(blocks(imu,z,anchors))[0]
        interp = Slerp(gt[:,0],Rotation.from_quat(gt[:,4:]))
        for r in g.itertuples():
            at = zero+r.start+np.array([PREFIX,.65])
            edges = np.searchsorted(gt[:,0],at)
            yaw = (interp(at)*mount).as_euler("ZYX",degrees=True)[:,0]
            yaw[(gt[edges,0]-gt[edges-1,0])>GAP] = np.nan
            np.testing.assert_allclose(yaw[1],np.degrees(load(r.file)[3][0,3]),atol=1.e-7)
            e = abs((r.cue-yaw+180.)%360.-180.)
            rows.append(dict(file=r.file,endpoint=e[0],legacy=e[1]))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"timing.csv",index=False)
    print("Myhal at endpoint and first tick", (frame[["endpoint","legacy"]]>15).sum().to_dict(),
          frame.isna().sum().to_dict())


if __name__=="__main__":
    motion_sensitivity()
    prompt_time()
