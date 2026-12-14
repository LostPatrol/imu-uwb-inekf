"""Bundle the full previous sensor roster and keep reference poses outside estimation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

# Reuse the calibrated inputs, not any previous ranking or reference-assisted alignment.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"heading_adaptive"))
from allocation import (pd, np, m, frozen, lock, setup, ID, OUT as OLD, Rotation, FOUR, BIAS,
                        LOCAL, NARROW, DECISION, HZ, branch, combine, allocate, align)
from restart import clock_table, restart_cases, GROUPS, STARTS, LENGTH, slices
from myhal_test import UNITS, calibrated, blocks, optical, BLOCK, SD, PREFIX
from dynamic import observed, tilt_state
from resolution import inherited

# Trajectories stay in ignored local caches. CSV evidence is portable.
OUT = ROOT/"evidence"
CACHE = ROOT/"results"
RAW = CACHE/"inputs"
for folder in (OUT,CACHE,RAW):
    folder.mkdir(exist_ok=True)
# Single-threaded BLAS within each independent trial.
WORKERS = 5


def stem(key):
    """Use the inherited panel/site/recording/start identity."""
    return "_".join(map(str,key))


def load(file):
    """Return sensors and initialization separately from held-out scoring samples."""
    with np.load(RAW/(file+".npz")) as f:
        sensors = tuple(f[k] for k in ("time","imu","z","anchors","arm"))
        state = (f["tilt"],f["pv"],f["bias"]),(f["fit"],f["cov"]),bool(f["wait"])
        return sensors,state,float(f["sd"]),f["truth"]


def store(key, sensors, state, sd, gt):
    """Preserve all timestamps, high-rate links, publication delays, and optical gaps."""
    (tilt,pv,bias),(fit,cov),wait = state
    time,imu,z,anchors,arm = sensors
    np.savez(RAW/(stem(key)+".npz"),time=time,imu=imu,z=z,anchors=anchors,arm=arm,
             tilt=tilt,pv=pv,bias=bias,fit=fit,cov=cov,wait=wait,sd=sd,truth=gt)
    return dict(zip(ID,key))


def read_util(name):
    """Use signed range differences on the unchanged native protocol."""
    data = m.util.load(name,duration=max(STARTS)+LENGTH+.1)
    return [store(("util","util",name,start),sensors,(init,seed,False),sd,gt)
            for start,_,sensors,init,seed,sd,gt in slices(data,STARTS)]


def read_field(job):
    """Keep concurrent Myhal trackers in the same session for inference."""
    layout,session,name = job
    imu,z,anchors,ref,mount = calibrated(*job)
    rows = []
    for i,(at,sensors,state) in enumerate(blocks(imu,z,anchors)):
        key = "field",f"L{layout}S{session}",name,i*BLOCK
        rows.append(store(key,sensors,state,SD,optical(ref,mount,at)[0]))
    return rows


def prepare():
    """Cache only evaluation inputs from the first-packet STAR-loc convention."""
    original = clock_table()
    recordings = [n for group in GROUPS.values() for n in group]
    field = [(l,s,n) for l in (1,2) for s in range(2 if l==1 else 1,4) for n in UNITS[l]]
    with ThreadPoolExecutor(WORKERS) as pool:
        trials = [pool.submit(read_field,j) for j in field]
        rows = [store(k,u,setup(u,init),.15,gt) for k,u,init,gt in restart_cases()]
        for i,group in enumerate(pool.map(read_util,recordings),1):
            rows.extend(group)
            if i%20==0:
                print("inputs",i,flush=True)
        matched = pd.DataFrame(rows).merge(original,on=ID,validate="one_to_one")
        assert len(matched)==len(original)==len(rows)
        people = pd.DataFrame([x for task in trials for x in task.result()])
    people["dataset"] = "Myhal"
    return pd.concat([matched,people],ignore_index=True)


def catalog(df):
    """Mark eligible restarts by time and device only, without a quality test."""
    frame = df.copy()
    frame["file"] = [stem(k) for k in df[ID].itertuples(index=False,name=None)]
    frame["unit"] = np.where(df.panel=="field",df.site,df.name)
    frame["group"] = df.dataset.map({"UTIL":"UTIL","Myhal":"Myhal","AAU-105":"Alt",
                                     "STAR-loc-2":"Tag"}).fillna("TWR")
    for _,g in frame.groupby(["dataset","name","unit"]):
        g = g.sort_values("start")
        frame.loc[g.index,"history"] = g.start.diff().fillna(0).astype(int)
        frame.loc[g.index,"previous"] = g.file.shift().fillna("")
    frame["restart"] = (frame.history>0)&(frame.history<=BLOCK)
    frame.loc[~frame.restart,"previous"] = ""
    return frame


def roster():
    """Read the fixed chronological selection of controls, restarts and auxiliary windows."""
    return pd.read_csv(OUT/"roster.csv",keep_default_na=False)


if __name__=="__main__":
    lock()
    table = catalog(prepare())
    table.to_csv(OUT/"roster.csv",index=False)
    print(table.groupby("group").restart.agg(["sum","size"]))
