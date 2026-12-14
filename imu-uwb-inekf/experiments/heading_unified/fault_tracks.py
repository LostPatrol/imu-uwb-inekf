"""Inject known offsets into the sensor prompt only, retaining the same support estimate."""
from streams_unified import np, CACHE, load, lock
from motion_filter import local, prepare
from trajectories import execute
from cue_diagnostics import full

OFFSETS = (-60,-30,30,60,90,180)
FAULTS = CACHE/"faults"
FAULTS.mkdir(exist_ok=True)


def inject(task):
    r,_ = task
    sensors,state,sd,_ = load(r.file)
    adjusted,scale,_ = prepare(sensors,state)
    tracks = [local(sensors,adjusted,sd,scale,r.cue+offset) for offset in OFFSETS]
    np.save(FAULTS/(r.file+".npy"),np.stack(tracks))
    return dict(file=r.file)


if __name__=="__main__":
    lock()
    execute(inject,full(),None)
