"""Re-run alternate motion cutoffs and same-budget ESKF updates on the identical handoff."""
from streams_unified import np, CACHE, load, lock, roster, NARROW
from trajectories import execute
from motion_filter import pilot, prepare, local, one
from cue_diagnostics import full

CONTROLS = CACHE/"controls"
CONTROLS.mkdir(exist_ok=True)
EXPERIMENTS = {"EE":(0,1.),"Low":(1,.8),"High":(1,1.2)}


def control(task):
    """Do not recompute the prompt. This isolates downstream sensitivity."""
    r,lookup = task
    sensors,state,sd,_ = load(r.file)
    initial = prepare(sensors,state)[1]
    for name,(mode,factor) in EXPERIMENTS.items():
        path = CONTROLS/(name+"_"+r.file+".npz")
        if path.exists():
            continue
        adjusted,scale,activity = prepare(sensors,state,factor)
        if mode==1 and np.array_equal(initial,scale):
            # Explicit marker avoids duplicating unmodified traces.
            np.savez(path,reuse=True)
            continue
        wide = pilot(sensors,adjusted,sd,scale,mode)
        if r.restart:
            track = local(sensors,adjusted,sd,scale,lookup[r.file],mode)
        else:
            track = one(sensors,adjusted,sd,scale,0.,NARROW,mode)
        np.savez(path,reuse=False,wide=wide,local=track)
    return dict(file=r.file)


if __name__=="__main__":
    lock()
    data = roster()
    execute(control,data[data.group.isin(["TWR","Myhal"])],full().set_index("file").cue.to_dict())
