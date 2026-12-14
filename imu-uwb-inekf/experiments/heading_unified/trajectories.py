"""Produce the adaptive-Q fallback and cue traces with no access to reference poses."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter
from streams_unified import (np, pd, ID, OUT, OLD, CACHE, WORKERS, lock, load, roster, stem,
                             NARROW, inherited)
from motion_filter import prepare, pilot, one, local, check
from restart import carry

# A separate file per 30-second block allows short diagnostic replays.
BANK = CACHE/"bank"
TILT = CACHE/"expanded"
BANK.mkdir(exist_ok=True)
TILT.mkdir(exist_ok=True)


def old_cues():
    """Read only sensor-derived prompts for a paired comparison holding history fixed."""
    original = pd.read_csv(OLD/"restarts.csv",usecols=ID+["cue"])
    lookup = {stem(key):v for key,v in original.set_index(ID).cue.items()}
    cols = ["layout","trial","name","start","source","method","cue"]
    field = pd.read_csv(OLD/"myhal/results.csv",usecols=cols)
    for r in field.query("source=='Carry' and method=='Mix'").itertuples():
        lookup[stem(("field",f"L{r.layout}S{r.trial}",r.name,r.start))] = r.cue
    return lookup


def components(task):
    """Let all centers share one activity trace. The nominal axis retains its original tilt convention."""
    r,lookup = task
    file = BANK/(r.file+".npz")
    if not file.exists():
        sensors,state,sd,_ = load(r.file)
        adjusted,scale,activity = prepare(sensors,state)
        wide = pilot(sensors,adjusted,sd,scale,expand=False)
        axis = one(sensors,adjusted,sd,scale,0.,NARROW,expand=False)
        carry_path = np.empty((0,21))
        if r.restart:
            carry_path = local(sensors,adjusted,sd,scale,lookup[r.file],expand=False)
        np.savez(file,wide=wide,axis=axis,carry=carry_path,activity=activity,
                 mean=scale.mean(),full=(scale>=1.-1.e-8).mean(),touched=(scale>.2).mean())
    with np.load(file) as f:
        return dict(file=r.file,**{k:float(f[k]) for k in ("activity","mean","full","touched")})


def history(previous, gap, sensors, state):
    """Use a strictly historical bank to propagate the prompt and estimate its credibility."""
    wide = previous[:,previous[0,:,0]<gap-1.e-8]
    # The historical adapter expects a narrow track in slot zero but consumes only broad ones.
    angle,age = carry(np.concatenate([wide[:1],wide]),gap,sensors,state)
    R = state[0][0]
    cue = angle+np.degrees(np.arctan2(R[1,0],R[0,0]))
    return cue,age,inherited(wide,gap)


def expanded(task):
    """Retain the unexpanded bank for the tilt-uncertainty ablation."""
    r,lookup = task
    sensors,state,sd,_ = load(r.file)
    adjusted,scale,activity = prepare(sensors,state)
    if activity>0:
        wide = pilot(sensors,adjusted,sd,scale)
        axis = one(sensors,adjusted,sd,scale,0.,NARROW)
        fixed = local(sensors,adjusted,sd,scale,lookup[r.file]) if r.restart else np.empty((0,21))
        np.savez(TILT/(r.file+".npz"),wide=wide,axis=axis,carry=fixed)
    return dict(file=r.file)


def source(file):
    target = TILT/(file+".npz")
    return target if target.exists() else BANK/(file+".npz")


def update(task):
    """Recompute the prompt under the new propagation, preserving one-step handoff."""
    r,lookup = task
    sensors,state,sd,_ = load(r.file)
    state,scale,_ = prepare(sensors,state)
    with np.load(source(r.previous)) as f:
        cue,age,spread = history(f["wide"],r.history,sensors,state)
    with np.load(source(r.file)) as f:
        if abs(cue-lookup[r.file])<1.e-8:
            path = f["carry"]
        else:
            path = local(sensors,state,sd,scale,cue)
    np.save(BANK/(r.file+"_live.npy"),path)
    return dict(file=r.file,cue=cue,old_cue=lookup[r.file],age=age,spread=np.degrees(spread))


def execute(fn,rows,lookup):
    """Stream progress by completed jobs and keep result order deterministic."""
    start = perf_counter()
    values = []
    with ThreadPoolExecutor(WORKERS) as pool:
        tasks = [pool.submit(fn,(r,lookup)) for r in rows.itertuples()]
        for i,job in enumerate(as_completed(tasks),1):
            values.append(job.result())
            if i%50==0 or i==len(tasks):
                print(fn.__name__,i,len(tasks),round(perf_counter()-start,1),flush=True)
    return pd.DataFrame(values).sort_values("file")


if __name__=="__main__":
    lock()
    table = roster()
    lookup = old_cues()
    assert set(table[table.restart].file)==set(lookup)
    for _,g in table.groupby("group"):
        check(*load(g.file.iloc[0])[:3])
    table = table.sort_values("group")
    data = execute(components,table,lookup)
    data.to_csv(OUT/"activity.csv",index=False)
    execute(expanded,table[table.file.isin(data[data.activity>0].file)],lookup)
    live = execute(update,table[table.restart],lookup)
    live.to_csv(OUT/"history.csv",index=False)
    print(table.merge(data,on="file").groupby("group")[["activity","mean","full","touched"]].mean())
