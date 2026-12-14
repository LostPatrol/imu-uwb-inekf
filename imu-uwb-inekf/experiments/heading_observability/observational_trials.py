"""Fixed-input comparisons, with truth accessed only for retrospective scoring."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from time import perf_counter
from opportunity import (ROOT, np, Rotation, estimate, BASE, GUARD, CURVE)
from frozen_panel import pd, load, roster, lock, OLD, OUT as CAL, observed, align, frozen
from field_trial import inputs, read, reference, initialize, Slerp, HELD, INDOOR, SD

OUT = ROOT/"evidence"
CASES = {'Base':(BASE,1),'Guard':(GUARD,1),'Curve':(CURVE,1),'Both':(GUARD|CURVE,1)}
SITES = [HELD,INDOOR]


def legacy():
    rows = roster().merge(pd.read_csv(OLD/'history.csv')[['file','cue','spread']],on='file',how='left',
                          validate='one_to_one')
    assert rows.restart.equals(rows.cue.notna()) and len(rows)==548
    return rows


@lru_cache(None)
def stream(site):
    imu,z = read(site,'px4_imu'),read(site,'uwb_range')
    if site==HELD:
        dt,*pars = np.loadtxt(CAL/'insane_geometry.csv',delimiter=',',skiprows=1)
        gt,rot = reference(site)
    else:
        dt = 0.
        pars = np.loadtxt(CAL/'indoor_geometry.csv',delimiter=',')
        gt = read(site,'mocap_vehicle_data')
        rot = Rotation.from_quat(gt[:,[5,6,7,4]])
    return imu,z,np.array(pars),dt,gt,Slerp(gt[:,0],rot)


def extra():
    a = pd.read_csv(CAL/'field.csv')
    rows = a[(a.method=='Four')].copy()
    rows['file'] = rows.site+'_'+rows.start.astype(str)
    rows['dataset'] = rows['group'] = rows['unit'] = rows['name'] = rows.site
    rows['restart'] = rows.cue.notna()
    return rows[['file','site','unit','dataset','name','start','group','restart','cue','spread']]


def data(r):
    if r.group not in SITES:
        return load(r.file)
    imu,z,pars,dt,g,rot = stream(r.site)
    origin = imu[0,0]+r.start
    sensors = inputs(origin,imu,z,pars)
    state = initialize(sensors)
    t = np.arange(13,600)/20.
    at = origin+t+dt
    valid = (at>=g[0,0])&(at<=g[-1,0])
    q = rot(at.clip(g[0,0],g[-1,0])).as_euler('ZYX')[:,0]
    truth = np.column_stack([t,np.interp(at,g[:,0],g[:,1]),np.interp(at,g[:,0],g[:,2]),q])
    truth[~valid,1:] = np.nan
    return sensors,state,SD,truth


def snapshots(path,gt,z):
    """Sample before the next two seconds. No repeated features from an incomplete block."""
    out = align(path,gt)[0]
    rows = []
    for t in range(5,29,2):
        j = np.searchsorted(path[:,0],t+1.e-8)-1
        state = path[j]
        ix = (gt[:,0]>t)&(gt[:,0]<=t+2)
        if ix.sum()!=40 or not np.isfinite(gt[ix]).all():
            continue
        d = np.linalg.norm(out[ix,1:3]-gt[ix,1:3],axis=1)
        a = np.abs(np.degrees(frozen.wrap(frozen.heading(out[ix])-gt[ix,3])))
        k = np.searchsorted(z[:,0],[t-1,t],side='right')
        rows.append(dict(t=t,packets=k[1]-k[0],pos=state[21],head=state[22],gyro=state[23],
                         acc=state[24],age=state[25],energy=state[28],sigma=state[29],geom=state[30],
                         rmse=np.sqrt(np.mean(d*d)),yaw=np.sqrt(np.mean(a*a)),
                         joint=np.mean((a<=15)&(d<=.2))))
    return rows


def evaluate(r,methods):
    s,x,sd,gt = data(r)
    cue,spread = (r.cue,r.spread) if r.restart else (None,None)
    idcols = ['file','unit','name','dataset','group','start','restart']
    tags = {k:getattr(r,k) for k in idcols}
    labels = np.isfinite(gt[gt[:,0]>=5]).all(1)
    results,series = [],[]
    for name in methods:
        path,bank = estimate(s,x,sd,cue,spread,*CASES[name])
        if not np.isfinite(bank).all():
            raise ArithmeticError((name,r.file))
        score = observed(path,gt) if labels.any() else dict(joint=0.)
        if name=='Base':
            series = [dict(file=r.file,**d) for d in snapshots(path,gt,s[2])]
        cut = path[path[:,0]>=5.]
        results.append(dict(**tags,method=name,coverage=labels.mean(),weak=np.mean(cut[:,21]<.5),
                            head_low=np.mean(cut[:,22]<.5),**{k:score.get(k,np.nan)
                            for k in ['joint','xy','yaw','xy_ok','yaw_ok','confirm']}))
    return results,series


def run(df,fn,workers=7):
    start = perf_counter()
    values = []
    with ThreadPoolExecutor(workers) as pool:
        tasks = [pool.submit(fn,r) for r in df.itertuples()]
        for i,f in enumerate(as_completed(tasks),1):
            values.append(f.result())
            if i%40==0 or i==len(df):
                print(i,len(df),round(perf_counter()-start,2),flush=True)
    return values


def save(df,methods,stem):
    values = run(df,lambda r:evaluate(r,methods))
    for i,suffix in enumerate(['','_future']):
        group = [r for v in values for r in v[i]]
        if not group:
            continue
        output = pd.DataFrame(group).sort_values(['file','method' if i==0 else 't'])
        output.to_csv(OUT/(stem+suffix+'.csv'),index=False,float_format='%.11g')
        if i==0:
            print(output.query('coverage>0').groupby(['group','method'])[['joint','xy','weak']].mean().round(4))


if __name__=='__main__':
    lock()
    if len(__import__('sys').argv)>1:
        save(extra(),list(CASES)[:4],'external')
    else:
        save(legacy(),['Base','Guard'],'primary')
