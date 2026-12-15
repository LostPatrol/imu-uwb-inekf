from panel import *
from concurrent.futures import ProcessPoolExecutor
import time

def run(name):
    d=load(name)
    rows=[]; prior=[]
    for source in ['near','history','zero','joint']:
        row,state=solve(d,source)
        rows.append(row)
        if source=='joint':
            row.update({f's{i}':v for i,v in enumerate(np.concatenate([a.ravel() for a in state]))})
        b=state[3]
        base,D=chain(d.avg,d.history)
        C=chain(d.avg,b)[0]
        actual=C[-1]@base[-1].T
        first=D[-1]@(b-d.history)
        # evaluate a second reference, independent of the history pivot
        cz,dz=chain(d.avg,Z)
        prior.append(dict(name=name,site=d.site,source=source,gyro_norm=np.linalg.norm(b),
            prefix_used=d.meta['prefix_samples_used'],prefix_total=d.meta['prefix_samples'],
            delta=angle(actual),linear_deg=np.degrees(np.linalg.norm(first)),remainder=angle(actual@exp(-first)),
            zero_rem=angle(C[-1]@cz[-1].T@exp(-dz[-1]@b)),
            drift15=relative(d,b) if source!='joint' else np.nan,
            late=relative(d,b,0,.02) if source!='joint' else np.nan,
            early=relative(d,b,0,-.02) if source!='joint' else np.nan))
    print(name,'selected fits converged',sum(x['ok'] for x in rows),flush=True)
    return rows,prior

if __name__=='__main__':
    tick=time.monotonic()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(run,records()))
    for table,fn in zip(zip(*results),['batch','sensitivity']):
        df=pd.DataFrame(sum(table,[]))
        df.to_csv(OUT/(fn+'.csv'),index=False,float_format='%.14g')
        print(df.groupby(['site','source']).median(numeric_only=True).iloc[:,:10].round(4).to_string())
    print('s',round(time.monotonic()-tick,1))
