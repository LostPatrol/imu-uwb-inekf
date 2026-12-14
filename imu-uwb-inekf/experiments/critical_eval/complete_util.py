"""Remaining public UTIL flights in this archive, separate from the main panel."""
from grid_check import *
import trial
from pathlib import Path
from types import FunctionType

def key(p):
    s=p.stem
    return s[5]+s[12]+s[18]+(s[-1] if 'traj' in s else '1')

files={key(f):f for f in Path('E:/datasets/dataset/flight-dataset/csv-data').glob('*/*.csv') if 'manual' not in f.stem and 'tdoa' in f.stem}
assert len(files)==72
left=[k for k in sorted(files) if k[1] in '134' or k[-1]!='1']
assert len(left)==48
mapping={'X'+k[0]+k[2]+k[1]+k[3]:files[k] for k in left}
loadraw=FunctionType(trial.raw.__code__,dict(vars(trial),files=mapping))
load=FunctionType(trial.cm.data.__wrapped__.__code__,dict(vars(trial.cm),raw=loadraw))
def run(n):
    d=load(n)
    tab=[one(n,d,a,m) for a in [None]+list(range(-165,181,15))+[-170,170] for m in ['EE','L']]
    print(n,round(time.monotonic()-tick,1),flush=True)
    return tab

if __name__=='__main__':
    tick=time.monotonic()
    pd.DataFrame([dict(name=n,file=f.name) for n,f in mapping.items()]).to_csv(OUT/'files.csv',index=False)
    with ThreadPoolExecutor(5) as pool:
        tab=pd.DataFrame(sum(pool.map(run,mapping),[]))
    tab.drop(columns='seconds').to_csv(OUT/'extra.csv',index=False,float_format='%.12g')
