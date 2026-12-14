"""Three pre-existing widths on the whole nonmanual UTIL panel, with no per-record selection."""
from complete_util import *
from trial import initial,assess,grid
from study import test
import numpy as np

def width_record(name):
    d=load(name) if name.startswith('X') else data(name)
    args=tuple(d[k] for k in ('U','Y','idx','A','l','r'))
    pts=grid(3,2,2)
    rows=[]
    for a in [None]+list(range(-150,181,30))+[-170,170]:
        for s in [1.,2.,np.pi]:
            for mode,arm in [(0,'EE'),(1,'L')]:
                # study.test with zero cut forces the consistent linear observation.
                # 5 selects world additive position/velocity and the corresponding reset.
                states,n=test(*initial(d,a,s),*args,0 if mode else 5,*pts,8,0)
                rows.append(dict(name=name,angle='natural' if a is None else str(a),arm=arm,sd=s,rej=n,
                                 **assess(d,states)))
    print(name,round(time.monotonic()-tick,1),flush=True)
    return rows

if __name__=='__main__':
    tick=time.monotonic()
    items=[n for n in OLD+EXTRA if n[0] in 'TUV']+list(mapping)
    assert len(items)==72
    with ThreadPoolExecutor(5) as pool:
        rows=sum(pool.map(width_record,items),[])
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'width_raw.csv',index=False,float_format='%.12g')
