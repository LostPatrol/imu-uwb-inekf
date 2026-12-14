"""Single-threaded interleaved warm timings for full 20-second runs, excluding I/O."""
from trial import *
sys.path.insert(0,str(D))
import conditional

def measure(d,arm):
    x=initial(d,None)
    args=(*x,*(d[k] for k in ('U','Y','idx','A','l','r')))
    z,w=conditional.roots_hermitenorm(9)
    w=w/w.sum()
    pts=grid(6,9,2)
    start=time.perf_counter()
    if arm=='C9':
        s,r=conditional.control(*args,z,w)
    elif arm=='KA':
        import manifold
        s,r=manifold.ukf(*args,False,True,.25)
    else:
        s,r=run(*args,{'Y':2,'L':1,'F':5,'EE':0}[arm],*pts,8)
    t=time.perf_counter()-start
    assert np.isfinite(s).all()
    return t

if __name__=='__main__':
    arms=['Y','C9','F','L','KA','EE']
    rows=[]
    for name in ['V12','M33','D21']:
        d=data(name)
        for j in range(-1,5):
            for i in range(len(arms)):
                m=arms[(i+j)%len(arms)]
                sec=measure(d,m)
                if j>=0:
                    rows.append(dict(name=name,trial=j,arm=m,seconds=sec))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'timing.csv',index=False)
    print(df.groupby(['name','arm']).seconds.median().unstack())
