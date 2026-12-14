"""Post hoc transfer of the full physical mapping × retraction matrix from output_lift."""
from trial import *
from study import one as prior_one

def rec(name):
    d=dict(data(name),name=name)
    rows=[]
    for a in [None]+list(range(-150,181,30)):
        for arm in ['A','EA','EF']:
            rows.append(prior_one(d,a,arm,9,2))
    print(name,round(time.monotonic()-start,1),flush=True)
    return rows

if __name__=='__main__':
    start=time.monotonic()
    with ThreadPoolExecutor(5) as pool:
        df=pd.DataFrame(sum(pool.map(rec,EXTRA),[]))
    df.to_csv(OUT/'paired.csv',index=False,float_format='%.12g')
    print(df.groupby([df.angle=='natural','arm']).capture.mean())
