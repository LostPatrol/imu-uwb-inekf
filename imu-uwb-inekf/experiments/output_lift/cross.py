"""Post hoc cross-check: same group moments, additive injection and reset."""
from study import *
from shift import NEW

def record(name):
    d=dict(data(name),name=name)
    rows=[]
    for angle in [None]+list(range(-150,181,30)):
        rows.append(one(d,angle,'EF',9,2))
        if name in NEW:
            rows.append(one(d,angle,'F',13,3))
    print(name,round(time.monotonic()-start,1),flush=True)
    return rows

if __name__=='__main__':
    start=time.monotonic()
    one(dict(data('T13'),name='T13'),None,'F',9,2)
    with ThreadPoolExecutor(5) as pool:
        df=pd.DataFrame(sum(pool.map(record,HOLD+NEW),[]))
    df.to_csv(OUT/'cross.csv',index=False,float_format='%.11g')
    print(df.groupby([df.name.str[0],df.angle=='natural','arm'])[['capture','J']].mean())
