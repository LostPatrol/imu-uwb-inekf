from study import *
from shift import NEW
start=time.monotonic()

def record(name):
    d=dict(data(name),name=name)
    rows=[]
    for angle in [None]+list(range(-150,181,30)):
        for arm in ['A','EA','F']:
            rows.append(one(d,angle,arm,9,2,25 if arm=='F' else 1000))
        if name in NEW:
            rows.append(one(d,angle,'F',9,2))
            rows.append(one(d,angle,'L',0,2))
    print(name,round(time.monotonic()-start,1),flush=True)
    return rows

if __name__=='__main__':
    one(dict(data('T13'),name='T13'),None,'F',9,2)
    with ThreadPoolExecutor(4) as pool:
        for records,tag in [(NEW,'transfer'),(HOLD,'controls')]:
            df=pd.DataFrame(sum(pool.map(record,records),[]))
            df.to_csv(OUT/(tag+'.csv'),index=False,float_format='%.11g')
            print(df.groupby([df.angle=='natural','steps','arm'])[['capture','J']].mean())
