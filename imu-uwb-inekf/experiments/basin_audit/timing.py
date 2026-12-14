"""Post-hoc interventions, same shared physical tangent at the switch."""
from filters import *
def analyze(name):
    d=data(name)
    rows=[]
    for a in [0,150,170,180,-170,-150]:
        for stop in [.5,2.]:
            for before,after in [('GG','EE'),('EE','GG'),('EG','EE'),('GE','EE')]:
                R,x,P=initial(d,a)
                v,g,_=run(R,x,P,d['U'],d['Y'],d['idx'],d['A'],d['l'],d['r'],
                    *ARMS[before],True,int(stop/DT),*ARMS[after][:2])
                i=int(stop/DT)
                rows.append(dict(name=name,angle=a,stop=stop,before=before,after=after,
                    yaw_stop=np.degrees(wrap(np.arctan2(v[i,3],v[i,0])-d['yaw'][i])),
                    sd_stop=np.degrees(g[i,0]),**assess(d,v)))
    return rows

if __name__=='__main__':
    t=time.monotonic()
    rows=[]
    with ThreadPoolExecutor(5) as pool:
        for y in pool.map(analyze,DEV+HOLD):
            rows.extend(y)
            print(y[0]['name'],round(time.monotonic()-t,2),flush=True)
    save(rows,'timing')
