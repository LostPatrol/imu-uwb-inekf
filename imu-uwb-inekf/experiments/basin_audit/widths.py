from filters import *
def width(name):
    d=data(name)
    rows=[]
    for arm in ['EE','GG']:
        for sd,legacy in [(1.,False),(np.pi,False),(1.,True)]:
            for a in ([None,0,180] if legacy else [None]+ANGLES):
                out,g,_=replay(d,a,arm,True,sd,legacy)
                rows.append(dict(name=name,arm=arm,angle='natural' if a is None else str(a),
                     sd=sd,legacy=legacy,rejected=g[:,4].sum(),sigma0=np.degrees(g[0,0]),
                     conditional0=np.degrees(g[0,1]),sigma05=np.degrees(g[25,0]),
                     sigma5=np.degrees(g[250,0]),**assess(d,out)))
    return rows

if __name__=='__main__':
    t=time.monotonic()
    rows=[]
    with ThreadPoolExecutor(4) as pool:
        for y in pool.map(width,DEV+HOLD):
            rows.extend(y)
            print(y[0]['name'],round(time.monotonic()-t,2),flush=True)
    save(rows,'widths')
