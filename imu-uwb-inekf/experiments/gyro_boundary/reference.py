"""Post-hoc reference proxy from increments, no accelerometer or UWB."""
from panel import *
from concurrent.futures import ProcessPoolExecutor

def score(name):
    d=load(name)
    if not d.ref: return []
    out=[]
    for shift in [-.02,0.,.02]:
        ts=T[::50]
        ref=d.ref(ts+shift).as_matrix()
        def fun(b):
            C,D=chain(d.avg,b)
            return log((C[::50].transpose(0,2,1)@ref[0].T)@ref)[1:].ravel()
        fit=least_squares(fun,Z,max_nfev=14)
        proxy=fit.x
        # Average body rate on the same retained adjacent samples, smoothed via symmetric arcs.
        t=np.arange(-150,0)/100
        if d.site=='UTIL':
            path=UTIL/'csv-data'/d.name.split('-')[0]/(d.name+'.csv')
            frame=pd.read_csv(path,usecols='t_acc acc_x acc_y acc_z t_gyro gyro_x gyro_y gyro_z'.split())
            def read(names):
                vals=frame[names.split()].dropna().sort_values(names.split()[0]).to_numpy()
                return interp(t+d.mid,vals[vals[:,0]<d.mid-1.e-9])
            u=np.c_[9.81*read('t_acc acc_x acc_y acc_z'),np.deg2rad(read('t_gyro gyro_x gyro_y gyro_z'))]
        else:
            imu=pd.read_csv(ARC/'streams'/name/'imu.csv').to_numpy()
            t=imu[imu[:,0]<0,0];u=imu[imu[:,0]<0,1:]
        pick=(abs(np.linalg.norm(u[:,:3],axis=1)-9.81)<.15*9.81)&(np.linalg.norm(u[:,3:],axis=1)<np.deg2rad(8))
        if pick.sum()<20: pick[:]=True
        assert np.linalg.norm(u[pick,3:].mean(0)-d.near)<1.e-8
        rate=(d.ref(t[pick]+shift-.04).inv()*d.ref(t[pick]+shift+.04)).as_rotvec().mean(0)/.08
        out.append(dict(name=name,site=d.site,shift=shift,proxy_norm=np.linalg.norm(proxy),
            bx=proxy[0],by=proxy[1],bz=proxy[2],success=fit.success,
            residual_deg=np.degrees(np.sqrt(2*fit.cost/len(ts[1:]))),
            near_gap=np.linalg.norm(d.near-proxy),history_gap=np.linalg.norm(d.history-proxy),
            accepted_rate=np.linalg.norm(rate),remaining=np.linalg.norm(d.near-rate),
            residual_gap=np.linalg.norm(d.near-proxy-rate)))
    return out

if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        data=pd.DataFrame(sum(pool.map(score,records()),[]))
    data.to_csv(OUT/'reference.csv',index=False,float_format='%.13g')
    print(data.groupby(['site','shift']).median(numeric_only=True).round(5).to_string())
