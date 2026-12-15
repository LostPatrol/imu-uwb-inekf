"""Trace the worst tail in the continuous validation; retain all cases in totals."""
from dataflow import JOBS, OUT, load, graph, np, pd, truth, SimpleNamespace, ARMS
from records import prepare
from network import replay
from score import gap, norm
from scipy.spatial.transform import Rotation


def trace(i):
    d = prepare(JOBS[i][0],raw=load(JOBS[i]),seconds=60)
    fields = {k:getattr(d,k) for k in ['imu','tilt','tag','lever','idx','diff','sigma','y']}
    signals = SimpleNamespace(**fields,**graph(d.a,d.b,d.diff))
    ok,p,rot = truth(d,d.t)
    gyro = Rotation.from_rotvec(.01*d.imu[:,3:]).as_matrix()
    diagnostics = []
    for t in range(30,60):
        k = 100*t-60
        valid = ok[k:k+100]
        u = d.imu[k:k+100]
        radio = (d.idx>=k)&(d.idx<k+100)
        source = d.gyro[(d.gyro[:,0]>=d.start+t)&(d.gyro[:,0]<d.start+t+1),1:]
        ang = []
        for j in range(k,k+100,10):
            if ok[j:j+11].all():
                a = np.eye(3)
                for m in gyro[j:j+10]:
                    a = a@m
                expected = rot[j].inv()*rot[j+10]
                ang.append(np.degrees((expected.inv()*Rotation.from_matrix(a)).magnitude()))
        diagnostics.append(dict(name=d.name,t=t,gyro=norm(u[:,3:]).max(),nradio=radio.sum(),
                              valid=valid.sum(),axesNear10=(abs(source)>9.8).any(1).mean(),
                              gyroMisfit=np.median(ang) if ang else np.nan))
    rows = []
    for arm in ARMS:
        for method in ['B','R','X']:
            history = replay(signals,method,arm)
            for info in diagnostics:
                idx = (info['t']-5)*20
                pts = history[:,idx:idx+20,:2]
                k = info['t']*100-60+np.arange(0,100,5)
                h = np.array([norm(gap(pts[:,l].copy(),p[j,:2])) for l,j in enumerate(k) if ok[j]])
                # Evaluate the horizontal TDoA Jacobian at the IMU position
                # as a geometry diagnostic only (no lever correction here).
                q = history[:,idx,:3]
                v = q[:,None]-signals.nodes
                unit = v/norm(v)[:,:,None]
                deriv = unit[:,signals.edges[:,1]]-unit[:,signals.edges[:,0]]
                rows.append(dict(info,arm=arm,method=method,h50=np.median(h) if len(h) else np.nan,
                                 rmsJac=np.sqrt(np.mean(norm(deriv[:,:,:2])**2))))
    return rows


if __name__=='__main__':
    table = pd.read_csv(OUT/'continuation.csv')
    worst = table.loc[table.query("arm=='GG' and method=='B'").rms_xy.idxmax(),'name']
    i = next(i for i,job in enumerate(JOBS) if not isinstance(job,int) and job[0].stem==worst)
    df = pd.DataFrame(trace(i))
    df.to_csv(OUT/'breakdown.csv',index=False,float_format='%.11g')
    print(df.query("arm=='GG' and method=='B' and (36<=t<=44 or t in [50,55,59])").round(3).to_string(index=False))
