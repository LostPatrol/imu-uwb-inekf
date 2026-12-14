"""Full recordings. Test the predicted equivalence of body-only to opposite world-only rotation."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from inputs import initial,load,verify,np,pd,yaw,rz,E
from kernels import group,f

def check(case):
    name,offset = case
    d = load(name)
    X,P,A = initial(d,'I',offset,0)
    info = []
    for row in [0,1]:
        for phi,beta in [(0,0),(-90,0),(0,90),(90,90)]:
            S,T = rz(phi),rz(beta)
            Y = X.copy()
            Y[:3,:3] = S@X[:3,:3]@T.T
            Y[:3,3:5] = S@X[:3,3:5]
            imu = np.column_stack((d['imu'][:,:3]@T.T,d['imu'][:,3:]@T.T))
            D = np.kron(np.eye(5),S)
            D[9:,9:] = np.kron(np.eye(2),T)
            out,rej = group(d['t'],d['ii'],d['rr'],imu,d['radio'],A@S.T,Y,D@P@D.T,row,0,T@f.LEVER)
            assert len(out)==len(d['t']) and np.isfinite(out).all()
            out[:,:3] = out[:,:3]@S
            R = S.T@out[:,3:].reshape(-1,3,3)@T
            out[:,3:] = R.reshape(-1,9)
            if beta==0 and phi==0:
                ref = out
            if beta==0 and phi==-90:
                other = out
            expected = ref if row==1 or phi==beta else other
            diff = np.max(abs(out-expected))
            e = np.angle(np.exp(1j*(yaw(R)-d['ref_yaw'])))
            info.append(dict(name=name,offset=offset,row=row,world=phi,body=beta,
                             reject=rej,yaw_deg=np.degrees(np.sqrt(np.mean(e**2))),
                             max_delta=diff,max_vs_native=np.max(abs(out-ref))))
    return info

if __name__=='__main__':
    verify()
    with ProcessPoolExecutor(6) as pool:
        data = [r for part in pool.map(check,product(['M1','M2','M3'],[0.,180.])) for r in part]
    df = pd.DataFrame(data)
    print(df.groupby(['row','world','body'])[['yaw_deg','max_delta','max_vs_native']].agg(['median','max']))
    df.to_csv(E/'conjugacy.csv',index=False,float_format='%.12g')
    verify()
