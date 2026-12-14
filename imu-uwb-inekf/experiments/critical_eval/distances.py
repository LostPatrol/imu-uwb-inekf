"""Marginal observation laws, conditional on the same archived priors; no filter changes."""
from grid_check import *
import numpy as np
from probe import snapshots
from trial import initial,DT,sk
from scipy.special import ndtri
from scipy.stats import qmc
from scipy.spatial.transform import Rotation
from scipy.integrate import quad

def weights(sd):
    def integral(f):
        return quad(lambda t:np.sqrt(2/np.pi)*np.exp(-.5*t*t)*f(t*sd),0,12,
                    points=[2*np.pi*k/sd for k in range(1,7) if 2*np.pi*k/sd<12],epsabs=1e-13)[0]
    a,b,c=[integral(lambda x:abs(np.sinc(x/(2*np.pi)))**n) for n in (1,2,4)]
    return dict(sd=sd,energy=b,horizontal=np.sqrt(b),
        excess_kurtosis=3*(c/(b*b)-1),paired=np.sqrt(1+b-2*integral(lambda x:np.sinc(x/np.pi))),
        matched_yaw=np.sqrt(1+b-2*a),after_scale=np.sqrt(2-2*a/np.sqrt(b)))

def sample(d,row,z):
    i,m=row[:2].astype(int)
    R,x,P=row[2:11].reshape(3,3),row[11:23],row[23:].reshape(15,15)
    pkt=d['Y'][m]
    lag=pkt[0]-(i+1)*DT
    # Same six physical components; biases already marginalized.
    T=np.zeros((6,15))
    T[:3,:3]=np.eye(3)
    T[3:,3:6]=lag*np.eye(3)
    T[3:,6:9]=np.eye(3)
    e=z[:,:6]@np.linalg.cholesky(T@P@T.T).T
    p,t=e[:,:3],e[:,3:]
    theta=np.linalg.norm(p,axis=1)[:,None]
    arm=R@d['l']
    q=x[3:6]+lag*x[:3]+Rotation.from_rotvec(p).apply(arm)
    cross=np.cross(p,t)
    displacement=t+.5*np.sinc(theta/(2*np.pi))**2*cross+((1-np.sinc(theta/np.pi))/theta**2)*np.cross(p,cross)
    A,B=d['A'][pkt[1:3].astype(int)]
    def h(delta):
        point=q+delta
        return np.linalg.norm(point-B,axis=1)-np.linalg.norm(point-A,axis=1)
    sd=np.sqrt(d['r'])
    add,grp=h(t)/sd,h(displacement)/sd
    a,g=add+z[:,6],grp+z[:,6]
    return add,grp,a,g

def distances(n):
    d=data(n)
    rows=[]
    for angle in [None,180]:
        ss=snapshots(*initial(d,angle),*(d[k] for k in ['U','Y','idx','A','l','r']))
        for j,row in enumerate(ss):
            i,m=row[:2].astype(int)
            out=dict(name=n,angle=angle or 'natural',slot=j,packet=m,t=d['Y'][m,0],sd=np.sqrt(row[23:].reshape(15,15)[2,2]))
            draws=large if j==0 else small
            rms=lambda x:np.sqrt(np.mean(x*x))
            first=None
            for rep,z in enumerate(draws):
                a,g,an,gn=sample(d,row,z)
                va,vg,na,ng=map(np.sort,(a,g,an,gn))
                k=str(rep)
                out.update({'paired'+k:rms(a-g),'marginal'+k:rms(va-vg),'noisy'+k:rms(na-ng),
                            'mean_diff'+k:g.mean()-a.mean(),'std_diff'+k:g.std()-a.std()})
                if rep==0:
                    first=(va,vg,na,ng)
                else:
                    out.update(repeat=max(rms(va-first[0]),rms(vg-first[1])),
                               noisy_repeat=max(rms(na-first[2]),rms(ng-first[3])))
            rows.append(out)
    print(n,round(time.monotonic()-tick,1),flush=True)
    return rows

if __name__=='__main__':
    pd.DataFrame([weights(s) for s in (1.,2.,np.pi)]).to_csv(OUT/'exact.csv',index=False)
    large=[ndtri(qmc.Sobol(7,scramble=True,seed=k).random_base2(17)) for k in (91,402)]
    small=[z[:16384] for z in large]
    tick=time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        df=pd.DataFrame(sum(pool.map(distances,OLD+EXTRA),[]))
    assert len(df)==560 and (df.marginal0<=df.paired0+1e-12).all()
    df.to_csv(OUT/'law.csv',index=False,float_format='%.12g')
    print(df.groupby(df.slot==0)[['paired0','marginal0','noisy0','repeat','noisy_repeat']].median())
