"""Along-path position derivative conditional on each realized gain and attitude."""
from panel import *
from transfer import evaluate

@njit(cache=True)
def track(t,ii,rr,U,Y,A,X,P):
    last=0.
    b=np.zeros(6)
    Xh,Ph=X.copy(),P.copy()
    F=np.eye(3)
    B=np.eye(3)
    Fh=F.copy()
    Bh=B.copy()
    logarea=logh=0.
    out=np.zeros((len(t)-1,14))
    for k in range(len(t)-1):
        i,j=ii[k],rr[k]
        if i>=0:
            Xh,Ph=f.predict(X,P,b,U[i,1:],t[k+1]-last)
            X,P=Xh,Ph
            last=t[k+1]
            if Xh[2,4]==0.:
                F[2]=0.
                B[2]=0.
                logarea=-np.inf
            Fh,Bh,logh=F.copy(),B.copy(),logarea
        if j>=0:
            X,P,b,ok=f.correction(Xh,Ph,b,Y[j,1:],A,SD2,0,0,ARM)
            F,B,logarea=Fh.copy(),Bh.copy(),logh
            if ok:
                r=Xh[:3,:3].copy()
                q=Xh[:3,4]+r@ARM
                a,bid,y=Y[j,1:]
                d1=q-A[int(a)]
                d2=q-A[int(bid)]
                g=d2/np.sqrt(d2@d2)-d1/np.sqrt(d1@d1)
                M=np.zeros((3,15))
                M[:,:3]=-f.wedge(Xh[:3,4])
                M[:,6:9]=np.eye(3)
                u=r@g
                V=M@Ph@M.T
                d=V@u/(SD2+u@V@u)
                O=X[:3,:3].copy()@r.T
                F=O@(np.eye(3)-np.outer(d,g))@Fh
                # Independent algebraic check from the derivative at the output point
                xi=Ph@(M.T@u)/(SD2+u@V@u)
                h=f.wedge(xi[:3])@X[:3,4].copy()+xi[6:9]
                B=(O-np.outer(h,g))@Bh
                logarea=logh+np.log(abs(1.-g@d))
                out[k,11]=abs(1.-g@d)
                out[k,12]=np.max(np.abs(O@d-h))
            else:
                out[k,11]=-1.
        out[k,0:9]=F.flatten()
        out[k,9]=np.arctan2(X[1,0],X[0,0])
        out[k,10]=logarea
        out[k,13]=np.max(np.abs(B-F))/max(1.,np.max(np.abs(F)))
    return out

def worker(rec):
    rows=[]
    for m,d in windows(*rec):
        if not d:
            continue
        X,P,A=setup(d,0.,'physical')
        t=d['t'][1:]
        out=track(d['t'],d['ii'],d['rr'],d['imu'],d['radio'],A,X,P)
        ref=evaluate(d,0.,'physical')
        assert np.max(abs(out[np.searchsorted(t,TICKS,side='right')-1,9]-ref[2]))<1.e-7
        for s in [.5,5.]:
            n=np.searchsorted(t,s,side='right')
            F=out[n-1,:9].reshape(3,3)
            a,b=np.linalg.svd(F[:2,:2],compute_uv=False)
            update=out[:n,11]
            rows.append(dict(session=m['session'],device=m['device'],start=m['start'],time=s,
                 conditional=a,minimum=b,logdet=out[n-1,10],yaw_deg=np.degrees(out[n-1,9]),
                 negative_cos=np.mean(np.cos(out[:n,9])<0.),expanding=sum(update>1.),
                 accepted=sum(update>0.),max_step_diff=out[:n,12].max(),max_product_diff=out[:n,13].max()))
        if rec==('2-3','Batman') and m['first']:
            F=out[:,:9].reshape(-1,3,3)[:,:2,:2]
            v=np.linalg.svd(F,compute_uv=False)
            trace=pd.DataFrame(dict(t=t,yaw_deg=np.degrees(out[:,9]),maximum=v[:,0],
                      minimum=v[:,1],logdet=out[:,10],det_factor=out[:,11]))
            trace.to_csv(E/'case_trace.csv',index=False,float_format='%.12g')
    return rows

if __name__=='__main__':
    print(worker(RECORDS[0])[0])
    execute(worker,'conditional')
