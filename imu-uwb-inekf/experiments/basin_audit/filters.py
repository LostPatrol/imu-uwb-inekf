"""Matched additive and group retractions. All gains exposed in one physical tangent."""
from common import *
import time
from concurrent.futures import ThreadPoolExecutor

@njit(cache=True)
def T(x,sign):
    M=np.eye(15)
    M[3:6,:3]=sign*sk(x[:3])
    M[6:9,:3]=sign*sk(x[3:6])
    return M

@njit(cache=True)
def retract(R,x,z,mean,reset):
    D,j=rot(z[:3])
    y=x+z[3:]
    H=np.eye(15)
    H[:3,:3]=j.T
    if mean or reset==1:
        w=y.copy()
        w[:6]=x[:6]+np.concatenate((j.T@z[3:6],j.T@z[6:9]))
        if reset==1:
            M=T(x,1.)
            H=T(w,-1.)@k.reset_jacobian(M@z)@M
        if mean:
            y=w
    if reset==2:
        H=T(y,-1.)@T(x,1.)
    return D@R,y,H

@njit(cache=True,nogil=True)
def run(R,x,P,U,Y,idx,A,l,r,mean,reset,group_predict,guard,switch=-1,after_mean=-1,after_reset=-1):
    N=len(U)
    state=np.empty((N+1,21))
    diag=np.zeros((N+1,8))
    state[0,:9]=R.flatten()
    state[0,9:]=x
    diag[0,0]=np.sqrt(P[2,2])
    diag[0,1]=np.sqrt(1./np.linalg.inv(P)[2,2])
    for i in range(N):
        if i==switch:
            mean,reset=after_mean,after_reset
        old=x
        R,x,F=predict(R,x,U[i])
        if group_predict:
            # Direct linearization of the group error, independent of mapping F.
            L=np.eye(15)
            L[:3,9:12]=F[:3,9:12]
            L[3:6,:3]=sk(-9.81*Z)*DT
            L[6:9,:3]=sk(-9.81*Z)*(.5*DT**2)
            L[6:9,3:6]=np.eye(3)*DT
            L[3:6,9:12]=sk(x[:3])@F[:3,9:12].copy()
            L[6:9,9:12]=sk(x[3:6])@F[:3,9:12].copy()
            L[3:9,12:15]=F[3:9,12:15]
            M=T(old,1.)
            C=T(x,1.)
            D=T(x,-1.)
            Pg=M@P@M.T
            P=D@(L@Pg@L.T+C@Q@C.T)@D.T
        else:
            P=F@P@F.T+Q
        for m in range(idx[i],idx[i+1]):
            f,H=observation(R,x,Y[m],A,l,(i+1)*DT)
            u=P@H
            nis=f*f/(H@u+r)
            diag[i+1,2]+=1.
            diag[i+1,3]+=nis
            if guard and nis>25.:
                diag[i+1,4]+=1.
                continue
            den=H@u+r*(max(1.,np.sqrt(nis)/2) if guard else 1.)
            z=-u*(f/den)
            diag[i+1,5]+=abs(u[2]/den)
            diag[i+1,6]+=z[2]
            diag[i+1,7]+=abs(z[2])
            R,x,G=retract(R,x,z,mean,reset)
            P=G@(P-np.outer(u,u)/den)@G.T
            P=.5*(P+P.T)
        if not np.isfinite(P).all() or not np.isfinite(x).all() or np.linalg.norm(x[3:6])>1.e3:
            state[i+1:]=np.nan
            return state,diag,P
        diag[i+1,0]=np.sqrt(max(P[2,2],0.))
        diag[i+1,1]=np.sqrt(max(0.,1./np.linalg.inv(P)[2,2]))
        state[i+1,:9]=R.flatten()
        state[i+1,9:]=x
    return state,diag,P

ARMS=dict(EE=(0,0,False),GE=(1,0,False),EG=(0,1,False),GG=(1,1,True),
          GN=(1,2,True),GP=(0,0,True),GX=(1,1,False))
def replay(d,angle,arm,guard=False,sd=2.,legacy=False,world=None,body=None):
    R,x,P=initial(d,angle,sd)
    if legacy:
        P=T(x,-1.)@np.diag(np.array([.01,.01,1.,.01,.01,.01,.1,.1,.1]+[1.e-6]*3+[1.e-4]*3)**2)@T(x,-1.).T
    U,A,l=d['U'],d['A'],d['l']
    if world is not None:
        S,B=world,body
        D=np.zeros((15,15))
        for i,V in enumerate([S,S,S,B,B]):
            D[3*i:3*i+3,3*i:3*i+3]=V
        R,x,P=S@R@B.T,D[3:,3:]@x,D@P@D.T
        U,A,l=np.c_[U[:,:3]@B.T,U[:,3:]@B.T],A@S.T,B@l
        A,U=np.ascontiguousarray(A),np.ascontiguousarray(U)
    state,diagnostics,P=run(R,x,P,U,d['Y'],d['idx'],A,l,d['r'],*ARMS[arm],guard)
    if world is not None:
        state[:,:9]=(S.T@state[:,:9].reshape(-1,3,3)@B).reshape(-1,9)
        state[:,9:]=state[:,9:]@D[3:,3:]
        P=D.T@P@D
    return state,diagnostics,P

def assess(d,state):
    yaw=np.degrees(wrap(np.arctan2(state[:,3],state[:,0])-d['yaw']))
    xy=np.linalg.norm(state[:,12:14]-d['pos'][:,:2],axis=1)
    good=(abs(yaw)<=15.)&(xy<=.2)
    ids=np.flatnonzero(np.convolve(good,np.ones(101),mode='valid')==101)
    rms=lambda x: np.sqrt(np.mean(x[-250:]**2))
    abort=not np.isfinite(state).all()
    return dict(initial=yaw[0],capture=bool(len(ids)),delay=(ids[0]+100)*DT if len(ids) else 20.,
        J=good[250:].mean(),tail_yaw=rms(yaw),tail_xy=rms(xy),fail=abort or rms(yaw)>30 or rms(xy)>.5,
        diverged=abort or xy.max()>10,abort=abort,xymax=np.nanmax(xy),final=yaw[-1])

def case(name):
    d=data(name)
    rows,trace=[],[]
    for a in [None]+ANGLES:
        for guard in [False,True]:
            for arm in ['EE','GE','EG','GG','GN']:
                out,g,_=replay(d,a,arm,guard)
                score=assess(d,out)
                meta=dict(name=name,angle='natural' if a is None else str(a),arm=arm,guard=int(guard))
                rows.append(dict(**meta,**score,rejected=g[:,4].sum(),radio=len(d['Y'])))
                if arm in ['EE','GG','GN'] and a in [None,150,170,-150,-170,180,0]:
                    for i in range(0,len(out),25):
                        block=g[max(0,i-24):i+1]
                        n,nis,rej,gain,step,mag=block[:,2:].sum(axis=0)
                        trace.append(dict(**meta,t=i*DT,yaw=np.degrees(wrap(np.arctan2(out[i,3],out[i,0])-d['yaw'][i])),
                            xy=np.linalg.norm(out[i,12:14]-d['pos'][i,:2]),sd=np.degrees(g[i,0]),
                            conditional=np.degrees(g[i,1]),gain=gain/max(n-rej,1),nis=nis/max(n,1),
                            packets=n,reject=rej,signed=np.degrees(step),magnitude=np.degrees(mag),
                            motion=np.linalg.norm(d['pos'][i,:2]-d['pos'][0,:2])))
    return rows,trace

if __name__=='__main__':
    t=time.monotonic()
    print(assess(data('C1'),replay(data('C1'),180,'GG')[0]),time.monotonic()-t,flush=True)
    split=sys.argv[1]
    if split=='warm':
        sys.exit()
    rows,trace=[],[]
    with ThreadPoolExecutor(5) as pool:
        for r,g in pool.map(case,DEV if split=='dev' else HOLD):
            print(r[0]['name'],round(time.monotonic()-t,1),flush=True)
            rows.extend(r)
            trace.extend(g)
    save(trace,'trace_'+split)
    tab=save(rows,'online_'+split)
    print(tab[tab.angle.isin(['150','170','180','-150','-170'])].groupby(['name','guard','arm']).capture.mean().unstack())
