"""Coordinate, derivative, retraction, and batch-objective checks."""
from smoother import *
from filters import T,replay,retract

def objective(d,R,X):
    # Independent vectorized residual evaluator, including the full cross-covariance.
    n=len(X)-1
    p=X[:,3:6]
    v=X[:,:3]
    inc=SO.from_rotvec((d['U'][:n,:3]-X[:-1,6:9])*DT).as_matrix()
    a=np.einsum('ijk,ik->ij',R[:-1],d['U'][:n,3:]-X[:-1,9:])-9.81*Z
    dr=SO.from_matrix(R[1:]@np.transpose(R[:-1]@inc,(0,2,1))).as_rotvec()
    proc=np.c_[dr,np.diff(v,axis=0)-DT*a,np.diff(p,axis=0)-DT*v[:-1]-.5*DT**2*a,
               np.diff(X[:,6:],axis=0)]
    Y=d['Y'][:d['idx'][n]]
    j=np.searchsorted(d['t'],Y[:,0])
    q=p[j]+v[j]*(Y[:,0:1]-DT*j[:,None])+R[j]@d['l']
    a,b=[np.linalg.norm(q-d['A'][Y[:,i].astype(int)],axis=1) for i in (1,2)]
    meas=b-a-Y[:,3]
    prior=(np.r_[SO.from_matrix(R[0]).as_euler('xyz'),X[0]]-d['base'])/SD
    prior[2]=0.
    return .5*((proc*(proc@W)).sum()+meas@meas/d['r']+prior@prior)

def test_grad(d):
    R,X=seed(d,2.)
    R,X,_=solve(d,spin(R,143.),X)
    cost,_,g=lin(d,R,X,False)
    vals=[]
    for i in range(3):
        perturb=np.zeros_like(g)
        if i==0:
            perturb[0,2]=1.
        elif i==1:
            perturb[:,3:9]=np.sin(np.arange(len(g))[:,None]*DT)
        else:
            perturb[:,9:]=np.cos(np.arange(len(g))[:,None]*DT)
        h=1.e-5
        diff=(objective(d,*plus(R,X,h*perturb))-objective(d,*plus(R,X,-h*perturb)))/(2*h)
        vals.append(abs(diff-np.sum(perturb*g)))
    return abs(cost-objective(d,R,X)),max(vals)

def numerical(d):
    R,x,P=initial(d,170)
    j=448
    U=d['U'][j]
    Rt,xt,F=predict(R,x,U)
    t=d['Y'][j,0]+.012
    y=d['Y'][j]
    H=observation(R,x,y,d['A'],d['l'],t)[1]
    z=np.r_[[.45,-.18,.6],x[:6]*.3,np.zeros(6)]
    G,J,M=retract(R,x,z,1,1)
    def dev(A,v,B,w):
        return np.r_[SO.from_matrix(A@B.T).as_rotvec(),v-w]
    def call(delta):
        A,v,_=retract(R,x,delta,0,0)
        b,u,_=predict(A,v,U)
        r,w,_=retract(R,x,z+delta,1,1)
        return np.r_[dev(b,u,Rt,xt),observation(A,v,y,d['A'],d['l'],t)[0],dev(r,w,G,J)]
    h=1.e-6
    D=np.column_stack([(call(q)-call(-q))/(2*h) for q in np.eye(15)*h])
    return abs(D-np.vstack([F,H,M])).max()

def checks(name):
    d=data(name)
    rows=[]
    cost,grad=test_grad(d)
    fd=numerical(d)
    for arm,other in [('GG','GX'),('EE','GP')]:
        S=SO.from_euler('z',123,degrees=True).as_matrix()
        B=SO.from_rotvec([.4,-.7,1.2]).as_matrix()
        a,v,p=replay(d,180,arm,True)
        for tag,i,j,code in [('world',S,np.eye(3),arm),('body',np.eye(3),B,arm),
                    ('joint',S,B,arm),('propagation',np.eye(3),np.eye(3),other)]:
            b,w,q=replay(d,180,code,True,world=i,body=j)
            rows.append(dict(name=name,arm=arm,kind=tag,state=abs(a-b).max(),cov=abs(p-q).max(),
                        gate=abs(v[:,4]-w[:,4]).sum(),cost_diff=cost,grad_diff=grad,jac=fd))
    return rows

if __name__=='__main__':
    rows=[]
    for n in ['C1','T22','B','M3','C2']:
        rows+=checks(n)
    x=save(rows,'checks')
    print(x.groupby('kind').max(numeric_only=True).to_string())
    assert (x.gate==0).all() and x.state.max()<1.e-5 and x['cov'].max()<1.e-5
    assert x.jac.max()<1.e-7 and x.grad_diff.max()<1.e-4 and x.cost_diff.max()<1.e-7
