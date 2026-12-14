"""Prefix experiments. No pose data or outcome inputs."""
from cases import *
import smoother as sm
import hashlib
from scipy.special import logsumexp
from scipy.linalg import cholesky_banded, cho_solve_banded

@c.njit(cache=True,nogil=True)
def diagnostic(R,x,P,U,Y,idx,A,l,r,group):
    # Instrument the frozen recursion with PRE-gate log predictive densities.
    nll = nis = 0.
    for i in range(len(U)):
        if i==25:
            group = 0
        R,x,F = c.predict(R,x,U[i])
        P = F@P@F.T+c.Q
        for m in range(idx[i],idx[i+1]):
            res,h = c.observation(R,x,Y[m],A,l,(i+1)*DT)
            u = P@h
            S = h@u+r
            z = res*res/S
            nis += z
            nll += .5*(z+np.log(S))
            if z>25.:
                continue
            den = h@u+r*max(1.,np.sqrt(z)/2)
            R,x,G = f.retract(R,x,-u*(res/den),group,group)
            P = G@(P-np.outer(u,u)/den)@G.T
            P = .5*(P+P.T)
    return R,x,P,nis,nll

def bank(d):
    rows = []
    for k in range(N):
        a = {}
        for group,suffix in enumerate('EG'):
            state,diag,P = run(d,k,group)
            # Defer the two-second accumulated predictive score to common continuation.
            R,x,Q,nis,nll = diagnostic(*init(d,k),d['U'],d['Y'],d['idx'],d['A'],d['l'],d['r'],group)
            err = np.max(abs(np.r_[R.ravel(),x]-state[-1]))
            assert max(err,np.abs(Q-P).max(),abs(nis-diag[:,3].sum())/(1+nis)) < 1e-8
            a.update({'yaw'+suffix:np.arctan2(R[1,0],R[0,0]),'var'+suffix:P[2,2],
                      'nis'+suffix:nis,'nll'+suffix:nll,'reject'+suffix:diag[:,4].sum(),
                      'check'+suffix:err})
        rows.append(dict(**meta(d['name']),t=len(d['U'])*DT,k=k,**a))
    return pd.DataFrame(rows)

def profile(d):
    R,X = sm.seed(d,len(d['U'])*DT)  # d already truncated physically
    angles = d['base'][2]+np.arange(N)*2*np.pi/N
    seeds = [sm.solve(d,sm.spin(R,np.degrees(a)),X) for a in angles]
    rr,xx,_ = min(seeds,key=lambda x:x[2]['cost'])
    rows = []
    for k,a in enumerate(angles):
        q = sm.solve(d,sm.spin(rr,np.degrees(a)),xx)
        A,B,info = min([seeds[k],q],key=lambda x:x[2]['cost'])
        _,H,_ = sm.lin(d,A,B,True)
        L = cholesky_banded(H.T,lower=True)
        # Fixed yaw is a dummy unit pivot. Project world tangent to current Euler yaw.
        h = np.zeros(len(H))
        v = A[-1,:,0]
        h[-15:-12] = [-v[0]*v[2]/(v[0]**2+v[1]**2),-v[1]*v[2]/(v[0]**2+v[1]**2),1.]
        var = h@cho_solve_banded((L,True),h)
        rows.append(dict(**meta(d['name']),t=len(d['U'])*DT,k=k,init=c.wrap(a),
                         end=np.arctan2(v[1],v[0]),var=var,cost=info['cost'],dec=info['dec'],
                         ok=info['converged'],gap=abs(seeds[k][2]['cost']-q[2]['cost']),
                         logvol=-np.log(L[0]).sum()))
    return pd.DataFrame(rows),np.arctan2(R[-1,1,0],R[-1,0,0])

def summary(b,p,gyro):
    w = -p.cost.to_numpy()
    u = w+p.logvol.to_numpy()
    moment = lambda x,y: np.exp(x-logsumexp(x))@np.exp(1j*y.to_numpy())
    m = moment(u,p.end+1j*.5*p['var'])
    raw = moment(w,p.end)
    first = moment(u,p.init)
    e,g = np.exp(1j*b.yawE.to_numpy()),np.exp(1j*b.yawG.to_numpy())
    z = (g*e.conj()).mean()
    out = dict(**meta(b.name[0]),t=b.t[0],D=np.angle(z),rho=abs(z),conc=abs(g.mean())-abs(e.mean()),
               ceiling=abs((g-e).mean()),gyro=gyro,lap=np.angle(m),strength=abs(m),init=np.angle(first),
               init_strength=abs(first),plain=np.angle(raw),profile_range=w.max()-w.min(),
               nfail=(~p.ok).sum(),worst=p.gap.max())
    b['gyro'] = ((g-e)*np.exp(-1j*gyro)).real
    b['lap'] = ((g-e)*np.conj(m)).real
    b['plain'] = ((g-e)*np.conj(raw)).real
    b['P'] = b.varE-b.varG
    b['NIS'] = b.nisE-b.nisG
    b['NLL'] = b.nllE-b.nllG
    for col in ['P','NIS','NLL','gyro','lap','plain']:
        out['d'+col] = b[col].mean()
    out['mix'] = logsumexp(-b.nllG)-logsumexp(-b.nllE)
    return out

def case(name):
    inputs = raw_sensors(name)
    a,b,p = [],[],[]
    for n in (25,100):
        d = data(name,n,inputs)
        q = bank(d)
        prof,gyro = profile(d)
        a.append(summary(q,prof,gyro))
        b.append(q)
        p.append(prof)
    return a,pd.concat(b),pd.concat(p)

def digest():
    for s in ['protocol.md','cases.py','predict.py','evidence/streams.csv','evidence/predictions.csv',
              'evidence/branches.csv','evidence/profile.csv']:
        yield hashlib.sha256((HERE/s).read_bytes().replace(b'\r\n',b'\n')).hexdigest()+'  '+s

if __name__=='__main__':
    a,b,p = zip(*each(case))
    pred = save([r for x in a for r in x],'predictions')
    save(pd.concat(b),'branches')
    save(pd.concat(p),'profile')
    (E/'freeze.sha256').write_text('\n'.join(digest())+'\n',encoding='utf8')
    print(pred.groupby(['domain','t'])[['rho','strength','ceiling','nfail']].mean())
