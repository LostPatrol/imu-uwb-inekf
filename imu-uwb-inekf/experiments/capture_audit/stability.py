"""Horizontal sensitivity with attitude frozen. Only a diagnostic, no flight estimates."""
from mechanism import DATA,E,read,f,rz,np,pd
from kernels import njit

@njit(cache=True)
def transition(g,Q):
    V = np.eye(2)*.01
    F = np.eye(2)
    for direction in g:
        v = direction.copy()
        u = Q@v
        K = V@u/(.13+u@V@u)
        F = (np.eye(2)-np.outer(K,v))@F
        V = V-np.outer(K,u@V)
    return F

def panel(path):
    d = read(path)
    q = d['p0']+d['R0']@f.LEVER
    t,rr = d['t'],d['rr']
    j = rr[:len(t)-1][t[1:]<=.5]
    p = d['radio'][j[j>=0]]
    def gradients(index):
        v = q-d['anchors'][p[:,index].astype(int)]
        return v/np.linalg.norm(v,axis=1)[:,None]
    G = np.ascontiguousarray((gradients(2)-gradients(1))[:,:2])
    cycle = G[:8]
    assert np.linalg.matrix_rank(cycle)==2
    rows = []
    for b in [0,30,60,90,120,150,180]:
        R = rz(b)[:2,:2].copy()
        T = transition(G,R)
        vals = np.linalg.svd(T,compute_uv=False)
        # Repeated first eight directions test only the asymptotic formula.
        A = transition(np.tile(cycle,(1000,1)),R)
        B = transition(np.tile(cycle,(2000,1)),R)
        rows.append(dict(name=path.stem,beta=b,n=len(G),min_sv=vals[1],max_sv=vals[0],
                         slope=np.log2(np.linalg.norm(B)/np.linalg.norm(A)),
                         exact=-R[0,0],condition=np.linalg.cond(cycle.T@cycle)))
    return rows

def verify_pair():
    # Arbitrary directions and arbitrary residuals. Direct group Joseph update
    # for the affine measurement model, compared with the closed form.
    gen = np.random.default_rng(101)
    J = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,0.]])
    errors = []
    for _ in range(500):
        g,h,p = gen.normal(size=(3,3))
        z,w = gen.normal(size=2)
        angle = gen.uniform(0.,180.)
        s,a,r = 10**gen.uniform(-1.5,1.,3)
        v = s*z/(r+s*g@g)
        C = s*np.eye(3)-s*s*np.outer(g,g)/(r+s*g@g)
        l = v*h@J@g
        theory = -a*l*l*np.sin(np.radians(angle))/(r+h@C@h+a*l*l)
        increments = []
        for b in [angle,-angle]:
            R = rz(b)
            L = np.eye(4)
            L[1:,0] = -J@p
            P = L@np.diag([a,s,s,s])@L.T
            def update(V,y,fpos,res):
                H = R@fpos
                H = np.r_[H@J@y,H]
                K = V@H/(H@V@H+r)
                M = np.eye(4)-np.outer(K,H)
                return M@V@M.T+r*np.outer(K,K),K*res
            P,dx = update(P,p,g,z)
            assert abs(dx[0])<1.e-10
            _,dy = update(P,p+dx[1:],h,w-h@dx[1:])
            increments.append(dy[0])
        errors.append(abs(.5*(increments[0]-increments[1])-theory))
    print('500 affine tests max error',max(errors))
    assert max(errors)<1.e-10

if __name__=='__main__':
    verify_pair()
    df = pd.DataFrame([x for path in sorted((DATA/'csv-data').glob('const*/*tdoa2*.csv')) for x in panel(path)])
    print(df.groupby('beta')[['min_sv','max_sv','slope','exact']].agg(['min','median','max']).round(3).to_string())
    df.to_csv(E/'stability.csv',index=False,float_format='%.12g')
