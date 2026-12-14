"""Two-packet derivation versus the archived implementation and the existing SE_2(3) kernel."""
from static import OUT, author, degrees, yaw, HERE
import numpy as np
import pandas as pd
import sys

A = np.array([[2.,0.,0.], [-2.,0.,0.], [0.,2.,0.], [0.,-2.,0.]])
target = np.array([.2,.2,0.])
d = np.linalg.norm(target-A,axis=1)
z = np.array([[0.,0.,1.,d[1]-d[0]],[0.,2.,3.,d[3]-d[2]]])
var = .14
P = np.diag([.01**2,.01**2,4., .0001,.0001,.0001, .25,.25,.25, *([1e-10]*6)])


def expected(c,sign):
    # Initial row 2 e_x, conditional second row g e_y. Symmetric under axis exchange.
    u = .5*z[0,3]/(1+var)
    g = 4/np.sqrt(4+u**2)
    h = sign*c*u*g
    S = .25*g**2 + var + 4*h*h
    return np.degrees(4*h*z[1,3]/S), 4-16*h*h/S


def check():
    mod = author()
    table = []
    def record(label, seq, state, cov, c, reject=0):
        obs = degrees(yaw(state)), cov[2,2]
        exp = expected(c, 1 if seq=='xy' else -1)
        assert reject == 0
        np.testing.assert_allclose(obs,exp,atol=1e-9,rtol=1e-9)
        table.append(dict(implementation=label,order=seq, c=c, yaw=obs[0], variance=obs[1],
                          max_error=max(abs(np.array(obs)-exp))))
    for seq,packet in [('xy',z),('yx',z[::-1].copy())]:
        for bridge in [False,True]:
            kf = mod.InEKF(np.eye(5),P.copy(),np.zeros(6))
            kf.t_uv = np.zeros(3)
            kf.w_tdoa = np.array([np.sqrt(var)])
            kf.correct(packet[0,1:], A)
            if bridge:
                kf.predict(np.array([0.,0.,1.,0.,0.,0.]),0.)
            kf.correct(packet[1,1:], A)
            record('author_dt0' if bridge else 'author_stale', seq, kf.X, kf.P, float(bridge), kf.rej_cnt)
    return table, record


if __name__ == '__main__':
    table,record = check()
    if '--author-only' not in sys.argv:
        sys.path.insert(0,str(HERE.parent/'heading_transfer'))
        from absolute import epoch,REMOVE_BP
        for seq,packet in [('xy',z),('yx',z[::-1].copy())]:
            for name,size,mean,reset,c in [('full',1,1,1,.5),('additive',1,0,0,0.),
                                           ('drop_Bp',1,1,REMOVE_BP,0.),('batch',2,1,1,0.)]:
                X,S,b = np.eye(5),P.copy(),np.zeros(6)
                for j in range(0,2,size):
                    X,S,b,k,_ = epoch(X,S,b,packet[j:j+size],A,np.zeros(3),0.,var,mean,reset)
                    assert k==size
                record(name,seq,X,S,c)
        pd.DataFrame(table).to_csv(OUT/'null.csv',index=False)
    print(pd.DataFrame(table).to_string(index=False))
