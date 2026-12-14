"""Exploratory, unpooled: remaining Myhal devices including known B23 from drift_scope."""
from trial import *

def get(name):
    session,n=other[name]
    u,y,x,R,A=cm.my.load(session,n)
    return u[:,:4],u[:,[0,4,5,6]],y,np.c_[x[:,:4],R.as_quat()],A,cm.my.ARM,.025

other={n[0]+s.replace('-',''):(s,n) for s,n in cm.my.RECORDS if n[0]+s.replace('-','') not in OLD+EXTRA}
load=types.FunctionType(cm.data.__wrapped__.__code__,dict(vars(cm),raw=get))
if __name__=='__main__':
    rows=[]
    for name in other:
        d=load(name)
        results=[one(name,d,None,m) for m in ['EE','L','Y','F','G','UT','KG','KA','KS','KN']]
        rows+=results
        print(name,round(results[0]['initial'],2),[r['arm'] for r in results if r['capture']],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'rare.csv',index=False,float_format='%.12g')
