"""Odd and even parts, no fitting of any coefficients in either formula."""
from panel import *
def calc(m,d):
    q = d['p0']+d['R0']@ARM
    def point(j):
        _,a,b,y=d['radio'][j]
        l,r=q-d['anchors'][int(a)],q-d['anchors'][int(b)]
        dl,dr=np.linalg.norm(l),np.linalg.norm(r)
        return r/dr-l/dl,y-dr+dl
    (g,z),(h,w)=point(0),point(1)
    s=.01
    beta=abs(yaw(d['R0']))
    t=s*z/(SD2+s*g@g)
    l=t*(g[0]*h[1]-g[1]*h[0])
    C=s*np.eye(3)-s*s*np.outer(g,g)/(SD2+s*g@g)
    a=l/(SD2+h@C@h+l*l)
    o=-a*l*np.sin(beta)
    even=a*(w-t*(np.cos(beta)*(h[:2]@g[:2])+h[2]*g[2]))
    direct = a*(w-t*h@rz(m['yaw0'])@g)
    assert abs(direct-even-np.sign(m['yaw0'])*o)<1.e-10
    return dict(session=m['session'],device=m['device'],start=m['start'],even=np.degrees(even),
                single=np.degrees(direct),pair_odd=np.degrees(o),raw=np.degrees(a*w))

if __name__=='__main__':
    a=pd.DataFrame([calc(m,d) for rec in RECORDS for m,d in windows(*rec) if d is not None])
    data=pd.read_csv(E/'transfer.csv')
    x=data[(data.method=='physical')&data.usable.eq(True)&data.real_accepted.eq(True)&data.mirror_accepted.eq(True)]
    p=a.merge(x,on=['session','device','start'],validate='one_to_one')
    np.testing.assert_allclose(p.pair_odd,p.pred,atol=1.e-9)
    p['both']=(p.toward<0)&(p.toward-2*p.odd>0)
    p['both_pred']=abs(p.even)<-p.pred
    p['null_pred']=0.
    for s in p.session.unique():
        sel=p.session==s
        p.loc[sel,'null_pred']=p.loc[~sel,'odd'].median()
    keep=['session','device','start','yaw0','tilt','pred','odd','single','real_pair','toward',
          'even','both','both_pred','null_pred','raw']
    p[keep].to_csv(E/'pairs.csv',index=False,float_format='%.12g')
    print('n, predict natural sign, actually negative signed innovation, both moved toward zero')
    print(len(p),sum(p.single*p.real_pair>0),sum(p.toward<0),sum(p.both))
    print('single error, zero, odd error, zero, session median')
    for e in [p.single-p.real_pair,p.real_pair,p.pred-p.odd,p.odd,p.null_pred-p.odd]:
        print(abs(e).median(),abs(e).mean())
    print(pd.crosstab(p.both,p.both_pred))
