"""Check interpolations at every TDoA time as well as the protocol checkpoints."""
from panel import windows,load,RECORDS,E,np,pd

def support():
    rows=[]
    for s,n in RECORDS:
        _,_,x,_,_=load(s,n)
        for metadata,d in windows(s,n):
            if d is None:
                continue
            start=metadata['start']
            radio=d['radio'][:,0]
            j=np.searchsorted(x[:,0],start+radio)
            gap=x[j,0]-x[j-1,0]
            for end in [.5,5.]:
                v=gap[radio<=end]
                rows.append(dict(session=s,device=n,start=start,time=end,max_gap=v.max(),
                                 gaps_over_limit=sum(v>.1),covered=v.max()<=.1))
    return pd.DataFrame(rows)

if __name__=='__main__':
    a=support()
    a.to_csv(E/'support.csv',index=False,float_format='%.12g')
    print(a.groupby('time').covered.sum())
