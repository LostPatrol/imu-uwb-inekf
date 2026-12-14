from filters import *
NEW=[f'U{i}{j}' for i in range(1,5) for j in (2,3)]

def run_case(name):
    d=data(name)
    rows=[]
    for a in [None]+ANGLES[:-2]:
        for arm in ['EE','GG']:
            x,diag,_=replay(d,a,arm,True)
            yaw=np.arctan2(x[25,3],x[25,0])
            rows.append(dict(name=name,angle='natural' if a is None else str(a),arm=arm,yaw05=np.degrees(yaw),
                    sd05=np.degrees(diag[25,0]),rejected=diag[:,4].sum(),**assess(d,x)))
    return rows

def comparison(df):
    rows=[]
    for name,q in df.groupby('name'):
        a=q[q.arm=='EE'].set_index('angle')
        b=q[q.arm=='GG'].set_index('angle')
        D=wrap(np.radians(b.yaw05['natural']-a.yaw05['natural']))
        shift=int(np.round(np.degrees(D)/30.))
        for deg in ANGLES[:-2]:
            z=str(deg)
            ref=str((deg+shift*30+150)%360-150)
            delta=wrap(np.radians(b.yaw05[z]-a.yaw05[z]))
            win=np.cos(np.radians(deg)+D)>np.cos(np.radians(deg))
            rows.append(dict(name=name,angle=deg,D=np.degrees(D),actual=np.degrees(delta),
                err=abs(np.degrees(wrap(delta-D))),base=abs(np.degrees(delta)),
                winner='same' if b.capture[z]==a.capture[z] else ('GG' if b.capture[z] else 'EE'),
                predict='GG' if win else 'EE',cap_E=a.capture[z],cap_G=b.capture[z],
                shift_miss=int(a.capture[ref]!=b.capture[z]),original_miss=int(a.capture[z]!=b.capture[z])))
    return save(rows,'shift_predictions')

if __name__=='__main__':
    rows=[]
    t=time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for part in pool.map(run_case,NEW):
            rows.extend(part)
            print(part[0]['name'],time.monotonic()-t,flush=True)
    df=save(rows,'shift_panel')
    x=comparison(df)
    print(pd.crosstab(x.winner,x.predict))
    print(x.groupby('name').agg(dict(D='first',err='median',base='median',cap_E='sum',cap_G='sum',
                                        shift_miss='sum',original_miss='sum')).round(2))
