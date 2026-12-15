"""Post-hoc checks. Mixed retractions/resets are deliberately inconsistent interventions."""
from replay import *

def positions(d,bg):
    # Fix the physical initial pose and accelerometer bias across perturbations.
    # The norm cancels any shared initial rotation, velocity, position and gravity.
    u=d.avg
    C,D=chain(u,bg)
    w=.5*dt*(u[:,3:]-bg)
    M=C[:-1]@exp(w)
    E=D[:-1]-.5*dt*C[:-1]@jl(w)
    F=mv(M,u[:,:3])
    return integrate(F)[0][-1],integrate(-hat(F)@E)[0][-1]

def one_check(row):
    d=load(row['name'])
    runs=[]
    for i,j,freeze in [(0,3,False),(3,0,False),(0,1,False),(1,0,False),(1,3,False),(3,1,False),
                       (0,0,True),(1,1,True),(2,2,True),(3,3,True)]:
        z=replay(d,row,'history',i,freeze,j)
        z.update(arm=['E','SE','TFG','TG'][i],freeze=freeze)
        runs.append(z)
    p,A=positions(d,d.history)
    pos=[]
    for src in ['near','zero','joint']:
        bg=getattr(d,src,None) if src!='joint' else row[['bgx','bgy','bgz']].to_numpy(float)
        delta=positions(d,bg)[0]-p
        pos.append(dict(name=d.name,site=d.site,source=src,change=np.linalg.norm(delta),
                        remainder=np.linalg.norm(delta-A@(bg-d.history))))
    return runs,pos

if __name__=='__main__':
    rows=[r for _,r in pd.read_csv(OUT/'batch.csv').query("source=='joint'").iterrows()]
    with ThreadPoolExecutor(4) as pool:
        results=list(pool.map(one_check,rows))
    for table,fn in zip(zip(*results),['ablation','position_change']):
        df=pd.DataFrame(sum(table,[]))
        df.to_csv(OUT/(fn+'.csv'),index=False,float_format='%.13g')
    print(df.groupby(['site','source'])[['change','remainder']].median())
