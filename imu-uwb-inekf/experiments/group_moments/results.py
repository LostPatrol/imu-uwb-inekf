from trial import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def panel():
    def read(p,q):
        return pd.read_csv(p/(q+'.csv'),dtype={'angle':str})
    tab=pd.concat([read(OUT,q) for q in ('new','old','integrate','sensitivity','conditional','ukf_new','ukf_old')])
    prev=D.parent/'output_lift/evidence'
    base=D.parent/'basin_audit/evidence'
    t=pd.concat([read(prev,x) for x in ['natural','circle','transfer']])
    t=t[((t.arm=='F')&(t.steps==1000))|(t.arm=='L')]
    a=read(base,'online_hold')
    ee=pd.concat([a[a.guard==1],read(base,'shift_panel')])
    ee=ee[(ee.arm=='EE')&(~ee.angle.isin(['170','-170']))]
    cols='name angle arm capture J delay diverged abort fail initial'.split()
    df=pd.concat([x[cols] for x in (tab,t,ee)],ignore_index=True)
    assert not df.duplicated(['name','angle','arm']).any()
    assert set(df.name)==set(OLD+EXTRA)
    assert df.groupby(['name','arm']).size().eq(13).all()
    df['panel']=np.where(df.name.isin(OLD),'old','new')
    df['group']=df.name.str[0]
    df['start']=np.where(df.angle=='natural','nat','circle')
    assert df.groupby(['panel','arm']).size().eq(260).all()
    return df

def summarize(df):
    rows=[]
    for armkey in ['panel','group']:
        for (p,key),v in df.groupby([armkey,'start']):
            for arm,b in v.groupby('arm'):
                r=dict(panel=p,start=key,arm=arm,n=len(b),success=b.capture.sum(),J=b.J.mean(),delay=b.delay.mean(),
                       div=b.diverged.sum(),abort=b.abort.sum(),bad_tail=b.fail.sum())
                for ref in ['EE','KA','L','Y']:
                    delta=b.set_index(['name','angle']).capture.astype(int)-v[v.arm==ref].set_index(['name','angle']).capture.astype(int)
                    assert delta.notna().all()
                    d=delta.groupby(level=0).mean()
                    r.update({ref+k:v for k,v in [('gain',(delta>0).sum()),('loss',(delta<0).sum()),
                             ('winrec',(d>0).sum()),('loserec',(d<0).sum()),
                             ('minLOO',(d.sum()-d.max())/(len(d)-1)),('maxLOO',(d.sum()-d.min())/(len(d)-1))]})
                rows.append(r)
    s=pd.DataFrame(rows)
    s.to_csv(OUT/'summary.csv',index=False,float_format='%.11g')
    df.groupby(['panel','start','name','arm']).agg(dict(capture='sum',J='mean',delay='mean',diverged='sum')).to_csv(OUT/'record.csv')
    for p in ['old','new']:
        print(p,s[s.panel==p].pivot(index='arm',columns='start',values='success'))
    print(s[(s.start=='circle')&s.arm.isin(['Y','KA','L','F','EE','C5','C9'])&(s.panel=='new')].round(3).to_string(index=False))
    print(s[(s.start=='circle')&(~s.panel.isin(['new','old']))].pivot(index='arm',columns='panel',values='success'))
    return s

def draw(s,df):
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.unicode_minus':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.5),gridspec_kw={'width_ratios':[1.05,1]})
    arms=['EE','KA','L','KG','UT','Y','F','C5','C9']
    for i,(panel,label,color) in enumerate([('old','前轮 20 条','#8397ad'),('new','追加 20 条','#007970')]):
        x=s[(s.panel==panel)&(s.start=='circle')].set_index('arm').loc[arms]
        pos=np.arange(len(x))+(i-.5)*.36
        ax.barh(pos,x.success,height=.33,color=color,label=label)
        for y,n in zip(pos,x.success):
            ax.text(n+2,y,str(n),va='center',size=8,color=color)
    ax.set_yticks(np.arange(len(arms)),['匹配 ESKF','加性 UKF','一阶群','群 UKF','观测 UT','解析竖轴','完整积分','条件 5 点','条件 9 点'])
    ax.set_xlim(0,188)
    ax.invert_yaxis()
    ax.legend(loc='lower left',ncol=2,bbox_to_anchor=(0,-.22),frameon=False)
    ax.set_title('全圆成功格数（每组 240 格）',loc='left',pad=12)
    bx.set_title('追加记录中，解析竖轴相对加性 UKF 的净增格数',fontsize=11,loc='left',pad=12)
    y=df[(df.start=='circle')&(df.panel=='new')].groupby(['name','arm']).capture.sum().unstack().loc[EXTRA]
    diff=y.Y-y.KA
    colors=np.where(diff>0,'#007970',np.where(diff<0,'#b14c2a','#8397ad'))
    bx.barh(range(len(y)),diff,color=colors)
    bx.scatter(diff,range(len(y)),s=14,c=colors)
    bx.set_yticks(range(len(y)),y.index,fontsize=8)
    bx.axvline(0,color='#526982',lw=.7)
    for loc in [7.5,14.5]:
        bx.axhline(loc,color='#b7c9d3',lw=.9)
    bx.invert_yaxis()
    for p in [ax,bx]:
        p.grid(axis='x',alpha=.2)
        p.set_axisbelow(True)
        p.spines[['left','right','top','bottom']].set_visible(False)
        p.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(D.parents[2]/'tex/group_moments/test.png',dpi=180,bbox_inches='tight')
if __name__=='__main__':
    df=panel()
    s=summarize(df)
    draw(s,df)
