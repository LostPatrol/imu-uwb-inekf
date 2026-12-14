from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
out=root/'evidence'
old=root.parent/'basin_audit/evidence'
def read(file):
    return pd.read_csv(out/(file+'.csv'),dtype={'angle':str})
def merge():
    main=pd.concat([read(s) for s in ['natural','circle']])
    high=pd.concat([read(s) for s in ['natural_check','circle_check']])
    ctl=read('controls')
    add=read('transfer')
    cross=read('cross')
    fine=cross[cross.arm=='F']
    low=(add.arm=='F')&(add.steps==1000)
    compare=add[low].merge(fine,on=['name','angle','arm'],suffixes=['','H'],validate='1:1')
    assert len(compare)==104
    print('transfer flips, max J',sum(compare.capture!=compare.captureH),abs(compare.J-compare.JH).max())
    add=pd.concat([add[~low],cross])
    check=main[main.arm!='L'].merge(high,on=['name','angle','arm'],suffixes=['','H'],validate='1:1')
    assert len(check)==468
    check['flips']=(check.capture!=check.captureH)
    check['dJ']=abs(check.J-check.JH)
    check.groupby('arm').agg(n=('J','size'),flips=('flips','sum'),maxJ=('dJ','max'),meanJ=('dJ','mean')).to_csv(out/'order.csv')
    a=pd.read_csv(old/'online_hold.csv',dtype={'angle':str})
    b=pd.read_csv(old/'shift_panel.csv',dtype={'angle':str})
    a=a[(a.guard==1)&(~a.angle.isin(['170','-170']))]
    arch=pd.concat([a,b])
    dat=pd.concat([main[main.arm=='L'],high,ctl,add],ignore_index=True)
    keys=['name','angle']
    test=dat[dat.arm=='L'].merge(arch[arch.arm=='GG'],on=keys,validate='1:1',suffixes=['','0'])
    assert len(test)==260 and (test.capture==test.capture0).all() and (abs(test.J-test.J0)<1e-8).all()
    dat.loc[dat.steps==25,'arm']='early'
    dat=pd.concat([dat,arch[arch.arm=='EE']],ignore_index=True)
    assert len(dat)==12*13*9+8*13*7
    assert not dat.duplicated(keys+['arm']).any()
    dat['sample']=dat.name.str[0]
    dat['start']=np.where(dat.angle=='natural','natural','circle')
    return dat
def summary(dat):
    rows=[]
    for pos,x in [('main',dat[dat['sample']!='U'])]+list(dat.groupby('sample')):
        for start,z in x.groupby('start'):
            for target in ['L','EE']:
                base=z[z.arm==target].set_index(['name','angle'])
                for arm,y in z.groupby('arm'):
                    u=y.set_index(['name','angle']).loc[base.index]
                    df=(u.capture.astype(int)-base.capture.astype(int))
                    means=df.groupby(level=0).mean()
                    rows.append(dict(sample=pos,start=start,ref=target,arm=arm,n=len(u),success=u.capture.sum(),
                        J=u.J.mean(),delay=u.delay.mean(),div=u.diverged.sum(),fail=u.fail.sum(),
                        gained=(df>0).sum(),lost=(df<0).sum(),win=(means>0).sum(),loss=(means<0).sum(),
                        omitted_min=(means.sum()-means.max())/(len(means)-1),
                        omitted_max=(means.sum()-means.min())/(len(means)-1)))
    s=pd.DataFrame(rows)
    s.to_csv(out/'summary.csv',index=False,float_format='%.10g')
    records=dat.groupby(['name','start','arm']).agg(success=('capture','sum'),J=('J','mean'),delay=('delay','mean'))
    records.to_csv(out/'records.csv')
    print(s[(s.ref=='L')&s['sample'].isin(['main','U'])].iloc[:,:14].to_string(index=False))
def plots(dat):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.2,5.35),gridspec_kw={'width_ratios':[1.03,1.12]})
    circle=dat[dat.start=='circle']
    arms=['EE','L','D','G','F','A','EA','EF','early']
    for i,(s,label,color) in enumerate([('T','UTIL 6','#106b88'),('B','Myhal','#c46a38'),('U','UTIL 2','#198771')]):
        tab=circle[circle['sample']==s].groupby('arm').capture.mean().reindex(arms)
        ax.barh(np.arange(9)+.23*(i-1),100*tab,.225,color=color,label=label)
    ax.set_yticks(range(9),['ESKF','一阶群 L','仅距离 D','仅群作用 G','完整 F','加性先验 A','加性 EA','交叉 EF','前半秒 F'])
    ax.invert_yaxis()
    ax.set_title('全圆联合恢复率（%）',loc='left',pad=12)
    ax.set_xlim(0,100)
    ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.08),fontsize=9,frameon=False)
    t=circle.groupby(['name','arm']).capture.sum().unstack()
    names=sorted(t.index,key=lambda x:('TBU'.index(x[0]),x))
    diff=(t.F-t.L).loc[names]
    c=np.where(diff>0,'#007970',np.where(diff<0,'#b84c24','#7c8f96'))
    bx.barh(range(20),diff,color=c)
    bx.set_yticks(range(20),names,fontsize=9)
    bx.scatter(diff,range(20),s=14,color=c)
    bx.invert_yaxis()
    bx.axvline(0,color='#607d8b',lw=.7)
    for y in (7.5,11.5):
        bx.axhline(y,color='#c6d4d9',lw=1)
    bx.set_title('完整 F 相对一阶 L 每条净增成功角数（共 12 角）',loc='left',pad=12,fontsize=12)
    for p in (ax,bx):
        p.grid(axis='x',alpha=.18)
        p.set_axisbelow(True)
        p.spines[['top','left','right','bottom']].set_visible(False)
        p.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(root.parents[2]/'tex/output_lift/results.png',dpi=180,bbox_inches='tight')
if __name__=='__main__':
    dat=merge()
    summary(dat)
    plots(dat)
