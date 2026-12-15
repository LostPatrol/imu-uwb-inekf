"""Report figures from archived numbers. PowerShell, project .venv."""
from bank import OUT, np, pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

DEST = OUT.parents[3]/'tex/common_action'
navy,teal,red,blue,grey = '#153549','#007769','#b1451c','#30649b','#627581'
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':10.4,'axes.spines.right':False,
                     'axes.spines.top':False,'axes.labelcolor':navy,'axes.titlecolor':navy,
                     'text.color':navy,'xtick.color':grey,'ytick.color':grey,
                     'axes.edgecolor':'#a8bdc5','axes.titleweight':'bold'})
order = ['UTIL','STAR','UTIAS','Myhal','AAU']
x = np.arange(len(order))


def done(fig,name):
    for a in fig.axes:
        a.grid(axis='y',color='#e2ebed',linewidth=.8)
        a.set_axisbelow(True)
    fig.tight_layout(pad=.5,w_pad=1.0)
    fig.savefig(DEST/(name+'.png'),dpi=210,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)


def coupling():
    fig,axes = plt.subplots(1,2,figsize=(9.6,3.45))
    a,b = axes
    df = pd.read_csv(OUT/'panel.csv.gz').query('case=="past1" and start==5 and arm=="GG"')
    for part,col,cap in [(df[df.h<=.2],'#799cb2','其余时刻'),(df[df.h>.2],red,'共同偏移 > 20 cm')]:
        a.scatter(part.zrms*part.qrms,1000*part.ga,s=9 if col==red else 5,c=col,
                  alpha=.8 if col==red else .36,label=cap,edgecolor='none')
    a.set_xscale('log')
    a.set_yscale('log')
    a.set_xlabel('两项均方根离散度乘积  (m²)')
    a.set_ylabel('两种拟合的水平目标差  (mm)')
    a.axhline(1,color=navy,ls=':',lw=1)
    a.legend(frameon=False,loc='lower right',fontsize=9,markerscale=1.8)
    a.set_title('候选分散度与模型差异',loc='left')
    s = pd.read_csv(OUT/'coupling.csv').query('start==5 and subset=="all"')
    for arm,co,offset in [('GG',teal,-.12),('EE',blue,.12)]:
        z = s[s.arm==arm].set_index('source').loc[order]
        b.vlines(x+offset,1.e3*z.ga50,1.e3*z.ga95,color=co,linewidth=2)
        b.scatter(x+offset,1.e3*z.ga50,s=37,color=co,label='InEKF' if arm=='GG' else 'ESKF')
        b.scatter(x+offset,1.e3*z.ga95,s=31,facecolor='white',edgecolor=co)
    b.set_yscale('log')
    b.set_xticks(x,order)
    b.set_xlim(-.5,4.5)
    b.axhline(1,color=navy,ls=':',lw=1)
    b.set_title('实心为中位数，空心为第 95 百分位',loc='left')
    b.legend(frameon=False,ncol=1,loc='lower right')
    b.set_ylabel('水平目标差  (mm)')
    done(fig,'coupling')


def expected():
    d = pd.read_csv(OUT/'value.csv').query('start==5 and arm=="GG"')
    fig,axes = plt.subplots(1,2,figsize=(9.6,3.4),sharey=True)
    for a,case,title in zip(axes,['past1','lag1'],['仅使用过去 1 秒','使用前后各 1 秒']):
        z = d[(d.case==case)&(d.method=='G')].set_index('source').loc[order]
        a.axhline(0,color=navy,lw=.9)
        a.bar(x-.17,z.pred*1.e4,.32,color='#a4becc',label='代入估计均值')
        a.bar(x+.17,z.real*1.e4,.32,color=[teal if b>=0 else red for b in z.real],label='实际平均')
        a.errorbar(x+.17,z.real*1.e4,yerr=np.array([z.real-z.low,z.high-z.real])*1.e4,
                   fmt='none',color=navy,capsize=3,lw=1.1)
        a.set_xticks(x,order)
        a.set_title(title,loc='left')
    axes[0].set_ylabel('各分支最小平方误差降幅  (cm²)')
    axes[1].legend(frameon=False,loc='upper left')
    done(fig,'gain')


def lag():
    s = pd.read_csv(OUT/'lag_results.csv').query('start==5')
    fig,axes = plt.subplots(1,2,figsize=(9.6,3.3),sharey=True)
    for a,arm,title in zip(axes,['GG','EE'],['InEKF 候选','ESKF 候选']):
        z = s[s.arm==arm].pivot(index='source',columns='method',values='rmse').loc[order]
        for i,(m,label,co) in enumerate([('G','群拟合',blue),('D','平移',grey),('KA','平滑后投影',teal),('KAraw','直接平滑',navy)]):
            a.bar(x+(i-1.5)*.2,1000*(z.base-z[m]),.18,label=label,color=co)
        a.set_title(title,loc='left')
        a.set_xticks(x,order)
        a.set_ylim(0,31)
        a.legend(frameon=False,ncol=2,fontsize=9,loc='upper center',columnspacing=1.1)
    axes[0].set_ylabel('相对同一候选组的 RMSE 降幅  (mm)')
    done(fig,'lag')


if __name__=='__main__':
    coupling()
    expected()
    lag()
