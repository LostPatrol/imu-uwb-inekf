"""Recompute the tables and figure without fitting a new model."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
E = HERE/'evidence'
RADIO = HERE.parent/'radio_inertial_models'
FIG = HERE.parents[2]/'tex'/'topic_audit'
FIG.mkdir(parents=True,exist_ok=True)
WINDOW = ['sequence','endpoint_s','duration_s']
CONFIG = WINDOW + ['layout','frame_deg']
METHODS = ['local','profile_1','uniform_4']


def save(table, name):
    table.to_csv(E/(name+'.csv'), index=False, float_format='%.12g')


def check_a():
    a = pd.concat([pd.read_csv(E/f'author_{s}.csv') for s in ['pair','manual']])
    assert len(a)==20 and a.samples.eq(800).all()
    paired = a.pivot(index=['name','log_offset'],columns='frame',values='yaw_rmse_deg')
    assert not paired.isna().any().any()
    print(paired.round(3))
    first = pd.read_csv(E/'first_packet.csv')
    print('Maximum local approximation error',abs(first.ratio-first.linear).max())
    old = pd.read_csv(E/'archived_trial2.csv')
    assert len(old)==96 and not old.failed.any()
    med = old.groupby(['geometry','yaw','frame_yaw']).yaw_rmse_deg.median().reset_index()
    save(med,'trial2_medians')
    print('Maximum consistent row spread',old[old.geometry==1].groupby(['name','yaw']).yaw_rmse_deg.agg(np.ptp).max())
    return paired


def mark(data,keys):
    assert not data.duplicated(keys+['method']).any()
    assert set(data.method)==set(METHODS) and data.groupby(keys).size().eq(3).all()
    assert np.isfinite(data[['objective','xy_error_m']]).all().all()
    best = data.groupby(keys).objective.transform('min')
    data = data.copy()
    data['miss'] = data.objective-best > 1e-4*(1+best)
    return data


def check_b():
    b = mark(pd.read_csv(RADIO/'evidence/paired_acquisition/delft_new_objective_seeds.csv'),CONFIG)
    assert b.miss.equals(b.missed_best_found)
    print('Physical windows',len(b[WINDOW].drop_duplicates()))
    print(b.groupby(['layout','frame_deg']).miss.sum())
    losses = b.loc[b.miss,CONFIG]
    diff = b.merge(losses,on=CONFIG).pivot(index=CONFIG,columns='method',values=['objective','xy_error_m','success'])
    diff.columns = ['_'.join(x) for x in diff.columns]
    diff = diff.reset_index()
    diff['delta_xy_m'] = diff.xy_error_m_profile_1-diff.xy_error_m_local
    save(diff,'missed_cases')
    print('Windows, flights, larger XY',len(losses[WINDOW].drop_duplicates()),losses.sequence.nunique(),sum(diff.delta_xy_m>0))
    q = pd.read_csv(RADIO/'evidence/paired_acquisition/qdrone_window_controls.csv')
    q = mark(q[q.protocol=='additional_same_bias_objective'],['sequence','window_s','endpoint_s'])
    print(q.merge(q.loc[q.miss,['sequence','window_s','endpoint_s']]).to_string(index=False))
    rows = []
    for label,data in [('Delft',b),('Delft0',b[b.frame_deg==0]),('QDrone',q)]:
        for m in METHODS:
            group = data[data.method==m]
            rows.append(dict(sample=label,method=m,n=len(group),missed=group.miss.sum(),
                             non_success=(~group.success).sum(),xy_rmse_m=np.sqrt(np.mean(group.xy_error_m**2)),
                             avg_evals=group.total_nfev.mean() if label!='QDrone' else group.raw_nfev.mean(),
                             max_xy_error_spread_m=group.groupby(CONFIG[:-1]).xy_error_m.agg(np.ptp).max()
                             if label=='Delft' else None))
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    save(summary,'objective_summary')
    timing = pd.read_csv(RADIO/'flight_seed_timing/paired_window_ms.csv')
    ref = pd.read_csv(RADIO/'flight_seed_timing/summary.csv').set_index('method')
    assert len(timing)==18 and ref.objective_misses.eq(0).all()
    for quantile,key in [(.5,'median_ms'),(.95,'p95_ms')]:
        np.testing.assert_allclose(timing[ref.index].quantile(quantile),ref[key])
    assert len(timing.merge(losses,on=CONFIG))==0
    return diff


def plot(paired,diff):
    navy,red,sea = '#17374c','#b44b23','#007973'
    fig,axes = plt.subplots(1,2,figsize=(10.2,4.25),layout='constrained',width_ratios=[1.24,1])
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelcolor=navy,labelsize=9)
        ax.grid(axis='x',color='#dae5eb',lw=.7)
        ax.set_axisbelow(True)
    a,b = axes
    labels = [f'{s}   {u:3d}°' for s in ['C1','C2','M1','M2','M3'] for u in [0,180]]
    cases = [f"{r.sequence.split('_')[-1][:-4][:3].capitalize()} {r.endpoint_s}/{r.duration_s} {r.layout[0].upper()} {r.frame_deg}°"
             for r in diff.itertuples()]
    for ax,values,ticks,xlab,title,legend in [
        (a,paired.to_numpy(),labels,'Yaw RMSE (deg)','A    Same physical initialization',['Native','Rotated 180°']),
        (b,diff[['xy_error_m_local','xy_error_m_profile_1']].to_numpy(float)*100,cases,
         'Horizontal error (cm)','B    Seven objective misses',['Local','Profile'])]:
        y = np.arange(len(ticks))
        ax.set_yticks(y,ticks)
        ax.set_ylim(len(y)-.35,-.65)
        ax.hlines(y,values[:,0],values[:,1],color='#aabfc9',lw=1.6)
        for i,col in enumerate([sea,red]):
            ax.scatter(values[:,i],y,color=col,s=31,zorder=3,label=legend[i])
        ax.set_xlabel(xlab,color=navy)
        ax.set_title(title,loc='left',color=navy,fontweight='bold',fontsize=12,pad=13)
        ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.14),frameon=False,fontsize=9)
    a.set_xticks([0,45,90,135,180])
    b.set_xlim(0,60)
    fig.savefig(FIG/'paired.png',dpi=205)
    plt.close(fig)


if __name__=='__main__':
    plot(check_a(),check_b())
