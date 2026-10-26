"""Standalone Method 2 figures and combined full-precision CSV summaries."""
import csv
from pathlib import Path
import numpy as np

CASES=('fixed_balanced','fresh_balanced','fixed_minority_0.1','fresh_minority_0.1')
MODES=('replace','accumulate','replenish')
POLICIES=('history_frozen','history_previous','arrivals_frozen','arrivals_previous')
COLORS=dict(history_frozen='#16a579',history_previous='#9363bd',arrivals_frozen='#d69c26',
            arrivals_previous='#d44f59',unfiltered_history='#287bd1',unfiltered_arrivals='#b2b2b2',
            online_gradient='#27a5ae',frozen_initial='#777777',oracle_real='#252525')
LABELS=dict(history_frozen='history loss + KL to initial',history_previous='history loss + KL to previous',
            arrivals_frozen='arrival loss + KL to initial',arrivals_previous='arrival loss + KL to previous',
            unfiltered_history='unregularized: full available pool',unfiltered_arrivals='unregularized: arrivals only',
            online_gradient='online gradient step (0.1)',frozen_initial='frozen initial model',oracle_real='real-only oracle')


def plot_results(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    root=Path(root)
    data={}; manifests={}; summaries=[]; pairs=[]; sweeps=[]
    for path in sorted(root.glob('*/*/run.json')):
        import json
        case,mode=path.parent.parent.name,path.parent.name
        manifests[case,mode]=json.loads(path.read_text())
        for filename,target in [('summary.csv',summaries),('paired.csv',pairs),('sweep.csv',sweeps)]:
            with (path.parent/filename).open() as f:
                target.extend(csv.DictReader(f))
        with (path.parent/'curves.csv').open() as f:
            for r in csv.DictReader(f):
                data.setdefault((case,mode,r['method'],r['metric']),[]).append(
                    [float(r[k]) for k in ('generation','mean','se')])
    if not data:
        raise ValueError('no completed Method 2 runs')
    def draw(ax,case,mode,method,metric,band=True):
        values=data.get((case,mode,method,metric))
        if not values:
            return
        a=np.array(values)
        style=':' if method in ('oracle_real','frozen_initial') else ('--' if method in ('online_gradient','unfiltered_arrivals','arrivals_frozen') else '-')
        ax.plot(a[:,0],a[:,1],ls=style,lw=1.8,color=COLORS[method],label=LABELS[method])
        if band:
            ax.fill_between(a[:,0],np.maximum(a[:,1]-a[:,2],1e-9) if metric=='excess_ce' else a[:,1]-a[:,2],
                            a[:,1]+a[:,2],color=COLORS[method],alpha=.09)
    def finish(fig,axes,path,title):
        fig.suptitle(title,fontsize=12,y=.995)
        unique={}
        for ax in np.asarray(axes).flat:
            handles,labels=ax.get_legend_handles_labels()
            for h,l in zip(handles,labels):
                unique.setdefault(l,h)
        fig.legend(unique.values(),unique.keys(),loc='lower center',ncol=3,frameon=False,fontsize=8.5)
        fig.tight_layout(rect=(0,.15,1,.96)); fig.savefig(path,dpi=170); plt.close(fig)
    methods=('unfiltered_history','unfiltered_arrivals','history_frozen','history_previous',
             'arrivals_frozen','arrivals_previous','online_gradient','frozen_initial','oracle_real')
    if all((case,'replenish') in manifests for case in CASES):
        fig,axes=plt.subplots(2,2,figsize=(13,10))
        for ax,case in zip(axes.flat,CASES):
            for method in methods:
                draw(ax,case,'replenish',method,'excess_ce')
            ax.set_title(('Fixed inputs' if case.startswith('fixed') else 'Fresh inputs')+
                         (' | 50% positive' if 'balanced' in case else ' | 10% positive'))
            ax.set_xlabel('generation $n$'); ax.set_ylabel('excess cross-entropy (nats)')
            ax.set_yscale('log'); ax.grid(alpha=.22)
        finish(fig,axes,root/'replenishment.png','Logistic Method 2: replenishment; independently tuned λ; bands = ±1 SE')
        fig,axes=plt.subplots(2,2,figsize=(13,9))
        for ax,case in zip(axes.flat,CASES):
            for method in ('unfiltered_history','history_previous','arrivals_previous',
                           'online_gradient','frozen_initial','oracle_real'):
                draw(ax,case,'replenish',method,'excess_ce')
            ax.set_title(('Fixed inputs' if case.startswith('fixed') else 'Fresh inputs')+
                         (' | 50% positive' if 'balanced' in case else ' | 10% positive'))
            chosen=manifests[case,'replenish']['chosen']
            ax.text(.98,.97,f'λ(history)={chosen["history_previous"]:g}; λ(arrivals)={chosen["arrivals_previous"]:g}',
                    transform=ax.transAxes,ha='right',va='top',fontsize=8,color='#555555')
            ax.set_xlabel('generation $n$'); ax.set_ylabel('excess cross-entropy (nats)'); ax.grid(alpha=.22)
        finish(fig,axes,root/'replenishment_focused.png',
               'Replenishment: rolling-reference Method 2; 50 generations, 200 test trajectories; bands = ±1 SE')
        fig,axes=plt.subplots(2,2,figsize=(13,9))
        for ax,case in zip(axes.flat,CASES):
            for policy in POLICIES:
                rows=[r for r in sweeps if r['case']==case and r['regime']=='replenish' and r['policy']==policy]
                rows.sort(key=lambda r:float(r['strength']))
                x=np.array([float(r['strength']) for r in rows])
                y=np.array([float(r['tuning_population_excess_ce']) for r in rows])
                se=np.array([float(r['tuning_population_excess_se']) for r in rows])
                ax.plot(x,y,'o-',color=COLORS[policy],label=LABELS[policy],lw=1.8,ms=4)
                ax.fill_between(x,np.maximum(y-se,1e-9),y+se,color=COLORS[policy],alpha=.10)
            ax.set_title(case.replace('_',' ')); ax.set_xlabel('regularization strength λ')
            ax.set_ylabel('tuning population excess CE (nats)'); ax.set_xscale('symlog',linthresh=.01)
            ax.set_yscale('log'); ax.grid(alpha=.22)
        finish(fig,axes,root/'lambda_sweep_replenishment.png',
               'λ sensitivity on independent tuning trajectories; selection uses sampled CE, not population truth')
        fig,axes=plt.subplots(3,4,figsize=(18,11))
        for col,case in enumerate(CASES):
            for row,(metric,label) in enumerate([('penalty_kl','KL(reference || fitted model)'),
                                               ('step_kl','KL(previous || fitted model)'),
                                               ('predictive_entropy','predictive entropy (nats)')]):
                for method in (*POLICIES,'unfiltered_history'):
                    draw(axes[row,col],case,'replenish',method,metric)
                axes[row,col].set_title(case.replace('_',' '))
                axes[row,col].set_xlabel('generation $n$'); axes[row,col].set_ylabel(label)
                axes[row,col].grid(alpha=.22)
        finish(fig,axes,root/'diagnostics_replenishment.png','Method 2: predictive drift and entropy diagnostics')
    for inputs in ('fixed','fresh'):
        present=[m for m in MODES if all((case,m) in manifests for case in (inputs+'_balanced',inputs+'_minority_0.1'))]
        if not present:
            continue
        fig,axes=plt.subplots(2,len(present),figsize=(6*len(present),9),squeeze=False)
        for row,case in enumerate((inputs+'_balanced',inputs+'_minority_0.1')):
            for col,mode in enumerate(present):
                ax=axes[row,col]
                for method in methods:
                    draw(ax,case,mode,method,'excess_ce')
                ax.set_title(mode.capitalize()+(' | 50% positive' if row==0 else ' | 10% positive'))
                ax.set_xlabel('generation $n$'); ax.set_ylabel('excess cross-entropy (nats)')
                ax.set_yscale('log'); ax.grid(alpha=.22)
        finish(fig,axes,root/f'overview_{inputs}.png',
               f'Logistic Method 2: {inputs} inputs; λ chosen on separate tuning trajectories; bands = ±1 SE')
    for filename,rows in [('summary.csv',summaries),('paired_comparisons.csv',pairs),('lambda_sweep.csv',sweeps)]:
        with (root/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n'); w.writeheader(); w.writerows(rows)
