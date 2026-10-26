"""Scientific figures and combined CSVs for the gradient selection study."""
import csv
from pathlib import Path
import numpy as np

CASES=('fixed_balanced','fresh_balanced','fixed_minority_0.1','fresh_minority_0.1')
COLORS=dict(unfiltered='#287bd1',gradient_select='#16a579',kl_only='#d5952d',
            arrival_gradient='#9363bd',random_select='#e26d39',random_kl='#bd9d71',
            frozen_initial='#999999',oracle_real='#252525')
LABELS=dict(unfiltered='unfiltered: full history',gradient_select='gradient-directed KL selection',
            kl_only='KL-only arrivals selection',arrival_gradient='all-arrival gradient step',
            random_select='matched random: gradient selection',random_kl='matched random: KL-only',
            frozen_initial='frozen initial model',oracle_real='real-only oracle')


def plot_results(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    root=Path(root); data={}; summary=[]; pairs=[]
    for case in CASES:
        for filename, target in [('summary.csv',summary),('paired.csv',pairs)]:
            with (root/case/filename).open() as f:
                target.extend(csv.DictReader(f))
        with (root/case/'curves.csv').open() as f:
            for row in csv.DictReader(f):
                data.setdefault((case,row['method'],row['metric']),[]).append(
                    [float(row[k]) for k in ('generation','mean','se')])
    def draw(ax,case,method,metric,band=True):
        values=data.get((case,method,metric))
        if not values:
            return
        a=np.array(values)
        style=':' if method in ('frozen_initial','oracle_real') else ('--' if method.startswith('random') else '-')
        ax.plot(a[:,0],a[:,1],lw=1.8,color=COLORS[method],ls=style,label=LABELS[method])
        if band:
            ax.fill_between(a[:,0],a[:,1]-a[:,2],a[:,1]+a[:,2],color=COLORS[method],alpha=.10)
    def decorate(ax,case,ylabel):
        ax.set_title(('Fixed inputs' if case.startswith('fixed') else 'Fresh inputs')
                     +(' | 50% positive' if 'balanced' in case else ' | 10% positive'))
        ax.set_xlabel('generation $n$'); ax.set_ylabel(ylabel); ax.grid(alpha=.22)
    def finish(fig,axes,filename,title):
        fig.suptitle(title,y=.99,fontsize=12)
        handles,labels=axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,fontsize=9)
        fig.tight_layout(rect=(0,.12,1,.96)); fig.savefig(root/filename,dpi=170); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for ax,case in zip(axes.flat,CASES):
        for method in ('unfiltered','gradient_select','kl_only','arrival_gradient','frozen_initial','oracle_real'):
            draw(ax,case,method,'excess_ce')
        decorate(ax,case,'excess cross-entropy (nats)')
    finish(fig,axes,'overview.png','Replenishment: cross-fitted gradient selection; all 200 initial labels fitted; bands = ±1 SE')
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for ax,case in zip(axes.flat,CASES):
        for method in ('gradient_select','random_select','kl_only','random_kl','unfiltered'):
            draw(ax,case,method,'excess_ce')
        decorate(ax,case,'excess cross-entropy (nats)')
    finish(fig,axes,'matched_controls.png','Autonomous random controls match admissions exactly at every generation')
    fig,axes=plt.subplots(3,4,figsize=(18,10))
    for col,case in enumerate(CASES):
        for row,(metric,label) in enumerate([('admission_rate','fraction of arrivals admitted'),
                                            ('step_kl','KL(previous model || new model)'),
                                            ('initial_kl','KL(initial model || current model)')]):
            for method in ('gradient_select','kl_only','arrival_gradient'):
                draw(axes[row,col],case,method,metric)
            decorate(axes[row,col],case,label)
    finish(fig,axes,'diagnostics.png','Selection activity and drift: a small step KL does not imply small cumulative drift')
    fig,axes=plt.subplots(2,4,figsize=(18,8))
    for col,case in enumerate(CASES):
        for row,(metric,label) in enumerate([('brier','Brier score'),('minority_recall','positive-class recall')]):
            for method in ('unfiltered','gradient_select','arrival_gradient','oracle_real'):
                draw(axes[row,col],case,method,metric)
            decorate(axes[row,col],case,label)
    finish(fig,axes,'probabilities.png','Calibration-related score and recall; primary metric remains cross-entropy')
    for filename,rows in [('summary.csv',summary),('paired_comparisons.csv',pairs)]:
        with (root/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
