"""Saved-data plots: full Method 1 comparisons and baseline-only views."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from classification.simulation import MODES

COLORS={'unfiltered':'#2a78d6','method1_fixed':'#1baf7a','method1_adaptive':'#008a91',
        'random_fixed':'#eb6834','random_adaptive':'#c24b54',
        'frozen_initial':'#8557b0','oracle_real':'#555555'}
LABELS={'unfiltered':'unfiltered','method1_fixed':'Method 1 fixed','method1_adaptive':'Method 1 capped',
        'random_fixed':'random matched to fixed','random_adaptive':'random matched to capped',
        'frozen_initial':'frozen initial','oracle_real':'pooled-real oracle'}
METHODS=tuple(COLORS)
BASELINES=('unfiltered','random_fixed','random_adaptive','frozen_initial','oracle_real')


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load(out):
    cases={}
    for path in sorted(out.glob('*/run.json')):
        info=json.loads(path.read_text())
        if set(info['completed'])!=set(MODES):
            continue
        rows=[]
        for mode in MODES:
            for source in read_csv(path.parent/f'curves_{mode}.csv'):
                rows.append({k:(v if k in ('regime','method','metric') else float(v)) for k,v in source.items()})
        cases[info['case']]=(rows,info,path.parent)
    return cases


def series(rows,mode,method,metric):
    return sorted([r for r in rows if r['regime']==mode and r['method']==method and r['metric']==metric],key=lambda r:r['n'])


def line(ax,rows,color,style='-',band=True,label=None):
    if not rows:
        return np.array([])
    n=np.array([r['n'] for r in rows]); y=np.array([r['mean'] for r in rows])
    ax.plot(n,y,color=color,ls=style,lw=1.8,label=label)
    if band:
        se=np.array([r['se'] for r in rows])
        ax.fill_between(n,np.maximum(y-se,1e-12),y+se,color=color,alpha=.11,lw=0)
    return y


def style(ax,ylabel=None):
    ax.grid(alpha=.2); ax.set_xlabel('generation n')
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.spines[['top','right']].set_visible(False)


def legend(fig,names):
    handles=[Line2D([],[],color=COLORS[n],ls='--' if n=='frozen_initial' else ':' if n=='oracle_real' else '-',lw=2) for n in names]
    fig.legend(handles,[LABELS[n] for n in names],loc='lower center',ncol=4,frameon=False,fontsize=9)


def overview(out,cases,input_mode,baseline_only=False):
    selected=[v for v in cases.values() if v[1]['signature']['config']['input_mode']==input_mode]
    selected.sort(key=lambda v:-v[1]['signature']['config']['prevalence'])
    if not selected:
        return
    names=BASELINES if baseline_only else METHODS
    fig,axes=plt.subplots(len(selected),3,figsize=(16,4.6*len(selected)),squeeze=False)
    for i,(rows,info,_) in enumerate(selected):
        config=info['signature']['config']
        for j,mode in enumerate(MODES):
            ax=axes[i,j]; values=[]
            for method in names:
                values.append(line(ax,series(rows,mode,method,'excess_ce'),COLORS[method],
                    '--' if method=='frozen_initial' else ':' if method=='oracle_real' else '-',
                    band=method not in ('frozen_initial','oracle_real')))
            positive=np.concatenate(values); positive=positive[positive>0]
            if len(positive) and positive.max()/positive.min()>15:
                ax.set_yscale('log')
            choice=info['chosen'][mode]
            ax.set_title(mode.capitalize())
            note=f"{config['generations']} generations; {config['trajectories']} test trajectories"
            if not baseline_only:
                note+=f"\nδ fixed={choice['fixed']['delta']:g}; capped={choice['adaptive']['delta']:g}"
                skip_rates={p:np.mean([r['mean'] for r in series(rows,mode,f'method1_{p}','skipped') if r['n']>1])
                            for p in ('fixed','adaptive')}
                note+=f"\nTest skips: fixed {skip_rates['fixed']:.1%}; capped {skip_rates['adaptive']:.1%}"
                if any(c['exploratory'] for c in choice.values()):
                    note+='\nExploratory: validation skip gate failed'
            ax.text(.03,.03,note,transform=ax.transAxes,fontsize=8,color='#666666',
                    bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
            style(ax,f"Positive prevalence {config['prevalence']:.0%}\nexcess cross-entropy (nats)" if j==0 else None)
    title='Logistic baselines' if baseline_only else 'Logistic Method 1: whole-pool KL selection'
    fig.suptitle(f'{title} | {input_mode} arrival inputs | bands = ±1 SE\n'
                 'Random controls match each filter’s counts and skips; replenishment arrivals are 20% real',fontsize=12)
    legend(fig,names)
    fig.tight_layout(rect=(0,.1,1,.93))
    fig.savefig(out/f'{"baselines" if baseline_only else "overview"}_{input_mode}.png',dpi=150)
    plt.close(fig)


def diagnostics(rows,info,directory,mode):
    fig,axes=plt.subplots(2,3,figsize=(16,8))
    filters=('method1_fixed','method1_adaptive')
    for method in filters:
        color=COLORS[method]
        line(axes[0,0],series(rows,mode,method,'retained_fraction'),color)
        line(axes[0,1],series(rows,mode,method,'skipped'),color)
        line(axes[0,2],series(rows,mode,method,'reference_kl'),color)
        line(axes[0,2],series(rows,mode,method,'delta_used'),color,style='--',band=False)
        policy=method.removeprefix('method1_')
        delta=info['chosen'][mode][policy]['delta']
        axes[0,2].axhline(delta,color=color,ls=':',lw=1)
    for method in METHODS:
        for j,metric in enumerate(('accuracy','minority_recall','prevalence')):
            line(axes[1,j],series(rows,mode,method,metric),COLORS[method],
                 '--' if method=='frozen_initial' else ':' if method=='oracle_real' else '-',band=False)
    axes[1,2].axhline(info['signature']['config']['prevalence'],color='k',ls=':',lw=1)
    titles=('Fraction retained (random exactly matched)','Skipped updates','KL solid; used δ dashed; base δ dotted',
            'Expected accuracy','Positive/minority recall','Predicted positive probability')
    for ax,title in zip(axes.ravel(),titles):
        ax.set_title(title,fontsize=10); style(ax)
    for ax in (axes[0,0],axes[0,1],axes[1,0],axes[1,1],axes[1,2]):
        ax.set_ylim(-.03,1.03)
    fig.suptitle(f"{info['case']} — {mode}: classification and selection diagnostics\n"
                 'Accuracy and recall integrate over true held-out label probabilities; provenance is evaluation-only',fontsize=12)
    legend(fig,METHODS)
    fig.tight_layout(rect=(0,.11,1,.93))
    fig.savefig(directory/f'diagnostics_{mode}.png',dpi=140)
    plt.close(fig)


def probability_plot(rows,info,directory):
    fig,axes=plt.subplots(2,3,figsize=(16,8))
    for j,mode in enumerate(MODES):
        for method in METHODS:
            ls='--' if method=='frozen_initial' else ':' if method=='oracle_real' else '-'
            line(axes[0,j],series(rows,mode,method,'predictive_entropy'),COLORS[method],ls,band=False)
            line(axes[1,j],series(rows,mode,method,'prevalence'),COLORS[method],ls)
        # The irreducible entropy is evaluated from truth; never used by learners.
        ce=series(rows,mode,'unfiltered','cross_entropy')[0]['mean']
        excess=series(rows,mode,'unfiltered','excess_ce')[0]['mean']
        axes[0,j].axhline(ce-excess,color='k',ls=':',lw=1)
        axes[1,j].axhline(info['signature']['config']['prevalence'],color='k',ls=':',lw=1)
        axes[0,j].set_title(mode.capitalize())
        style(axes[0,j],ylabel='predictive entropy (nats)' if j==0 else None)
        style(axes[1,j],ylabel='mean positive probability' if j==0 else None)
    fig.suptitle(f"{info['case']}: probability diagnostics | black dotted = true entropy / prevalence\n"
                 'Low entropy alone does not establish collapse; compare with excess cross-entropy',fontsize=12)
    legend(fig,METHODS)
    fig.tight_layout(rect=(0,.1,1,.92))
    fig.savefig(directory/'probabilities.png',dpi=140); plt.close(fig)


def sweep_plot(directory,info):
    rows=read_csv(directory/'sweep.csv')
    fig,axes=plt.subplots(1,3,figsize=(16,4.3))
    for ax,mode in zip(axes,MODES):
        right=ax.twinx()
        for policy in ('fixed','adaptive'):
            sub=sorted([r for r in rows if r['regime']==mode and r['policy']==policy],key=lambda r:float(r['delta']))
            x=[float(r['delta']) for r in sub]
            y=[float(r['validation_ce']) for r in sub]
            color=COLORS[f'method1_{policy}']
            ax.errorbar(x,y,yerr=[float(r['validation_se']) for r in sub],color=color,marker='o',capsize=3,label=policy)
            right.plot(x,[float(r['skipped']) for r in sub],color=color,ls='--',alpha=.55)
            chosen=info['chosen'][mode][policy]['delta']
            ax.axvline(chosen,color=color,ls=':',lw=1)
            for r in sub:
                if r['eligible']=='False':
                    ax.plot(float(r['delta']),float(r['validation_ce']),'x',color='#c24b54',ms=9)
        right.axhline(.05,color='gray',ls=':',lw=1); right.set_ylim(-.02,1.02)
        right.set_ylabel('Skipped fraction (dashed)'); ax.set_xscale('log')
        ax.set_title(mode.capitalize()); ax.set_xlabel('base KL threshold δ')
        ax.set_ylabel('clean validation cross-entropy'); ax.grid(alpha=.2)
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle(f"{info['case']}: independent validation | vertical lines = choices; red × = ineligible",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.9)); fig.savefig(directory/'sweep.png',dpi=140); plt.close(fig)


def final_summary(out,cases):
    summary=[]; comparisons=[]
    for case,(rows,info,directory) in cases.items():
        c=info['signature']['config']
        for mode in MODES:
            data=np.load(directory/f'trajectories_{mode}.npz')
            for method in METHODS:
                row=dict(case=case,regime=mode,method=method,input_mode=c['input_mode'],
                         true_prevalence=c['prevalence'],trajectories=c['trajectories'],generations=c['generations'])
                for metric in ('cross_entropy','excess_ce','accuracy','brier','minority_recall','prevalence',
                               'predictive_entropy','retained_fraction','reference_kl'):
                    points=series(rows,mode,method,metric)
                    row[metric]=points[-1]['mean'] if points else ''
                    row[metric+'_se']=points[-1]['se'] if points else ''
                if method.startswith('method1_'):
                    policy=method.removeprefix('method1_')
                    row['delta']=info['chosen'][mode][policy]['delta']
                    row['validation_exploratory']=info['chosen'][mode][policy]['exploratory']
                    row['skipped']=float(data[f'{method}__skipped'][1:].mean())
                    row['relaxed']=float(np.nanmean(data[f'{method}__relaxed'][1:]))
                    for comparator in ('unfiltered',f'random_{policy}','frozen_initial','oracle_real'):
                        difference=data[f'{method}__excess_ce'][-1]-data[f'{comparator}__excess_ce'][-1]
                        comparisons.append(dict(case=case,regime=mode,policy=policy,comparator=comparator,
                            mean_difference=float(difference.mean()),
                            paired_se=float(difference.std(ddof=1)/np.sqrt(len(difference)))))
                else:
                    row.update(delta='',validation_exploratory='',skipped='',relaxed='')
                summary.append(row)
    for filename,rows in (('summary.csv',summary),('paired_comparisons.csv',comparisons)):
        with (out/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f'Saved {len(summary)} final summaries and paired comparisons in {out}',flush=True)


def plot_all(out):
    out=Path(out); cases=load(out)
    if not cases:
        raise ValueError('No complete classification cases to plot')
    for input_mode in ('fixed','fresh'):
        overview(out,cases,input_mode)
        overview(out,cases,input_mode,baseline_only=True)
    for rows,info,directory in cases.values():
        for mode in MODES:
            diagnostics(rows,info,directory,mode)
        sweep_plot(directory,info)
        probability_plot(rows,info,directory)
    final_summary(out,cases)
    from classification.audit import audit_results
    audit_results(out)
