"""Previous-model Method 1 plots with cardinality-/skip-matched controls."""
from pathlib import Path
import json
import numpy as np
from classification.model import sigmoid,prevalence_intercept
from classification.method2.variance import training_variance,conditional_moments
from week2.core import unpack
from week2.archive.plotting_full import mean_se,csv_write

STYLES={
 'strict_filter':('Method 1: strict threshold','#00845a','-'),
 'capped_filter':('Method 1: capped 2× threshold','#9467bd','-'),
 'strict_matched_random':('Random: strict count/skip matched','#d08028','--'),
 'capped_matched_random':('Random: capped count/skip matched','#bb6289','--'),
 'constant_kl':('Method 2: constant KL λ=10, N=200','#d44343','-'),
 'random_budget':('Random subset, N=200','#2779bd',':'),
 'frozen_initial':('Frozen initial model','#888888','--'),
 'oracle_real':('Pooled real-only oracle (privileged)','#222222',':')}


def plot_and_report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root); data={}; meta={}
    for case in ('balanced','minority'):
        with np.load(root/case/'trajectories.npz') as z: data[case]=unpack(z)
        meta[case]=json.loads((root/case/'run.json').read_text())
    c=meta['balanced']['signature']['config']; reps=meta['balanced']['signature']['trajectories']
    n=np.arange(c['rounds']+1)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def draw(ax,case,metric,methods,log=False):
        for m in methods:
            label,color,ls=STYLES[m]; a,se=mean_se(data[case][m][metric])
            ax.plot(n,a,color=color,ls=ls,label=label,lw=1.8)
            ax.fill_between(n,np.maximum(1e-10 if log else 0,a-se),a+se,color=color,alpha=.09)
        ax.set_xlabel('recursive round n'); ax.set_title('Balanced labels' if case=='balanced' else 'Minority labels (10%)')
        ax.grid(alpha=.2)
        if log: ax.set_yscale('log')
    def finish(fig,title,path,methods):
        handles=[plt.Line2D([],[],color=STYLES[m][1],ls=STYLES[m][2],label=STYLES[m][0]) for m in methods]
        fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=8)
        fig.suptitle(title+f'\n{c["rounds"]} rounds; {reps} new test trajectories per condition; bands = ±1 SE',fontsize=12)
        fig.tight_layout(rect=(0,.15,1,.94)); fig.savefig(root/path,dpi=170); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for i,kind in enumerate(('strict','capped')):
        group=(kind+'_filter',kind+'_matched_random','constant_kl','random_budget','frozen_initial','oracle_real')
        for j,case in enumerate(data):
            draw(axes[i,j],case,'excess_ce',group,True); axes[i,j].set_ylabel('Excess test CE (nats)\n'+kind+' threshold')
            skipped=data[case][kind+'_filter']['skipped'][:,1:].mean()
            axes[i,j].text(.03,.07,f'updates skipped: {skipped:.3%}',transform=axes[i,j].transAxes,fontsize=9)
    finish(fig,'Method 1: KL batch selection with respect to the previous model','test_error.png',tuple(STYLES))
    active=('strict_filter','capped_filter','constant_kl','random_budget','frozen_initial','oracle_real')
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for i,metric in enumerate(('reverse_kl','tv')):
        for j,case in enumerate(data):
            draw(axes[i,j],case,metric,active,True)
            axes[i,j].set_ylabel('Model→truth KL (nats)' if metric=='reverse_kl' else 'Total variation distance')
    finish(fig,'Distribution mismatch to truth','distribution.png',active)
    fig,axes=plt.subplots(3,2,figsize=(14,11))
    for i,metric in enumerate(('selected_count','skipped','relaxed')):
        for j,case in enumerate(data):
            draw(axes[i,j],case,metric,('strict_filter','capped_filter'))
            axes[i,j].set_ylabel(dict(selected_count='Rows used per round (0 = skipped)',skipped='Fraction of skipped updates',
                                     relaxed='Fraction of relaxed updates')[metric])
    finish(fig,'Method 1 feasibility and training budget','selection.png',('strict_filter','capped_filter'))
    X=np.random.default_rng(81925).normal(size=(1024,c['d'])); variance_rows=[]
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for j,case in enumerate(data):
        for m in active:
            theta=data[case][m]['parameters']; v,vs=np.empty(len(n)),np.empty(len(n))
            for start in range(0,len(n),8):
                a=theta[:,start:start+8].swapaxes(0,1); p=sigmoid(a[...,:-1]@X.T+a[...,-1,None])
                v[start:start+len(a)],vs[start:start+len(a)]=training_variance(p)
            label,color,ls=STYLES[m]; axes[0,j].plot(n,v,color=color,ls=ls,label=label)
            axes[0,j].fill_between(n,np.maximum(1e-10,v-vs),v+vs,color=color,alpha=.09)
            variance_rows.extend(dict(case=case,method=m,round=int(g),mean=v[g],se=vs[g]) for g in n)
        axes[0,j].set_yscale('log'); axes[0,j].grid(alpha=.2); axes[0,j].set_xlabel('recursive round n')
        axes[0,j].set_title(case); axes[0,j].set_ylabel('Prediction variance across training runs')
        draw(axes[1,j],case,'conditional_variance',active)
        truth=np.r_[1.5,np.zeros(c['d']-1),prevalence_intercept(meta[case]['signature']['config']['prevalence'],1.5)]
        axes[1,j].axhline(float(conditional_moments(truth)[1]),color='#9a7c17',ls='-.')
        axes[1,j].set_ylabel('Conditional label variance (gold = truth)')
    finish(fig,'Estimation variance and implied label variance','variance.png',active)
    csv_write(root/'variance_curves.csv',variance_rows)
    summary=[]; paired=[]
    for case in data:
        for m,r in data[case].items():
            for metric,a in r.items():
                if a.ndim!=2: continue
                avg,se=mean_se(a[:,-1]); summary.append(dict(case=case,method=m,metric=metric,mean=float(avg),se=float(se)))
        for kind in ('strict','capped'):
            a=data[case][kind+'_filter']['excess_ce'][:,-1]
            for comp in (kind+'_matched_random','constant_kl','frozen_initial'):
                avg,se=mean_se(a-data[case][comp]['excess_ce'][:,-1])
                paired.append(dict(case=case,method=kind,comparator=comp,difference=float(avg),se=float(se),
                                   lower_95=float(avg-1.96*se),upper_95=float(avg+1.96*se)))
    csv_write(root/'summary.csv',summary); csv_write(root/'paired.csv',paired)
    lines=['# Method 1: previous-model KL threshold selection','',
      f'{c["rounds"]} rounds; {reps} independent test trajectories per condition; new test seed 92025. '
      'Means ±1 SE. All baselines below are rerun on this same cohort.','',
      'Each round receives 400 arrivals (80 fresh real / 320 own-model synthetic labels). '
      'Only observed X,y and a fixed unlabeled reference enter the selector. Its reference '
      'is its own previous fitted predictor. It may train on at most 200 selected rows. '
      'It uses converged logistic fits, without a predictive-KL loss penalty.','',
      '## Final test error','', '| Method | Balanced excess CE | Minority excess CE |','|---|---:|---:|']
    for m in STYLES:
        cells=[]
        for case in data:
            avg,se=mean_se(data[case][m]['excess_ce'][:,-1]); cells.append(f'{float(avg):.6f} ± {float(se):.6f}')
        lines.append('| '+STYLES[m][0]+' | '+' | '.join(cells)+' |')
    lines+=['','The validation-selected filters do not improve meaningfully beyond frozen '
      'initialization. In the balanced case both skip every update; in the minority case '
      'almost all updates are skipped. Their apparent stability is mainly a refusal to '
      'update, not successful learning from new real observations. Constant KL improves '
      'substantially on the same test cohort. A failed greedy search is not a proof that '
      'no feasible subset exists.','',
      '![Test error](test_error.png)','',
      '## Thresholds and feasibility','',
      'Independently validate δ ∈ {0.0001,0.001,0.01} using 30 new trajectories per '
      'condition (seed 82025), selecting minimum final sampled clean CE. Test seed 92025 '
      'is disjoint. Cap is fixed at 1 (strict) or 2 (capped), not selected using test data.','',
      '| Condition | Variant | Base δ | Skipped rounds | Relaxed rounds | Mean rows per round |',
      '|---|---|---:|---:|---:|---:|']
    for case in data:
        for kind in ('strict','capped'):
            r=data[case][kind+'_filter']; setting=meta[case]['settings'][kind]
            lines.append(f'| {case} | {kind} | {setting["delta"]:g} | '+
                f'{r["skipped"][:,1:].mean():.3%} | {r["relaxed"][:,1:].mean():.3%} | {r["selected_count"][:,1:].mean():.2f} |')
    lines+=['','All validation candidates are shown below to expose the tradeoff: the looser '
      'threshold enables more updates but has worse validation loss. These are sampled '
      'total cross-entropies on the independent validation cohort, not test excess CE.','',
      '| Condition | Base δ | Cap | Validation CE | Skipped rounds | Mean rows |',
      '|---|---:|---:|---:|---:|---:|']
    for case in data:
        validation=json.loads((root/case/'validation.json').read_text())
        for v in sorted(validation['candidates'],key=lambda v:(v['cap'],v['delta'])):
            lines.append(f'| {case} | {v["delta"]:g} | {v["cap"]:g} | {v["validation_ce"]:.6f} | '
                         f'{v["skipped_fraction"]:.2%} | {v["mean_training_count"]:.2f} |')
    lines+=['','![Selection](selection.png)','',
      'Search greedily deletes rows from the full 400-arrival pool, visits exactly 200 rows, '
      'then smaller subsets down to 12 rows. First threshold-feasible visited subset at or '
      'below 200 is accepted. This maximizes size only along the visited path, not globally. '
      'The capped variant may use the smallest visited divergence up to 2δ if the base '
      'threshold fails. Otherwise keep the previous model and report a skipped update. '
      'No infeasible subset is used for training.','',
      'Matched random controls generate their own synthetic labels and match the filter’s '
      'exact per-round counts and skipped updates. Constant KL and fixed random controls '
      'use 200 rows even when the selector uses fewer; they are matched in maximum budget, '
      'not actual retained count. Skipping may suppress error without learning, so compare '
      'with frozen initialization as well as matched random.','',
      '![Variance](variance.png)','', '![Distribution](distribution.png)','',
      'The independent saved-data audit checks every update for exact row counts, skips, '
      'original-objective gradients and KL feasibility; see audit.json. Numerical compliance '
      'does not prove the heuristic globally optimal or establish an asymptotic bound.','',
      '## Earlier fixed-cardinality experiment','',
      'The [legacy experiment](legacy_fixed_cardinality/README.md) minimized KL for exactly '
      '200 rows without a threshold, relaxation, or skipped updates. It is a distinct '
      'objective; its failure is preserved rather than overwritten by this experiment.','',
      '[Method 1 protocol](../README.md) · [Method 2](../../method2/README.md)']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(f'Wrote {root/"RESULTS.md"}',flush=True)
