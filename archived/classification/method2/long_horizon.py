"""Extend replenishment with frozen 50-generation tuning choices; never retune."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/67910-method1-mpl')
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from classification.method2.simulation import Config,simulate
from classification.method2.tests import audit
from classification.method2.run import write_csv,mean_se

ROOT=Path(__file__).resolve().parent
CASES=('fixed_balanced','fresh_balanced','fixed_minority_0.1','fresh_minority_0.1')


def task(payload):
    case,options=payload
    source=Path(options['source'])/case/'replenish'
    original=json.loads((source/'run.json').read_text())
    base=Config(**original['signature']['config'])
    c=replace(base,generations=options['generations'])
    strengths={'arrivals_previous':original['chosen']['arrivals_previous']}
    out=Path(options['out'])/case/'replenish'
    out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    print(f'{case}: extending {base.generations} → {c.generations}; fixed λ={strengths["arrivals_previous"]:g}; {c.trajectories} trajectories',flush=True)
    result=simulate(c,'replenish',strengths,seed=original['signature']['test_seed'])
    checked=audit(result,c,'replenish',strengths)
    prefix_error=0.
    with np.load(source/'trajectories.npz') as prior:
        for name,metrics in result.items():
            if name.startswith('_'):
                continue
            for key in ('parameters','excess_ce'):
                old=prior[f'{name}__{key}']
                new=metrics[key][:base.generations]
                prefix_error=max(prefix_error,float(np.max(np.abs(old-new))))
                np.testing.assert_allclose(new,old,atol=1e-9,rtol=1e-8)
    np.savez_compressed(out/'trajectories.npz',**{
        f'{name}__{key}':a for name,metrics in result.items() for key,a in metrics.items()})
    checkpoints=sorted(set([base.generations,100,150,c.generations]))
    checkpoints=[g for g in checkpoints if g<=c.generations]
    summary,pairs,curves=[],[],[]
    for name,metrics in result.items():
        if name.startswith('_'):
            continue
        for g in checkpoints:
            avg,se=mean_se(metrics['excess_ce'][g-1])
            summary.append(dict(case=case,method=name,generation=g,excess_ce=avg,se=se))
        for metric in ('excess_ce','cross_entropy','penalty_kl','step_kl','initial_kl','predictive_entropy','brier'):
            for g,values in enumerate(metrics[metric]):
                if np.isfinite(values).any():
                    avg,se=mean_se(values)
                    curves.append(dict(case=case,method=name,metric=metric,generation=g+1,mean=avg,se=se))
    for g in checkpoints:
        for baseline in ('unfiltered_history','online_gradient','unfiltered_arrivals','frozen_initial'):
            avg,se=mean_se(result['arrivals_previous']['excess_ce'][g-1]-result[baseline]['excess_ce'][g-1])
            pairs.append(dict(case=case,generation=g,baseline=baseline,difference=avg,paired_se=se))
    late=[]
    if c.generations>=100:
        for name in ('arrivals_previous','unfiltered_history','online_gradient','oracle_real'):
            a=result[name]['excess_ce']
            changes=a[-50:].mean(axis=0)-a[-100:-50].mean(axis=0)
            avg,se=mean_se(changes)
            late.append(dict(case=case,method=name,earlier_start=c.generations-99,
                earlier_end=c.generations-50,later_start=c.generations-49,later_end=c.generations,
                loss_change=avg,paired_se=se))
    for filename,rows in [('summary.csv',summary),('paired.csv',pairs),('curves.csv',curves),('late_trend.csv',late)]:
        if rows:
            write_csv(out/filename,rows)
    # Compatible with the existing saved-results audit; no tuning is rerun.
    signature=dict(config={**original['signature']['config'],'generations':c.generations},
        mode='replenish',test_seed=original['signature']['test_seed'],
        code_hash=hashlib.sha256((ROOT/'simulation.py').read_bytes()+(ROOT/'model.py').read_bytes()).hexdigest())
    (out/'run.json').write_text(json.dumps(dict(signature=signature,chosen=strengths,
        source_run=str(source/'run.json'),source_generations=base.generations,
        tuning='fixed choice imported from original 50-generation validation; no retuning',
        exact_prefix_maximum_absolute_error=prefix_error,reconstructed_KL_penalties=checked,
        elapsed_seconds=time.monotonic()-started),indent=2)+'\n')
    print(f'{case}: saved; prefix error={prefix_error:.2g}; {checked} KL checks ({time.monotonic()-started:.0f}s)',flush=True)


def plot(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    root=Path(root); data={}; summaries=[]; pairs=[]; trends=[]
    for case in CASES:
        folder=root/case/'replenish'
        for filename,target in [('summary.csv',summaries),('paired.csv',pairs),('late_trend.csv',trends)]:
            with (folder/filename).open() as f:
                target.extend(csv.DictReader(f))
        with (folder/'curves.csv').open() as f:
            for row in csv.DictReader(f):
                data.setdefault((case,row['method'],row['metric']),[]).append(
                    [float(row[k]) for k in ('generation','mean','se')])
    colors=dict(arrivals_previous='#d44f59',unfiltered_history='#287bd1',online_gradient='#27a5ae',
                frozen_initial='#999999',oracle_real='#252525')
    labels=dict(arrivals_previous='Method 2: arrivals + KL to previous (λ=10)',
                unfiltered_history='unregularized: full history',online_gradient='online gradient (step 0.1)',
                frozen_initial='frozen initial model',oracle_real='real-only oracle')
    def figure(filename,zoom):
        fig,axes=plt.subplots(2,2,figsize=(13,9))
        for ax,case in zip(axes.flat,CASES):
            for name in colors:
                a=np.array(data[case,name,'excess_ce'])
                mask=a[:,0]>=50 if zoom else np.ones(len(a),dtype=bool)
                a=a[mask]
                if zoom and name=='frozen_initial':
                    continue
                style=':' if name in ('frozen_initial','oracle_real') else '--' if name=='online_gradient' else '-'
                ax.plot(a[:,0],a[:,1],color=colors[name],ls=style,lw=1.8,label=labels[name])
                ax.fill_between(a[:,0],a[:,1]-a[:,2],a[:,1]+a[:,2],color=colors[name],alpha=.10)
            ax.axvline(50,color='#999999',lw=1,ls='--')
            ax.set_title(('Fixed inputs' if case.startswith('fixed') else 'Fresh inputs')+
                         (' | 50% positive' if 'balanced' in case else ' | 10% positive'))
            ax.set_xlabel('generation $n$'); ax.set_ylabel('excess cross-entropy (nats)'); ax.grid(alpha=.22)
        h,l=axes.flat[0].get_legend_handles_labels()
        fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=9)
        horizon=max(int(r['generation']) for r in summaries)
        fig.suptitle(f'Replenishment: {horizon} generations; original λ choices fixed; 200 trajectories; bands = ±1 SE',fontsize=12)
        fig.tight_layout(rect=(0,.12,1,.96)); fig.savefig(root/filename,dpi=170); plt.close(fig)
    figure('overview.png',False); figure('after_generation_50.png',True)
    for filename,rows in [('summary.csv',summaries),('paired_comparisons.csv',pairs),('late_trend.csv',trends)]:
        write_csv(root/filename,rows)
    report(root,summaries,pairs,trends)


def report(root,summaries,pairs,trends):
    """Generate a readable checkpoint comparison directly from the saved numbers."""
    root=Path(root)
    lookup={(r['case'],r['method'],int(r['generation'])):r for r in summaries}
    pair_lookup={(r['case'],r['baseline'],int(r['generation'])):r for r in pairs}
    trend_lookup={(r['case'],r['method']):r for r in trends}
    checkpoints=sorted({int(r['generation']) for r in summaries})
    final=max(checkpoints)
    labels=('Fixed / 50%','Fresh / 50%','Fixed / 10%','Fresh / 10%')
    lines=[f'# Replenishment extended to {final} generations','',
        'The original 50-generation tuning choices are held fixed. Only the main '
        'arrival-loss/previous-model KL variant is extended, together with the '
        'unregularized full-history and arrival-only fits, the online-gradient '
        'baseline, frozen initial model, and real-only oracle. There are 200 test '
        'trajectories per condition, with the same seeds and evaluation inputs as '
        'the original run. All four conditions retain lambda 10; nothing is retuned '
        'using the longer-horizon test results.','',
        '![Full trajectory](overview.png)','',
        '## Method 2 checkpoints','',
        'Mean ±1 SE of excess cross-entropy, nats per example; lower is better.','',
        '| Condition | '+' | '.join(f'Generation {g}' for g in checkpoints)+' |',
        '|---|'+'---:|'*len(checkpoints)]
    for case,label in zip(CASES,labels):
        cells=[]
        for g in checkpoints:
            r=lookup[case,'arrivals_previous',g]
            cells.append(f"{float(r['excess_ce']):.5f} ± {float(r['se']):.5f}")
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines+=['',f'## Comparisons at generation {final}','',
        '| Condition | Method 2 | Full history | Online gradient | Real-only oracle | Reduction vs full history |',
        '|---|---:|---:|---:|---:|---:|']
    for case,label in zip(CASES,labels):
        values=[float(lookup[case,n,final]['excess_ce']) for n in
                ('arrivals_previous','unfiltered_history','online_gradient','oracle_real')]
        reduction=100*(1-values[0]/values[1])
        lines.append('| '+label+' | '+' | '.join(f'{v:.5f}' for v in values)+f' | {reduction:.1f}% |')
    lines+=['','Paired differences below are Method 2 minus comparator, mean ± paired SE. Negative is better.','',
        '| Condition | Minus full history | Minus online gradient |',
        '|---|---:|---:|']
    for case,label in zip(CASES,labels):
        cells=[]
        for baseline in ('unfiltered_history','online_gradient'):
            r=pair_lookup[case,baseline,final]
            cells.append(f"{float(r['difference']):+.6f} ± {float(r['paired_se']):.6f}")
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines+=['','## Is improvement slowing?','',
        'Compare each trajectory’s mean loss over the final 50 generations with '
        'its mean over the preceding 50, then compute the mean and SE of these '
        'paired differences across independent trajectories. Negative means '
        'continued improvement. This avoids treating adjacent generations as '
        'independent replicates.','',
        '| Condition | Method 2 late-window change | Full-history late-window change | Online-gradient late-window change |',
        '|---|---:|---:|---:|']
    for case,label in zip(CASES,labels):
        cells=[]
        for name in ('arrivals_previous','unfiltered_history','online_gradient'):
            r=trend_lookup[case,name]
            cells.append(f"{float(r['loss_change']):+.6f} ± {float(r['paired_se']):.6f}")
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines+=['','![After the original horizon](after_generation_50.png)','',
        'A flatter late curve is consistent with a constant-strength online '
        'method approaching a finite-sample variance floor; these finite runs do '
        'not prove an asymptotic plateau or rule out later changes in ranking. '
        'Full-history training can continue to benefit from its growing sample. '
        'More generations also supply more fresh real observations in '
        'replenishment; improvement is not evidence that synthetic recursion '
        'alone creates information.','',
        '## Reproducibility and checks','',
        '- Original 50-generation files are unchanged. Every extended fitted '
        'trajectory and evaluation loss is checked against its saved first '
        '50 generations. Per-case manifests report maximum prefix differences.',
        '- Lambda is imported from the saved validation choice. The online '
        'gradient step stays at 0.1; no method receives origins or the mixture ratio.',
        '- Saved trajectories, checkpoint means/SEs, paired comparisons, and '
        'late-window changes accompany this report. Run the shared Method 2 '
        'audit with `--out` pointing to this directory to reconstruct KL penalties.',
        '- [Checkpoint data](summary.csv), [paired comparisons](paired_comparisons.csv), '
        '[late-window changes](late_trend.csv), and [verification](verification.json).','']
    (root/'RESULTS.md').write_text('\n'.join(lines))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT/'results_200')
    p.add_argument('--generations',type=int,default=200)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--plot-only',action='store_true')
    args=p.parse_args()
    if not args.plot_only:
        if args.generations<100:
            raise ValueError('use at least 100 generations for the two 50-generation late-window comparison')
        options=dict(source=str(args.source),out=str(args.out),generations=args.generations)
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            jobs=[executor.submit(task,(case,options)) for case in CASES]
            for job in as_completed(jobs):
                job.result()
    plot(args.out)


if __name__=='__main__':
    main()
