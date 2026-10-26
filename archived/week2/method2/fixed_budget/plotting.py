"""Exactly the three requested comparisons, with explicit moment diagnostics."""
import json
from pathlib import Path
import numpy as np
from classification.model import sigmoid,prevalence_intercept
from classification.method2.variance import training_variance,conditional_moments
from week2.core import unpack
from week2.archive.plotting_full import mean_se,csv_write
from week2.method2.fixed_budget.core import gaussian_truth

STYLES={'fresh_only':('N fresh real observations each round','#777777','--'),
        'mixed_unregularized':('Mixed batch: unregularized','#2779bd','-'),
        'method2':('Mixed batch: Method 2, constant KL','#00845a','-')}


def plot_and_report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root); data={}; meta={}
    for case in ('gaussian','logistic_balanced','logistic_minority'):
        with np.load(root/case/'trajectories.npz') as z: data[case]=unpack(z)
        meta[case]=json.loads((root/case/'run.json').read_text())
    c=meta['gaussian']['signature']['config']; reps=meta['gaussian']['signature']['trajectories']
    n=np.arange(c['rounds']+1)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def draw(ax,case,metric,log=False):
        for m,(label,color,ls) in STYLES.items():
            label=label+(f' (λ={meta[case]["strength"]:g})' if m=='method2' else '')
            avg,se=mean_se(data[case][m][metric])
            ax.plot(n,avg,color=color,ls=ls,label=label,lw=2.)
            ax.fill_between(n,np.maximum(1e-12 if log else 0,avg-se),avg+se,color=color,alpha=.12)
        ax.set_xlabel('generation n (0 = shared real-data initialization)'); ax.grid(alpha=.2)
        if log: ax.set_yscale('log')
    def finish(fig,title,path):
        handles,labels=fig.axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,fontsize=9)
        fig.suptitle(title+f'\nN={c["batch"]}, fresh z={c["fresh"]}, synthetic y={c["batch"]-c["fresh"]}; '
                     f'{reps} independent test trajectories; bands = ±1 SE',fontsize=12)
        fig.tight_layout(rect=(0,.09,1,.94)); fig.savefig(root/path,dpi=170); plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for ax,metric,title in zip(axes.flat,
        ('excess_nll','wasserstein','mean_squared_error','variance_ratio'),
        ('Excess population NLL = KL(P* || Pn)','Wasserstein-2 distance to truth',
         'Mean estimation error E[||μn−μ*||²]','Fitted average variance / true average variance')):
        draw(ax,'gaussian',metric,metric!='variance_ratio'); ax.set_ylabel(title)
        if metric=='variance_ratio': ax.axhline(1.,color='#9a7c17',ls=':',label='truth')
    finish(fig,'Gaussian distribution fitting: every model trains on exactly N observations','gaussian.png')

    fig,axes=plt.subplots(1,2,figsize=(13,4.8))
    draw(axes[0],'gaussian','covariance_relative_mse',True)
    axes[0].set_ylabel('Whitened covariance MSE per dimension')
    for m,(label,color,_) in STYLES.items():
        low,_=mean_se(data['gaussian'][m]['min_relative_eigenvalue'])
        high,_=mean_se(data['gaussian'][m]['max_relative_eigenvalue'])
        axes[1].plot(n,low,color=color,ls='--'); axes[1].plot(n,high,color=color,ls='-',label=label)
    axes[1].axhline(1.,color='#9a7c17',ls=':'); axes[1].grid(alpha=.2)
    axes[1].set_xlabel('generation n'); axes[1].set_ylabel('Relative covariance eigenvalues: min dashed / max solid')
    finish(fig,'Gaussian covariance fidelity: trace alone can hide directional distortion','gaussian_covariance.png')

    X=np.random.default_rng(123025).normal(size=(1024,c['d'])); variance_rows=[]
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for j,case in enumerate(('logistic_balanced','logistic_minority')):
        draw(axes[0,j],case,'excess_ce',True); axes[0,j].set_ylabel('Excess test CE = true→model KL (nats)')
        axes[0,j].set_title('Balanced labels' if j==0 else 'Minority labels (10%)')
        for m,(label,color,ls) in STYLES.items():
            theta=data[case][m]['parameters']; v,vs=np.empty(len(n)),np.empty(len(n))
            for start in range(0,len(n),8):
                a=theta[:,start:start+8].swapaxes(0,1)
                p=sigmoid(a[...,:-1]@X.T+a[...,-1,None])
                v[start:start+len(a)],vs[start:start+len(a)]=training_variance(p)
            axes[1,j].plot(n,v,color=color,ls=ls,label=label,lw=2)
            axes[1,j].fill_between(n,np.maximum(1e-12,v-vs),v+vs,color=color,alpha=.12)
            variance_rows.extend(dict(case=case,method=m,generation=int(g),mean=v[g],se=vs[g]) for g in n)
        axes[1,j].set_yscale('log'); axes[1,j].grid(alpha=.2)
        axes[1,j].set_xlabel('generation n'); axes[1,j].set_ylabel('Prediction variance across training runs')
    finish(fig,'Logistic regression: exact-N batches, without subsampling','classification.png')
    csv_write(root/'prediction_variance.csv',variance_rows)

    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for j,case in enumerate(('logistic_balanced','logistic_minority')):
        draw(axes[0,j],case,'tv'); axes[0,j].set_ylabel('Conditional total variation distance')
        axes[0,j].set_title('Balanced labels' if j==0 else 'Minority labels (10%)')
        draw(axes[1,j],case,'conditional_variance'); axes[1,j].set_ylabel('Implied conditional label variance E[p(1−p)]')
        truth=np.r_[1.5,np.zeros(c['d']-1),prevalence_intercept(.5 if j==0 else .1,1.5)]
        axes[1,j].axhline(float(conditional_moments(truth)[1]),color='#9a7c17',ls=':')
    finish(fig,'Logistic conditional distribution diagnostics (gold dotted line = true variance)',
           'classification_distribution.png')

    curves=[]; summary=[]; paired=[]
    for case,methods in data.items():
        risk='excess_nll' if case=='gaussian' else 'excess_ce'
        for m,r in methods.items():
            for metric,a in r.items():
                if a.ndim!=2: continue
                avg,se=mean_se(a)
                for g in n:
                    row=dict(case=case,method=m,metric=metric,generation=int(g),mean=float(avg[g]),se=float(se[g]))
                    curves.append(row)
                    if g==n[-1]: summary.append(row)
        for baseline in ('fresh_only','mixed_unregularized'):
            difference=methods['method2'][risk][:,-1]-methods[baseline][risk][:,-1]
            avg,se=mean_se(difference)
            paired.append(dict(case=case,comparator=baseline,difference=float(avg),se=float(se),
                               lower_95=float(avg-1.96*se),upper_95=float(avg+1.96*se)))
    csv_write(root/'curves.csv',curves); csv_write(root/'summary.csv',summary); csv_write(root/'paired.csv',paired)
    report(root,data,meta)
    print(f'Wrote {root/"RESULTS.md"}',flush=True)


def report(root,data,meta):
    c=meta['gaussian']['signature']['config']; mu,cov=gaussian_truth(c['d'])
    lines=['# Exact-budget fresh-data replenishment','',
        f'Each model trains on exactly N={c["batch"]} observations per generation. Mixed batches contain '
        f'{c["batch"]-c["fresh"]} samples from that learner’s previous model plus {c["fresh"]} newly arriving real samples. '
        'There is no 400-row candidate pool, selection, subsampling, or historical training archive. '
        f'Generation 0 fits {c["batch"]} shared real observations. Round 1 uses synthetic samples produced '
        'by generation 0 plus the real arrivals after that fit.','',
        f'The three curves are: (1) fit {c["batch"]} new real observations each round; (2) unregularized '
        f'fit of {c["batch"]-c["fresh"]} synthetic + {c["fresh"]} real; (3) Method 2 on the same-size mixed batch, with '
        'constant forward KL to its own previous distribution. Each mixed learner generates '
        'its own recursive samples. Exogenous random draws are shared for paired comparisons.','',
        f'{meta["gaussian"]["signature"]["trajectories"]} independent test trajectories, '
        f'{c["rounds"]} updates after initialization; means ±1 SE.','',
        '## Final population distribution mismatch','',
        '| Setting | Fresh-only | Mixed unregularized | Method 2 | Selected λ |',
        '|---|---:|---:|---:|---:|']
    for case,r in data.items():
        key='excess_nll' if case=='gaussian' else 'excess_ce'; cells=[]
        for m in STYLES:
            avg,se=mean_se(r[m][key][:,-1]); cells.append(f'{float(avg):.6f} ± {float(se):.6f}')
        lines.append('| '+case+' | '+' | '.join(cells)+f' | {meta[case]["strength"]:g} |')
    lines+=['','Gaussian excess NLL and logistic excess CE both equal D_KL(P* || Pn), '
        'but measure different distributions. Gaussian values are exact analytic population '
        'quantities; logistic values use 2,048 independent held-out input vectors.','',
        '## Gaussian distribution fitting','',
        'Fit an unconstrained full-covariance Gaussian to entire vector observations. This '
        'models the data distribution itself, not a regression conditional. True mean is '
        f'`{mu.tolist()}`; true covariance is a fixed rotated SPD matrix with eigenvalues '
        f'`{np.linalg.eigvalsh(cov).round(6).tolist()}`. Neither is passed to the learner.','',
        '![Gaussian results](gaussian.png)','',
        'Variance ratio is tr(Σn)/tr(Σ*); the gold reference is 1. Mean error measures '
        '||μn−μ*||², not the variance of estimates across trials. Wasserstein is exact W2 '
        'between the fitted and true Gaussians; it includes mean and covariance mismatch. '
        'Trace alone can conceal directional distortion, so also report whitened covariance '
        'error and minimum/maximum relative eigenvalues.','',
        '![Covariance fidelity](gaussian_covariance.png)','',
        '## Logistic regression under the same exact row budget','',
        'Inputs remain N(0,I5), with stochastic true logistic labels at 50% or 10% prevalence. '
        f'Only labels are synthetic in this setting. All {c["batch"]} rows are used: no selection or '
        'discard step remains. Mean CE plus fixed ridge 0.0001 is fitted in every learner; '
        'Method 2 adds previous-model predictive KL on 256 fixed unlabeled reference inputs.','',
        '![Classification](classification.png)','',
        '![Conditional distribution diagnostics](classification_distribution.png)','',
        'Prediction variance uses 1,024 common independent inputs and jackknife SE; '
        'conditional label variance E[p(1−p)] is a different diagnostic and is not an '
        'independent learned noise parameter.','',
        '## Interpretation of the fresh-only reference','',
        f'Fresh-only uses {c["batch"]} new real observations each round, compared with {c["fresh"]} for the mixed '
        'learners. It does not pool past real data or use KL. Its expected fitting error is '
        'approximately stationary because every fit uses the same finite amount of fresh data. '
        'It is not a mathematical lower bound or an accumulated-real oracle. Method 2 retains '
        'past information through its parameters; it can outperform this per-round MLE without '
        'creating new information from synthetic samples. A fresh-only learner with memory '
        'would be an additional, different comparison.','',
        '## Validation and verification','',
        'Constant λ ∈ {1,10,30} is selected separately per setting on 30 independent validation '
        'trajectories (seed 102025), using final loss on fresh held-out validation observations. '
        'Test trajectories use seed 112025. No test tuning. All candidates and raw metrics '
        'are retained in JSON/NPZ. These remain finite-horizon development experiments.','',
        'Gaussian updates have an exact moment solution to mean NLL + λ KL(previous || next). '
        'Covariance uses the Gaussian MLE divisor N, and includes the required between-means '
        'outer product. Independent saved-data audits check these moment equations and '
        'logistic objective gradients on reconstructed, own-generator training batches. '
        'See audit.json.','',
        '```bash','python3 -m week2.method2.fixed_budget.run --resume',
        'python3 -m week2.method2.fixed_budget.run --plot-only',
        'python3 -m week2.method2.fixed_budget.audit',
        'python3 -m unittest week2.method2.fixed_budget.tests -v','```','',
        '[Protocol and Gaussian update formulas](../README.md)']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
