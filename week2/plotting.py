"""Clean constant-KL presentation; original full comparisons are archived."""
import json
from pathlib import Path
import numpy as np
from classification.model import sigmoid, prevalence_intercept
from classification.method2.variance import training_variance, conditional_moments
from week2.core import unpack
from week2.archive.plotting_full import mean_se, csv_write, load

STYLES={
    'random_budget':('Random subset (N=200)','#2779bd','-'),
    'kl_1':('Constant KL, λ=1','#77b7a2','-'),
    'kl_10':('Constant KL, λ=10 (validation choice)','#00845a','-'),
    'kl_30':('Constant KL, λ=30','#c27f30','-'),
    'frozen_initial':('Frozen initial model','#8a8a8a','--'),
    'oracle_real':('Pooled real-only oracle (privileged)','#222222',':'),
    'all_arrivals':('All arrivals (N=400; larger budget)','#7c6bb1','--'),
    'scheduled_gradient':('Validation-selected gradient control','#418ca5','--'),
}
MAIN=('random_budget','kl_1','kl_10','kl_30','frozen_initial','oracle_real')


def presentation_data(root):
    original,meta=load(root); data={}
    for case in original:
        folder=root/case/'constant_kl_sweep'
        if not (folder/'run.json').exists():
            raise FileNotFoundError('Run python3 -m week2.kl_sweep --resume before plotting')
        with np.load(folder/'trajectories.npz') as z:
            swept=unpack(z)
        np.testing.assert_array_equal(swept['kl_10']['parameters'],original[case]['constant_kl']['parameters'])
        data[case]={m:original[case][m] for m in ('random_budget','frozen_initial','oracle_real',
                                                'all_arrivals','scheduled_gradient')}
        data[case].update(swept)
    return data,meta


def plot_and_report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    root=Path(root); data,meta=presentation_data(root)
    reps=meta['balanced']['trajectories']; c=meta['balanced']['config']; n=np.arange(c['rounds']+1)
    subtitle=f'{c["rounds"]} rounds; {reps} trajectories per condition; bands = ±1 SE'

    def draw(ax,case,metric,methods,log=False):
        for method in methods:
            label,color,ls=STYLES[method]; m,se=mean_se(data[case][method][metric])
            ax.plot(n,m,label=label,color=color,ls=ls,lw=2.2 if method=='kl_10' else 1.7)
            ax.fill_between(n,np.maximum(1e-10 if log else 0,m-se),m+se,color=color,alpha=.10)
        ax.set_title('Balanced labels (50% positive)' if case=='balanced' else 'Minority labels (10% positive)')
        ax.set_xlabel('recursive round n (0 = initialization)'); ax.grid(alpha=.2)
        if log: ax.set_yscale('log')

    def finish(fig,title,filename,methods=MAIN,extra=()):
        handles=[plt.Line2D([],[],color=STYLES[m][1],ls=STYLES[m][2],label=STYLES[m][0]) for m in methods]
        handles.extend(extra)
        fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=8.5)
        fig.suptitle(title+'\n'+subtitle,fontsize=12)
        fig.tight_layout(rect=(0,.18 if len(fig.axes)==2 else .13,1,.91 if len(fig.axes)==2 else .94))
        fig.savefig(root/filename,dpi=170); plt.close(fig)

    for filename,title,metrics,ylabels in (
        ('test_error.png','Constant KL: train on N=200 of 400 mixed arrivals',('excess_ce',),('Excess test CE / true→model KL (nats)',)),
        ('distribution.png','Distribution mismatch under a common input law',('reverse_kl','tv'),('Model→true KL (nats)','Total variation distance')),
        ('selection_and_classes.png','Class precision and recall (not generative image metrics)',
         ('positive_precision','minority_recall'),('Positive-class precision','Positive-class recall'))):
        fig,axes=plt.subplots(len(metrics),2,figsize=(13,5.2 if len(metrics)==1 else 8.5),squeeze=False)
        for i,metric in enumerate(metrics):
            for j,case in enumerate(data):
                draw(axes[i,j],case,metric,MAIN,metric not in ('positive_precision','minority_recall'))
                axes[i,j].set_ylabel(ylabels[i])
                if metric in ('positive_precision','minority_recall'): axes[i,j].set_ylim(0,1)
        finish(fig,title,filename)

    variance_rows=[]; X=np.random.default_rng(81925).normal(size=(1024,c['d']))
    fig,axes=plt.subplots(2,2,figsize=(13,8.5))
    for j,case in enumerate(data):
        q=sigmoid(1.5*X[:,0]+prevalence_intercept(meta[case]['config']['prevalence'],1.5))
        for method in MAIN:
            theta=data[case][method]['parameters']
            v,vs,bias,mse=(np.empty(len(n)) for _ in range(4))
            for begin in range(0,len(n),8):
                a=theta[:,begin:begin+8].swapaxes(0,1)
                probabilities=sigmoid(a[...,:-1]@X.T+a[...,-1,None]); end=begin+len(a)
                v[begin:end],vs[begin:end]=training_variance(probabilities)
                bias[begin:end]=((probabilities.mean(axis=1)-q)**2).mean(axis=-1)
                mse[begin:end]=((probabilities-q)**2).mean(axis=(1,2))
            np.testing.assert_allclose(mse,bias+(reps-1)/reps*v,atol=1e-14)
            label,color,ls=STYLES[method]
            axes[0,j].plot(n,v,color=color,ls=ls,label=label,lw=2.2 if method=='kl_10' else 1.7)
            axes[0,j].fill_between(n,np.maximum(1e-10,v-vs),v+vs,color=color,alpha=.1)
            for g in n:
                variance_rows.append(dict(case=case,method=method,round=int(g),training_variance=v[g],
                    se=vs[g],bias_squared=bias[g],probability_mse=mse[g]))
        axes[0,j].set_title('Balanced labels' if case=='balanced' else 'Minority labels')
        axes[0,j].set_ylabel('Prediction variance across training runs')
        axes[0,j].set_xlabel('recursive round n'); axes[0,j].set_yscale('log'); axes[0,j].grid(alpha=.2)
        draw(axes[1,j],case,'conditional_variance',MAIN)
        axes[1,j].set_ylabel('Conditional label variance E[p(1−p)]')
        truth=np.r_[1.5,np.zeros(c['d']-1),prevalence_intercept(meta[case]['config']['prevalence'],1.5)]
        true_noise=float(conditional_moments(truth)[1])
        axes[1,j].axhline(true_noise,color='#9a7c17',ls='-.',lw=1)
    finish(fig,'Estimation variance and conditional label variance','variance.png',extra=(
        plt.Line2D([],[],color='#9a7c17',ls='-.',label='True conditional label variance'),))
    csv_write(root/'variance_curves.csv',variance_rows)

    for methods,title,filename in (
        (('random_budget','all_arrivals','kl_10','frozen_initial','oracle_real'),
         'Supplement: larger-budget all-arrival training','budget_comparison.png'),
        (('random_budget','kl_10','scheduled_gradient','frozen_initial','oracle_real'),
         'Supplement: gradient control versus constant KL','optimizer_control.png')):
        fig,axes=plt.subplots(1,2,figsize=(13,5.2))
        for j,case in enumerate(data):
            draw(axes[j],case,'excess_ce',methods,True); axes[j].set_ylabel('Excess test CE (nats)')
        finish(fig,title,filename,methods)

    curves=[]; summary=[]; paired=[]
    for case in data:
        for method,r in data[case].items():
            for metric,a in r.items():
                if a.ndim!=2: continue
                m,se=mean_se(a)
                for g in n:
                    row=dict(case=case,method=method,metric=metric,round=int(g),
                        mean=float(m[g]),se=float(se[g]),finite_runs=int(np.isfinite(a[:,g]).sum()))
                    curves.append(row)
                    if g==n[-1]: summary.append(row)
            if method.startswith('kl_'):
                for comparator in ('random_budget','frozen_initial','scheduled_gradient'):
                    d=r['excess_ce'][:,-1]-data[case][comparator]['excess_ce'][:,-1]; m,se=mean_se(d)
                    paired.append(dict(case=case,method=method,comparator=comparator,difference=float(m),
                        se=float(se),lower_95=float(m-1.96*se),upper_95=float(m+1.96*se)))
    csv_write(root/'curves.csv',curves); csv_write(root/'summary.csv',summary); csv_write(root/'paired.csv',paired)
    report(root,data,meta)
    print(f'Wrote clean constant-KL plots and {root/"RESULTS.md"}',flush=True)


def report(root,data,meta):
    c=meta['balanced']['config']
    lines=['# Week 2: constant KL regularization','',
        f'{c["rounds"]} recursive rounds; {meta["balanced"]["trajectories"]} independent test trajectories '
        'per condition; bands and table errors are ±1 SE.','',
        'Each round receives 400 fresh Gaussian inputs: 80 labels from the true distribution '
        'and 320 sampled from the learner’s own previous model. Train on the same uniform '
        '200-row subset for all lambda settings and the random baseline. Origins and mixture '
        'fraction are hidden. Initial real sample size 200; d=5; ridge 0.0001; independent '
        'unlabeled reference size 256. Each lambda generates its own future labels.','',
        '## Constant lambda sensitivity','',
        'The three values λ ∈ {1,10,30} were already the original validation grid. All three '
        'are shown as a sensitivity analysis, without choosing a winner on these test runs. '
        '**λ=10 remains the independently validation-selected setting for both conditions.** '
        'The existing λ=10 trajectories are reused exactly; λ=1 and 30 use the '
        'same seeds, initial data, arrival inputs, and subset indices.','',
        '| Method | Balanced excess CE | Minority excess CE |','|---|---:|---:|']
    for method in MAIN:
        cells=[]
        for case in data:
            m,se=mean_se(data[case][method]['excess_ce'][:,-1]); cells.append(f'{float(m):.6f} ± {float(se):.6f}')
        lines.append('| '+STYLES[method][0]+' | '+' | '.join(cells)+' |')
    lines+=['','![Test error](test_error.png)','',
        'At round 100, λ=10 has the lowest mean error among these three settings in both '
        'conditions, consistent with the prior validation choice. λ=1 does not improve '
        'beyond freezing initialization, while λ=10 and λ=30 do. These finite-horizon '
        'observations do not establish an optimal lambda or asymptotic convergence.','',
        'The main comparison emphasizes constant KL and matched row budgets. The frozen model '
        'distinguishes preservation from learning. The real-only oracle knows provenance and '
        'retains all past real data, so it is a privileged reference.','',
        '## Distribution and variance','',
        'Excess CE is true-to-model KL, not an independent second metric. Reverse KL and TV '
        'provide additional views. Hellinger, JS, Brier, prevalence and additional diagnostics '
        'remain in CSV/NPZ files. Logs are natural. FID and image generative precision/recall '
        'are not applicable to this conditional logistic setting.','',
        '![Distribution](distribution.png)','',
        'Prediction variance uses 1,024 common independent inputs and jackknife SE. '
        'Conditional label variance is E[p(1−p)]; its decrease is not inherently good. '
        'Its true population reference is computed by Gaussian quadrature. '
        'The finite-ensemble bias/variance identity is checked exactly.','',
        '![Variance](variance.png)','', '![Class metrics](selection_and_classes.png)','',
        '## Supplementary controls','',
        'The gradient control is retained separately because it is competitive with KL on '
        'balanced labels. It uses the original independent validation choice.','',
        '![Gradient control](optimizer_control.png)','',
        'The all-arrival fit uses 400 supervised rows and is a larger-budget reference.','',
        '![Budget reference](budget_comparison.png)','',
        '## Presentation cleanup and reproducibility','',
        'Scheduled KL and the three selection heuristics are omitted from current figures '
        'for readability. This is presentation simplification, not evidence of equivalence '
        'between scheduled and constant KL. The original comparison and negative results '
        'remain in [the full archive](../../archive/full_comparison/RESULTS.md); raw original '
        'trajectories, validation results and audit.json are unchanged.','',
        'Each lambda trajectory is independently reconstructed and checked for selected '
        'indices, row budget and original-objective stationarity. See each condition’s '
        '`constant_kl_sweep/run.json` for audit counts and source hashes. Original λ=10 '
        'reuse also passes an exact full-trajectory reproduction check.','',
        '```bash','python3 -m week2.method2.run --sweep','python3 -m week2.method2.run',
        'python3 -m unittest week2.tests -v','```','',
        '[Next experiments and literature](../../NEXT_METHODS.md) · [Protocol](../README.md)']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
