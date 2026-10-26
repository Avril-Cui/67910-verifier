"""Scientific figures and tables from saved week2 trajectories only."""
import csv
import json
from pathlib import Path
import numpy as np
from classification.model import sigmoid, prevalence_intercept
from classification.method2.variance import training_variance
from week2.core import unpack

STYLES = {
    'random_budget': ('Uniform random, N=200','#2878c8','-'),
    'kl_frozen': ('KL selection: initial reference','#9467bd','-'),
    'kl_previous': ('KL selection: previous reference','#179b73','-'),
    'confidence': ('Initial-label confidence selection','#df8c25','-'),
    'constant_kl': ('Constant KL regularization','#c760a3','--'),
    'scheduled_kl': ('Scheduled KL regularization','#d9484a','-'),
    'scheduled_gradient': ('Validation-selected gradient step','#24a9bc','--'),
    'all_arrivals': ('All arrivals, N=400 (larger budget)','#797d80',':'),
    'frozen_initial': ('Frozen initial model','#777777','--'),
    'oracle_real': ('Pooled real-only oracle (privileged)','#252525',':'),
}
MAIN = ('random_budget','kl_frozen','kl_previous','confidence','constant_kl',
        'scheduled_kl','scheduled_gradient','frozen_initial','oracle_real')
FILTERS = ('random_budget','kl_frozen','kl_previous','confidence','frozen_initial','oracle_real')
UPDATES = ('random_budget','constant_kl','scheduled_kl','scheduled_gradient','frozen_initial','oracle_real')


def mean_se(a):
    a = np.asarray(a)
    good = np.isfinite(a)
    count = good.sum(axis=0)
    total = np.where(good,a,0).sum(axis=0)
    mean = np.divide(total,count,out=np.full(total.shape,np.nan),where=count>0)
    ss = np.where(good,(a-mean)**2,0).sum(axis=0)
    se = np.sqrt(np.divide(ss,count*(count-1),out=np.full(total.shape,np.nan),where=count>1))
    return mean,se


def csv_write(path, rows):
    if rows:
        with path.open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)


def load(root):
    data, meta = {},{}
    for case in ('balanced','minority'):
        with np.load(root/case/'trajectories.npz') as z:
            data[case] = unpack(z)
        meta[case] = json.loads((root/case/'run.json').read_text())
    return data,meta


def plot_and_report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    root = Path(root)
    data,meta = load(root)
    trajectories = meta['balanced']['trajectories']
    horizon = meta['balanced']['config']['rounds']
    n = np.arange(horizon+1)
    subtitle = f'{horizon} rounds; {trajectories} independent test trajectories; bands = ±1 SE'

    def draw(ax,case,metric,methods=MAIN,log=False):
        for method in methods:
            label,color,ls = STYLES[method]
            m,se = mean_se(data[case][method][metric])
            ax.plot(n,m,color=color,ls=ls,lw=1.8,label=label)
            ax.fill_between(n,np.maximum(1e-8 if log else 0,m-se),m+se,color=color,alpha=.09)
        ax.grid(alpha=.2)
        if log:
            ax.set_yscale('log')
        ax.set_xlabel('recursive round n (0 = initial real fit)')
        ax.set_title('50% positive prevalence' if case=='balanced' else '10% positive prevalence')

    def finish(fig,axes,title,path,methods=MAIN,bottom=.16,extra_handles=()):
        handles = [plt.Line2D([],[],color=STYLES[m][1],ls=STYLES[m][2],label=STYLES[m][0]) for m in methods]
        handles.extend(extra_handles)
        fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=8.5)
        fig.suptitle(title+'\n'+subtitle,fontsize=12)
        fig.tight_layout(rect=(0,bottom,1,.93))
        fig.savefig(root/path,dpi=170); plt.close(fig)

    fig,axes = plt.subplots(2,2,figsize=(14,9))
    for j,case in enumerate(data):
        draw(axes[0,j],case,'excess_ce',FILTERS,True)
        draw(axes[1,j],case,'excess_ce',UPDATES,True)
        axes[0,j].set_ylabel('Excess test CE (nats)\nKL selection')
        axes[1,j].set_ylabel('Excess test CE (nats)\nUpdate controls')
    finish(fig,axes,'Fresh mixed arrivals; train on exactly N=200 of B=400 rows','test_error.png')

    references = ('random_budget','all_arrivals','constant_kl','scheduled_kl','frozen_initial','oracle_real')
    fig,axes = plt.subplots(1,2,figsize=(14,5.5))
    for j,case in enumerate(data):
        draw(axes[j],case,'excess_ce',references,True)
        axes[j].set_ylabel('Excess test CE (nats)')
    finish(fig,axes,'Budget comparison: N=400 all-arrival fit is a larger-budget reference',
           'budget_comparison.png',methods=references,bottom=.20)

    fig,axes = plt.subplots(2,2,figsize=(14,9))
    for i,metric in enumerate(('reverse_kl','tv')):
        for j,case in enumerate(data):
            draw(axes[i,j],case,metric,MAIN,True)
            axes[i,j].set_ylabel('Model-to-truth KL (nats)' if metric=='reverse_kl' else 'Total variation distance')
    finish(fig,axes,'Distribution mismatch under the shared Gaussian input law','distribution.png')

    fig,axes = plt.subplots(3,2,figsize=(14,12))
    for i,metric in enumerate(('positive_precision','minority_recall','selected_real_share')):
        for j,case in enumerate(data):
            group = MAIN if metric!='selected_real_share' else ('random_budget','kl_frozen','kl_previous','confidence')
            draw(axes[i,j],case,metric,group)
            axes[i,j].set_ylabel(dict(positive_precision='Positive-class precision',minority_recall='Positive-class recall',
                                      selected_real_share='Real fraction after selection (evaluation only)')[metric])
            axes[i,j].set_ylim(-.02,1.02)
            if metric=='selected_real_share':
                axes[i,j].axhline(.2,color='#333',ls=':',lw=1)
    finish(fig,axes,'Classification quality and provenance diagnostics; precision/recall are not generative metrics',
           'selection_and_classes.png',bottom=.12)

    X = np.random.default_rng(81925).normal(size=(1024,meta['balanced']['config']['d']))
    variance = {}; variance_rows = []
    fig,axes = plt.subplots(2,2,figsize=(14,9))
    for j,case in enumerate(data):
        variance[case] = {}
        q = sigmoid(1.5*X[:,0]+prevalence_intercept(meta[case]['config']['prevalence'],1.5))
        for method in MAIN:
            theta = data[case][method]['parameters']
            v,vs = np.empty(horizon+1),np.empty(horizon+1)
            bias,prob_mse = np.empty(horizon+1),np.empty(horizon+1)
            for begin in range(0,horizon+1,8):
                a = np.swapaxes(theta[:,begin:begin+8],0,1)
                probabilities = sigmoid(a[...,:-1]@X.T+a[...,-1,None])
                end = begin+len(a)
                v[begin:end],vs[begin:end] = training_variance(probabilities)
                bias[begin:end] = ((probabilities.mean(axis=1)-q)**2).mean(axis=-1)
                prob_mse[begin:end] = ((probabilities-q)**2).mean(axis=(1,2))
            np.testing.assert_allclose(prob_mse,bias+(trajectories-1)/trajectories*v,atol=1e-14)
            variance[case][method] = dict(mean=v,se=vs,bias_squared=bias,probability_mse=prob_mse)
            label,color,ls = STYLES[method]
            axes[0,j].plot(n,v,label=label,color=color,ls=ls,lw=1.8)
            axes[0,j].fill_between(n,np.maximum(1e-9,v-vs),v+vs,color=color,alpha=.09)
            for g in n:
                variance_rows.append(dict(case=case,method=method,round=int(g),
                    training_variance=v[g],se=vs[g],bias_squared=bias[g],probability_mse=prob_mse[g]))
        axes[0,j].set_yscale('log'); axes[0,j].grid(alpha=.2)
        axes[0,j].set_ylabel('Prediction variance across training runs')
        axes[0,j].set_xlabel('recursive round n')
        axes[0,j].set_title('50% positive prevalence' if case=='balanced' else '10% positive prevalence')
        draw(axes[1,j],case,'conditional_variance')
        axes[1,j].axhline(float((q*(1-q)).mean()),color='#9a7c17',ls='-.',lw=1.2)
        axes[1,j].set_ylabel('Mean conditional label variance E[p(1−p)]')
    finish(fig,axes,'Estimation variance and conditional label variance (different quantities)','variance.png',
           extra_handles=(plt.Line2D([],[],color='#9a7c17',ls='-.',label='True conditional label variance'),))
    csv_write(root/'variance_curves.csv',variance_rows)

    curves,summary,paired = [],[],[]
    for case in data:
        for method,r in data[case].items():
            for metric,a in r.items():
                if a.ndim!=2:
                    continue
                m,se = mean_se(a)
                for g in n:
                    row = dict(case=case,method=method,metric=metric,round=int(g),
                               mean=float(m[g]),se=float(se[g]),finite_runs=int(np.isfinite(a[:,g]).sum()))
                    curves.append(row)
                    if g==horizon:
                        summary.append(row)
            if method not in ('random_budget','oracle_real','all_arrivals'):
                for comparator in ('random_budget','frozen_initial'):
                    diff = r['excess_ce'][:,-1]-data[case][comparator]['excess_ce'][:,-1]
                    m,se = mean_se(diff)
                    paired.append(dict(case=case,method=method,comparator=comparator,
                        difference=float(m),se=float(se),lower_95=float(m-1.96*se),upper_95=float(m+1.96*se)))
    csv_write(root/'curves.csv',curves); csv_write(root/'summary.csv',summary)
    csv_write(root/'paired.csv',paired)
    make_report(root,data,meta,variance)
    print(f'Wrote plots and {root/"RESULTS.md"}',flush=True)


def make_report(root,data,meta,variance):
    c = meta['balanced']['config']
    lines = ['# Week 2: fresh-arrival logistic replenishment','',
        f'{meta["balanced"]["trajectories"]} independent test trajectories per class condition; '
        f'{c["rounds"]} recursive rounds after initialization. Means ±1 SE.','',
        'Each round has 400 independent Gaussian inputs with exactly 80 new real labels and '
        '320 stochastic labels from that learner’s own previous model. The main learners '
        'train on exactly 200 current-arrival rows. Initial data size is 200, dimension 5, '
        'true slope norm 1.5, ridge 0.0001. No historical rows enter main learner training. '
        'The initial model and 256 fixed independent unlabeled reference inputs remain available. '
        'The same true task orientation across runs makes estimation variance identifiable.','',
        'The selectors never see provenance, the mixture ratio, simulator truth, or test labels. '
        'Source diagnostics are computed after selection. Later positive/negative labels are '
        'observed, potentially synthetic labels. Confidence selection uses the frozen initial '
        'logistic classifier; it is an adaptation of LSF’s scoring idea, not full diffusion LSF.','',
        'The all-arrival comparator trains on 400 rows and is explicitly a larger-budget '
        'reference. The pooled-real oracle knows provenance and accumulates all real rows; '
        'it is a privileged, larger-memory reference, not a feasible matched-budget method.','',
        '## Final excess cross-entropy','',
        '| Method | Balanced | Minority (10%) |','|---|---:|---:|']
    for method in STYLES:
        cells=[]
        for case in data:
            m,se=mean_se(data[case][method]['excess_ce'][:,-1])
            cells.append(f'{float(m):.6f} ± {float(se):.6f}')
        lines.append('| '+STYLES[method][0]+' | '+' | '.join(cells)+' |')
    lines += ['', 'The gradient control has the lowest mean error among feasible methods in '
        'the balanced condition; scheduled KL has the lowest mean in the minority condition. '
        'Constant and scheduled KL are close: their paired final-error differences have '
        'approximate 95% confidence intervals containing zero in both conditions. These '
        'results do not establish that increasing lambda is better than constant lambda.','',
        'Both KL-loss methods improve substantially beyond random-budget training and the '
        'initial model. Frozen-reference selection does not clearly outperform random '
        'selection and remains worse than freezing the initial model. Previous-reference '
        'selection and confidence selection deteriorate strongly. These outcomes concern '
        'the specific fixed-budget heuristics here, not every possible KL filter.','',
        'Confidence selection becomes overconfident: its implied label variance drops '
        'substantially, and minority recall is poor despite high positive precision. '
        'Selection does not systematically enrich the training set with fresh-real rows. '
        'Lower step KL alone does not guarantee bounded cumulative drift or accurate probabilities.','',
        '![Test error](test_error.png)','',
        '![Larger-budget comparison](budget_comparison.png)','', '## Selected update settings','',
        'Each update family is selected independently for each class condition using final '
        'sampled cross-entropy on 30 independent validation trajectories (seed 62025). '
        'Test trajectories use seed 72025. All candidates use the same validation budget and '
        'horizon; no test tuning. This assumes offline clean validation information.','',
        'Constant KL candidates: λ in {1,10,30}. Scheduled KL candidates have λ₁ in {1,10,30}, '
        'λₙ=(1+λ₁)(1+(n−1)/20)^0.6−1. Gradient candidates have initial step in {0.1,0.5,1} '
        'and decay exponent in {0,0.6}. Gradient is one full selected-batch step, not a '
        'converged fit, and its compute cost is smaller.','']
    for case in meta:
        lines.append(f'- {case}: `{json.dumps(meta[case]["settings"],sort_keys=True)}`')
    lines += ['', '## Distribution and variance diagnostics','',
        'Excess CE equals held-out true-to-model conditional KL. Reverse KL, TV, squared '
        'Hellinger, JS, and excess Brier use the same independent held-out inputs. All logarithms '
        'are natural. These compare conditional label distributions under a shared input law, '
        'not generated input coverage. FID and generative precision/recall are not applicable.','',
        '![Distribution mismatch](distribution.png)','',
        'Prediction variance uses 1,024 common independent Gaussian evaluation inputs and '
        'a fixed true teacher, with delete-one-run jackknife SE. Conditional label variance '
        'is E[p(1−p)]; lower values are not inherently better. Bias squared and probability '
        'MSE are saved alongside variance. Their finite-ensemble decomposition is checked exactly.','',
        '![Variance](variance.png)','', '## Selection and class coverage','',
        '| Condition | Selector | Real share selected | Positive recall | Positive precision |',
        '|---|---|---:|---:|---:|']
    for case in data:
        for method in ('random_budget','kl_frozen','kl_previous','confidence'):
            r = data[case][method]
            values=[mean_se(r[k][:,-1])[0] for k in ('selected_real_share','minority_recall','positive_precision')]
            lines.append('| '+case+' | '+STYLES[method][0]+' | '+' | '.join(f'{float(v):.4f}' for v in values)+' |')
    lines += ['', 'Precision/recall above are expected binary classification metrics at probability '
        'threshold 0.5, not generative precision/recall. Precision is undefined when a model '
        'predicts no positives; CSVs record NaN and the finite-run count.','',
        '![Selection and class metrics](selection_and_classes.png)','',
        '## Interpretation and limitations','',
        'The fixed-budget KL selectors use an eight-block greedy deletion path plus one uniform '
        'size-200 candidate, and keep the candidate with lowest exactly refitted KL. They do '
        'not guarantee a global optimum. Unlike the old variable-retention threshold method, '
        'they always use the fixed budget and report the attained divergence without claiming '
        'threshold feasibility. There is no cap relaxation or fallback in this objective.','',
        'All methods generate their own future labels, sharing only exogenous arrival inputs, '
        'source assignments and uniform label draws. A selected real share above 20% does not '
        'by itself imply better learning: selection may favor easy or majority examples. '
        'Confidence can remain high for biased predictions. Frozen-reference KL can preserve '
        'initial error, while previous-reference KL can allow gradual drift.','',
        'N=200 fixes supervised row budget, not total computation: KL search performs additional '
        'fits and scans all 400 candidates. Fit counts and worker times are saved. This first '
        'study is current-arrivals only, with constant real fraction; it is not archive '
        'subsampling, a declining-fresh-fraction experiment, or a language-model experiment.','',
        '## Verification and reproduction','',
        'Every fitted selected batch and KL-regularized update is checked for original-objective '
        'stationarity. Exact row budgets are asserted during simulation. Tests verify same '
        'initialization, own-generator method-order independence, deterministic sharding, '
        'horizon/evaluation invariance, no-discard equivalence, confidence scoring, selection '
        'KL versus the uniform candidate, and metric identities.','',
        'Saved `trajectories.npz` files contain parameters, selected row indices, fit counts, '
        'source diagnostics, and all metric trajectories. JSON records seeds, settings, '
        'configuration and training code hashes. CSVs include paired final-error differences '
        'against random and frozen baselines with approximate 95% confidence intervals.','',
        'The independent saved-fit audit reconstructs each arrival and own-generator label '
        'without calling the simulator or solver; see `audit.json` for checked-update counts '
        'and numerical errors.','',
        '```bash','python3 -m unittest week2.tests -v',
        'python3 -m week2.audit',
        'python3 -m week2.run --resume','python3 -m week2.run --plot-only','```','',
        '[Protocol and literature](../README.md)']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
