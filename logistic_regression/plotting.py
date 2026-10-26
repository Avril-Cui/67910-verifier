"""Classification error, across-run prediction variance and label spread."""
import numpy as np
from _shared.plotting import Figures, STYLES
from _shared.stats import csv_write
from _shared.reporting import write_report
from .model import sigmoid, prevalence_intercept
from .metrics import training_variance, conditional_moments


def plot_and_report(root):
    f = Figures(root, ('balanced', 'minority'))
    c, n = f.config, f.n
    X = np.random.default_rng(123025).normal(size=(1024, c['d']))
    variance_rows = []
    fig, axes = f.plt.subplots(2, 2, figsize=(13, 8))
    for j, case in enumerate(('balanced','minority')):
        f.draw(axes[0,j], case, 'excess_ce', True)
        axes[0,j].set_ylabel('Excess test CE = true→model KL (nats)')
        axes[0,j].set_title('Balanced labels' if j == 0 else 'Minority labels (10%)')
        for method, (label, color, line) in STYLES.items():
            theta = f.data[case][method]['parameters']
            value, se = np.empty(len(n)), np.empty(len(n))
            for start in range(0, len(n), 8):
                a = theta[:,start:start+8].swapaxes(0,1)
                p = sigmoid(a[...,:-1]@X.T+a[...,-1,None])
                value[start:start+len(a)], se[start:start+len(a)] = training_variance(p)
            axes[1,j].plot(n, value, color=color, ls=line, label=label, lw=2)
            axes[1,j].fill_between(n, np.maximum(1e-12,value-se), value+se, color=color, alpha=.12)
            variance_rows.extend(dict(case=case,method=method,generation=int(g),mean=value[g],se=se[g]) for g in n)
        axes[1,j].set_yscale('log'); axes[1,j].grid(alpha=.2)
        axes[1,j].set(xlabel='generation n', ylabel='Prediction variance across training runs')
    f.finish(fig, 'Logistic regression: exact-N batches, without subsampling', 'classification.png')
    csv_write(f.root/'prediction_variance.csv', variance_rows)
    fig, axes = f.plt.subplots(2, 2, figsize=(13, 8))
    for j, case in enumerate(('balanced','minority')):
        f.draw(axes[0,j], case, 'tv'); axes[0,j].set_ylabel('Conditional total variation distance')
        axes[0,j].set_title('Balanced labels' if j == 0 else 'Minority labels (10%)')
        f.draw(axes[1,j], case, 'conditional_variance')
        axes[1,j].set_ylabel('Implied conditional label variance E[p(1−p)]')
        truth = np.r_[1.5,np.zeros(c['d']-1),prevalence_intercept(.5 if j == 0 else .1,1.5)]
        axes[1,j].axhline(float(conditional_moments(truth)[1]),color='#9a7c17',ls=':')
    f.finish(fig, 'Logistic conditional diagnostics (gold dotted line = true variance)', 'classification_distribution.png')
    f.tables('excess_ce')
    write_report('logistic_regression', f.root)
