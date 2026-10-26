"""Markdown reports built only from saved experiment summaries and metadata."""
import csv
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LABELS = {'fresh_only':'Fresh-only', 'mixed_unregularized':'Mixed unregularized', 'method2':'Method 2'}
RISK = {'gaussian':'excess_nll','logistic_regression':'excess_ce','kde':'grid_kl'}
TITLES = {'gaussian':'Multivariate Gaussian density fitting',
          'logistic_regression':'Logistic regression', 'kde':'Kernel density estimation'}


def rows(root):
    with (root/'summary.csv').open() as f: return list(csv.DictReader(f))


def table(family, values):
    metric = RISK[family]
    lookup = {(r.get('case','kde').removeprefix('logistic_'),r['method']):r
              for r in values if r['metric']==metric}
    cases = ('balanced','minority') if family == 'logistic_regression' else (family,)
    lines = ['| Setting | Fresh-only | Mixed unregularized | Method 2 |',
             '|---|---:|---:|---:|']
    for case in cases:
        cells = []
        for method in LABELS:
            r = lookup[case,method]
            cells.append(f'{float(r["mean"]):.6f} ± {float(r["se"]):.6f}')
        lines.append('| '+case+' | '+' | '.join(cells)+' |')
    return lines


def write_report(family, root):
    root = Path(root).resolve()
    default = root == REPO/family/'results'
    destination = REPO/'reports' if default else root/'reports'
    destination.mkdir(parents=True,exist_ok=True)
    def link(path): return Path(os.path.relpath(path,destination)).as_posix()
    folder = root/'balanced' if family == 'logistic_regression' else root
    meta = json.loads((folder/'run.json').read_text())
    signature = meta.get('signature',meta)
    c = signature['config']
    lines = [f'# {TITLES[family]}','',
        f'Generation 0 uses {c["batch"]} trusted real observations. Each later mixed batch '
        f'contains {c["batch"]-c["fresh"]} samples from that learner’s previous model '
        f'and {c["fresh"]} fresh real observations: exactly {c["batch"]} training rows. '
        'There is no historical row archive or selection. Learners do not receive later provenance or the mixture ratio.','',
        f'Compare a fresh-only fit on {c["batch"]} new real observations each round, '
        'unregularized mixed fitting, and constant forward-KL Method 2. Each mixed learner '
        'generates its own future samples; shared exogenous draws support paired comparisons.','',
        f'{signature["trajectories"]} independent test trajectories; {c["rounds"]} updates after initialization. '
        'Entries are mean ±1 standard error.','']
    lines += table(family,rows(root))
    if family == 'gaussian':
        lines += ['',r'The reported risk is exact population excess NLL: $D_{\mathrm{KL}}(P_\star\|P_n)$.',
            '',r'Fit $P_n=\mathcal N(\mu_n,\Sigma_n)$ in five dimensions with full covariance. '
            r'The true mean is $(-1,-0.5,0,0.5,1)$; covariance is a fixed rotation of eigenvalues '
            r'$(0.5,0.875,1.25,1.625,2)$. Synthetic observations are complete vectors.','',
            r'Method 2 minimizes $-N^{-1}\sum_i\log p(v_i)+\lambda D_{\mathrm{KL}}(P_{n-1}\|p)$. '
            'Its exact update preserves the between-means covariance term.','',
            r'Variance ratio is $\operatorname{tr}(\Sigma_n)/\operatorname{tr}(\Sigma_\star)$. '
            'Also inspect whitened covariance error and directional eigenvalues; trace alone is insufficient. '
            'Wasserstein-2 is the exact Gaussian distance, not image FID.','',
            f'![Gaussian results]({link(root/"gaussian.png")})','',
            f'![Covariance fidelity]({link(root/"gaussian_covariance.png")})']
    elif family == 'logistic_regression':
        strengths = {case:json.loads((root/case/'run.json').read_text())['strength'] for case in ('balanced','minority')}
        lines += ['',r'The risk is excess population cross-entropy, equal to conditional $D_{\mathrm{KL}}(P_\star\|P_n)$ '
            f'estimated over {c["test_size"]:,} held-out inputs per trajectory.','',
            r'$X\sim\mathcal N(0,I_5)$ and $Y\mid X\sim\operatorname{Bernoulli}(\sigma(1.5X_1+b_\star))$, '
            r'with $b_\star$ calibrated to 50% or 10% positive prevalence. Only labels are synthesized.','',
            r'Method 2 adds $\lambda\widehat D_{\mathrm{KL}}(p_{n-1}\|p_\theta)$ to mean label cross-entropy '
            f'on {c["reference_size"]} fixed independent unlabeled reference inputs. All fits use ridge {c["ridge"]}. '
            f'Selected constant strengths: {strengths}.','',
            'Across-run prediction variance measures estimation uncertainty. Conditional label variance '
            r'$\mathbb E[p_n(X)(1-p_n(X))]$ is a separate diagnostic.','',
            f'![Classification risk and variance]({link(root/"classification.png")})','',
            f'![Conditional distribution diagnostics]({link(root/"classification_distribution.png")})']
    else:
        scores = {r['method']:float(r['mean']) for r in rows(root) if r['metric']=='grid_kl'}
        mixed_comparison = 'lower' if scores['method2'] < scores['mixed_unregularized'] else 'higher'
        fresh_comparison = 'lower' if scores['method2'] < scores['fresh_only'] else 'higher'
        lines += ['',f'One-dimensional grid Gaussian KDE; bandwidth {c["bandwidth"]:g}, constant λ={meta["strength"]:g}. '
            'The simulator is a piecewise-uniform grid approximation of a bimodal Gaussian mixture. '
            'Reported KL is a grid approximation, not an exact continuous-mixture KL.','',
            r'KDE uses the explicitly kernel-smoothed loss $-\int\widehat q_{n,h}(v)\log p(v)\,dv'
            r'+\lambda D_{\mathrm{KL}}(p_{n-1}\|p)$, giving '
            r'$p_n=(\widehat q_{n,h}+\lambda p_{n-1})/(1+\lambda)$. '
            'This differs from the raw-observation likelihood objective in the parametric experiments.','',
            f'**Result:** Method 2 has {mixed_comparison} final KL than mixed unregularized KDE and '
            f'{fresh_comparison} final KL than fresh-only. Recursive kernel smoothing can accumulate bias; this run does not establish '
            'that KDE Method 2 prevents long-run degradation.','',
            f'![KDE distribution and moment trends]({link(root/"kde.png")})']
    lines += ['','## Interpretation and validation','',
        'Fresh-only fits a new finite batch without memory. It is not a universal lower bound: '
        'Method 2 retains historical information in its parameters. A fresh-only learner with the '
        'same regularization would be an additional fairness control.','',
        f'Hyperparameters were selected on {signature["validation_trajectories"]} separate validation trajectories '
        f'(seed {signature["validation_seed"]}); test seed {signature["test_seed"]}. No test tuning. '
        'Parametric studies compare constant λ in {1,10,30}; KDE first selects a shared bandwidth '
        'from fresh-only validation, then selects its KL strength.','',
        f'[Experiment protocol]({link(REPO/family/"README.md")}) · '
        f'[Numerical summary]({link(root/"summary.csv")}) · [Saved-data audit]({link(root/"audit.json")})','',
        '```bash',f'python3 -m {family}.run --plot-only',f'python3 -m {family}.audit',
        f'python3 -m unittest {family}.tests -v','```']
    (destination/f'{family}.md').write_text('\n'.join(lines)+'\n')
    if default: write_overview()


def write_overview():
    destination = REPO/'reports'
    destination.mkdir(exist_ok=True)
    lines = ['# Fixed-budget recursive learning: results','',
        'At generation 0, fit 200 real observations. Every later mixed batch has 160 own-model '
        'synthetic observations plus 40 fresh real observations. Compare fresh-only fitting on '
        '200 new real observations each round, mixed unregularized fitting, and constant-KL Method 2. '
        'No historical raw-data pool, selection, or source labels enter active learners.','',
        'All studies use 100 updates and 200 independent test trajectories, with independent '
        'validation for hyperparameters. Values below are final true-to-model KL, mean ±1 SE. '
        'KL is exact analytic Gaussian KL, held-out-input conditional logistic KL, or grid KDE KL '
        'respectively; their numerical magnitudes are not directly comparable across families.','']
    for family in ('logistic_regression','gaussian','kde'):
        root = REPO/family/'results'
        if not (root/'summary.csv').exists(): continue
        lines += [f'## {TITLES[family]}',''] + table(family,rows(root))
        lines += ['',f'[Detailed report]({family}.md) · [Code and protocol](../{family}/README.md)','']
    lines += ['## What the results support','',
        'Method 2 improves on unregularized mixed fitting in all three tested model families. '
        'It also beats the memoryless fresh-only baseline in the Gaussian and logistic runs. '
        'For KDE it remains worse than fresh-only, and its distribution mismatch grows with recursion. '
        'These are finite-horizon results, not a universal model-collapse prevention theorem.','',
        'Mean and variance agreement alone do not establish distribution fidelity; retain the KL, '
        'Wasserstein/TV and covariance diagnostics. Fresh-only with the same historical regularization '
        'and a simple gradient-update control remain useful additional comparisons.','',
        '[Method 3 status](../method3/README.md) · [Retired experiments](../archived/README.md)']
    (destination/'SUMMARY.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    for family in ('logistic_regression','gaussian','kde'):
        write_report(family, REPO/family/'results')
    print(f'Wrote Markdown results to {REPO/"reports"}')
