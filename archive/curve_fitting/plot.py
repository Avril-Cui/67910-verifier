"""Figure: the average-only curve-fitting toy against the measured language-model results.

    python curve_fitting/average_only.py && python curve_fitting/plot.py    # writes results/toy_vs_lm.png

Left: effective sample size per generation (the main learner, three seeds, from reports/tinystory_diagnose.json).
Right: gain per fresh story from one update, starting from a model trained on real data and from the generation-6
learner (reports/tinystory_batch0_summary.json and tinystory_batch6_summary.json).
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
REPORTS = HERE.parent / 'reports'
INK, SECONDARY, GRID, TOY, LM = '#191919', '#666666', '#e6e6e6', '#257de0', '#f47230'


def lm_recursion():
    """Mean over seeds of m_eff/N per generation for the warm-start matched-mask learner."""
    d = json.loads((REPORTS / 'tinystory_diagnose.json').read_text())
    sizes, nll = np.array(d['reference']['sizes'], float), np.array(d['reference']['test_nll'])
    stories = sizes[np.argmin(np.abs(sizes - 10000))]
    meff = lambda x: np.exp(np.interp(x, nll[::-1], np.log(sizes)[::-1]))/stories
    seeds = {}
    for entry in d['entries'].values():
        if entry['kind'] == 'matched':
            seeds.setdefault(entry['seed'], {})[entry['generation']] = meff(entry['test_nll'])
    generations = sorted(set.intersection(*(set(v) for v in seeds.values())))
    return generations, [float(np.mean([v[g] for v in seeds.values()])) for g in generations]


def lm_level(name):
    """Gain per fresh story by batch size from a batch-size run's summary."""
    d = json.loads((REPORTS / f'tinystory_{name}_summary.json').read_text())
    out = {}
    for label, method in d['methods'].items():
        fresh = int(re.search(r'([\d,]+) fresh stories', label).group(1).replace(',', ''))/10000
        before, after = method['measured_meff_over_N'][:2]
        out[fresh] = (after - before)/fresh
    return dict(sorted(out.items()))


def main():
    toy = json.loads((HERE / 'results/average_only.json').read_text())
    rows = toy['mixed']['rows']
    generations, lm = lm_recursion()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': GRID, 'text.color': INK,
                         'axes.labelcolor': SECONDARY, 'xtick.color': SECONDARY, 'ytick.color': SECONDARY})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 5.4), gridspec_kw={'width_ratios': [1.2, 1], 'wspace': 0.28})
    fig.patch.set_facecolor('white')
    n = [r['generation'] for r in rows]
    a.plot(n, [r['theory'] for r in rows], color=SECONDARY, lw=1.6, ls=(0, (5, 3)), zorder=2)
    a.plot(n, [r['average_only'] for r in rows], color=TOY, lw=2.2, zorder=3)
    a.plot(generations, lm, 'o', color=LM, ms=5.5, markeredgecolor='white', markeredgewidth=0.8, zorder=4)
    a.text(20.3, rows[-1]['theory'], 'Theory\n= toy with all error noise\n= toy with the archive',
           color=SECONDARY, fontsize=8.8, va='center')
    a.text(20.3, rows[-1]['average_only'] - 0.12, 'Toy: student can only\naverage', fontsize=8.8, va='center')
    a.text(20.3, lm[-1] + 0.06, 'Language model\n(measured)', fontsize=8.8, va='center')
    a.set_xlim(0, 27.2)
    a.set_ylim(0.9, 6.4)
    a.set_xticks([0, 5, 10, 15, 20])
    a.set_xlabel('Generation')
    a.set_ylabel('Effective sample size (units of N)')
    a.set_title('The toy tracks the language model for about eight\ngenerations, then the language model does better',
                loc='left', fontsize=11.5, fontweight='bold', pad=12)
    x = toy['batches']
    for key, run in (('real_data_1N', 'batch0'), ('learner_generation_6', 'batch6')):
        measured = lm_level(run)
        b.plot(x, toy['level_test'][key], color=TOY, lw=2.2, zorder=3)
        b.plot(list(measured), list(measured.values()), 'o', color=LM, ms=6.5, markeredgecolor='white',
               markeredgewidth=0.8, zorder=4)
    b.axhline(1, color=SECONDARY, lw=1.2, ls=(0, (5, 3)), zorder=1)
    b.text(0.118, 1.015, 'theory: 1', color=SECONDARY, fontsize=8.8, va='bottom')
    b.text(0.42, 0.905, 'start: model trained on real data', fontsize=9, va='bottom')
    b.text(0.118, 0.60, 'start: learner at generation 6', fontsize=9, va='bottom')
    b.set_xscale('log')
    b.set_xticks(x)
    b.set_xticklabels([f'{v:g}' for v in x])
    b.minorticks_off()
    b.set_ylim(0, 1.12)
    b.set_xlim(0.11, 2.3)
    b.set_xlabel('Size of the fresh batch (units of N)')
    b.set_ylabel('Gain per fresh story from one update')
    b.set_title('Same-quality models learn differently\ndepending on how they were built',
                loc='left', fontsize=11.5, fontweight='bold', pad=12)
    handles = [Line2D([0], [0], color=TOY, lw=2.2, label=f'Toy (curve fitting, α = {toy["alpha"]:.2f}, nothing fitted)'),
               Line2D([0], [0], marker='o', color='none', markerfacecolor=LM, markeredgecolor='white', ms=7,
                      label='Language model (measured)')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.045, 0.995), ncol=2, frameon=False, fontsize=9.5)
    for ax in (a, b):
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.80, bottom=0.12)
    out = HERE / 'results/toy_vs_lm.png'
    fig.savefig(out, dpi=200, facecolor='white')
    print(f'saved {out}')
    shown = (1, 3, 6, 8, 12, 20)
    print('generation       ', ' '.join(f'{g:5d}' for g in shown))
    print('toy average-only ', ' '.join(f'{rows[g]["average_only"]:5.2f}' for g in shown))
    print('language model   ', ' '.join(f'{lm[generations.index(g)]:5.2f}' for g in shown))
    for key, run in (('real_data_1N', 'batch0'), ('learner_generation_6', 'batch6')):
        print(f'{key}: toy', ' '.join(f'{v:.2f}' for v in toy['level_test'][key]),
              '| LM', ' '.join(f'{v:.2f}' for v in lm_level(run).values()))


if __name__ == '__main__':
    main()
