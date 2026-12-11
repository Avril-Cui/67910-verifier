"""Copy loss and absorption loss in the language model, for writeup/final (Section 8).

  python3 figures/final_lm_causes.py

Writes writeup/final/fig_lm_causes.pdf (and .png), three panels of m_eff / N by generation (TinyStories, N = 10,000
stories, f = 0.5, growing anchor lambda_n = (1 + n f^2)/f - 1):
  (a) copy-only controls (the anchor alone, no fresh data; an exact copy stays at 1): lineages trained from scratch,
      with a warm start and the standard dropout-free teacher, and with a warm start and matched dropout masks (1 seed
      each); and the matched control: one copy-only step from scratch (open circle) from each of eight models of the
      from-scratch anchored learner (dots), trained on that learner's own batch of the next generation (its fresh and
      synthetic stories, and the extra anchor contexts) with the cross-entropy switched off, so that the anchor is the
      only loss; the drop is the copy loss of the learner's own next generation;
  (b) the anchored learners over 20 generations: from scratch (2 seeds), warm start with the standard teacher (2 seeds)
      and with matched masks (3 seeds, band: lowest to highest seed), and no anchor from scratch (2 seeds; 12
      generations, or 20 once reports/tinystory_noanchor20_summary.json has been fetched); dotted in the colour of the from-scratch learner: Lemma 5.1 of the paper driven by the matched
      copy loss of panel (a), interpolated between the measured generations, with nothing fitted; dashed: the ceiling
      of Proposition 5.4 for its mean over generations 2-4; dotted in the colour of the learner with no anchor: Proposition 5.2 with a = 1;
  (c) the matched-mask learner over 40 generations (seed 3100; band: the three seeds through generation 20) between
      the exact-copy theory 1 + n f^2 and the averaging-only learner [(1 - alpha) + alpha / (1 + n f^2)]^(-1/alpha)
      with the learning-curve exponent alpha = 0.40 (the region between the two is shaded), with the square-root
      form sqrt(1 + 2 n f^2).
Past 4N (generation 29 on) the test loss is converted with the 6N and 8N fits of reports/tinystory_sweepx_curve.json,
as in figures/final_lm_40.py. Below 0.25N (the from-scratch control after generation 17) it is converted with the
1,250- to 2,500-story fits of reports/tinystory_sweeplow_curve.json, when that file has been fetched. The copy loss of a copy-only step is the rise of N / m_eff from the teacher to the copy.
Data, nothing is refitted: reports/tinystory_{scratch12,growing20,control20,evalmode20,warmmatch,warmmatch2,warmmatch3,
warm40}_summary.json, reports/tinystory_copymix{00,01,03,05,08,11,15,19}_summary.json (the matched control),
reports/tinystory_copystep{...}_summary.json (the same step anchored on the teacher's samples only; printed for the
appendix table, not drawn) and reports/tinystory_sweepx_curve.json.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'writeup' / 'final'
plt.rcParams.update({    # the two-pager style (figures/two_pager.py)
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 6.4,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65, 'axes.edgecolor': '#A9B1BB',
    'text.color': '#243447', 'axes.labelcolor': '#243447', 'xtick.color': '#526171', 'ytick.color': '#526171',
    'grid.color': '#DAE1E8', 'grid.linewidth': .6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})
DEGRADATION, SATURATION, VANISHING, OTHER, INK = '#B5351B', '#C47F00', '#2F5FD0', '#6B7A8C', '#243447'
f, ALPHA, STORIES = 0.5, 0.40, 10000


def method(run, name):
    data = json.loads((ROOT / 'reports' / f'tinystory_{run}_summary.json').read_text())['methods']
    return next(e for k, e in data.items() if k.endswith(f'[{name}]') or k == name)


def sizes(entry):
    return np.array([np.nan if x is None else x for x in entry['measured_meff_over_N']], dtype=float)


def strength(n):
    return (1 + n * f * f) / f - 1


STEPS = (0, 1, 3, 5, 8, 11, 15, 19)          # generations of the from-scratch learner that a copy-only step starts from


def matched_copy_loss(generations=20, run='copymix', name='copymixctx2ep2'):
    """Copy loss of the learner's own generations, from one copy-only step each; interpolated in between.

    run 'copymix': the step is anchored on the learner's own batch (the matched control). run 'copystep' (name
    'distillctx2ep2'): it is anchored on samples of its teacher only.

    Returns the loss at generations 1..generations (units of the generation-0 risk) and, per step, the generation of
    the teacher, its m_eff / N and the copy's."""
    steps = []
    for k in STEPS:
        teacher, copy = method(f'{run}{k:02d}', name)['measured_meff_over_N']
        steps.append((k, teacher, copy))
    at = np.array([k + 1 for k, _, _ in steps])
    loss = np.array([1 / copy - 1 / teacher for _, teacher, copy in steps])
    return np.interp(np.arange(1, generations + 1), at, loss), steps


def with_copy_loss(loss):
    """Lemma 5.1 with a copy loss at every generation (units of the generation-0 risk)."""
    V, out = 1.0, [1.0]
    for n, tau2 in enumerate(loss, 1):
        a = 1 / (1 + strength(n))
        V = (1 - f * a) ** 2 * (V + tau2) + a * a
        out.append(1 / V)
    return np.array(out)


def ceiling(tau2):
    return 2 / (-tau2 + np.sqrt(tau2 ** 2 + 4 * tau2 / f ** 2))


control = method('control20', 'distillctx2ep2')
controls = {'scratch': sizes(control), 'standard': sizes(method('evalmode20', 'wcp')),
            'matched': sizes(method('warmmatch', 'wmcp'))}
low = ROOT / 'reports' / 'tinystory_sweeplow_curve.json'
if low.exists():
    # The main learning curve ends at 2,500 stories (0.25 N), and the control falls below it. The low sweep (the main
    # sweep's settings at 1,250, 1,875 and 2,500 stories) converts its test loss there, linearly in log m as above it.
    curve = json.loads(low.read_text())
    log_m, at_m = np.log(np.array(curve['sizes']) / STORIES), np.array(curve['test_nll'])
    rising = np.argsort(at_m)
    below = np.isnan(controls['scratch'])
    controls['scratch'][below] = np.exp(np.interp(np.array(control['test_nll'])[below], at_m[rising], log_m[rising],
                                                  right=np.nan))
scratch, standard = sizes(method('growing20', 'klgrowctx2ep2')), sizes(method('evalmode20', 'wf_grow'))
matched = np.array([sizes(method(r, 'wm_grow')) for r in ('warmmatch', 'warmmatch2', 'warmmatch3')])
longer = (ROOT / 'reports' / 'tinystory_noanchor20_summary.json').exists()   # the same learner continued to 20
unanchored = sizes(method('noanchor20' if longer else 'scratch12', 'Mixed unregularized'))
loss, steps = matched_copy_loss()
predicted = with_copy_loss(loss)
early = float(loss[1:4].mean())                                    # generations 2-4

long = method('warm40', 'wm_grow')                                  # 40 generations; past 4N use the longer curve
nll, forty = np.array(long['test_nll']), sizes(long)
extra = json.loads((ROOT / 'reports' / 'tinystory_sweepx_curve.json').read_text())
at = dict(zip(extra['sizes'], extra['test_nll']))
grid, losses = np.log([4, 6, 8]), np.array([long['predicted_test_nll'][12], at[60000], at[80000]])
beyond = np.isnan(forty)
forty[beyond] = np.exp(np.interp(nll[beyond], losses[::-1], grid[::-1]))
first = int(np.argmax(beyond))

LABELS = {'scratch': 'From scratch', 'standard': 'Warm start, standard teacher', 'matched': 'Warm start, matched masks'}
COLORS = {'scratch': SATURATION, 'standard': OTHER, 'matched': VANISHING}
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5))
fig.subplots_adjust(left=.06, right=.965, bottom=.235, top=.91, wspace=.3)


def end(ax, x, y, text=None, lift=0.0):
    ax.annotate(text or (f'{y:.2f}'), (x, y), xytext=(x * 1.025, y + lift), va='center', fontsize=6.4, color=INK,
                annotation_clip=False)


ax = axes[0]                                                        # (a) copy-only controls
ax.axhline(1, color=INK, lw=.6, ls=':', zorder=1)
for key in ('matched', 'standard', 'scratch'):
    v = controls[key]
    ax.plot(np.arange(len(v)), v, '-', color=COLORS[key], lw=1.7, alpha=.9, label=LABELS[key])
    last = int(np.max(np.nonzero(~np.isnan(v))))
    end(ax, 20, v[last], lift=.03 if key == 'standard' else (-.03 if key == 'scratch' else 0))
for k, teacher, copy in steps:                                      # the matched control: one copy-only step each
    ax.plot([k, k + 1], [teacher, copy], '-', color=SATURATION, lw=.8, alpha=.9, zorder=6)
ax.plot([k for k, _, _ in steps], [teacher for _, teacher, _ in steps], 'o', color=SATURATION, ms=2.2, zorder=7)
ax.plot([k + 1 for k, _, _ in steps], [copy for _, _, copy in steps], 'o', color='white', ms=3.2, mec=SATURATION,
        mew=.9, zorder=7, clip_on=False, label="One step from the learner's model")
ax.set(title='(a) Copy-only controls', xlim=(0, 20), ylim=(0, 2.4), ylabel=r'$m_{\mathrm{eff}}/N$')
ax.set_yticks([0, .5, 1, 1.5, 2])
ax.legend(loc='upper left', frameon=False, handlelength=1.4, borderaxespad=.1, labelspacing=.25)

ax = axes[1]                                                        # (b) the anchored learners, 20 generations
n = np.arange(21)
ax.plot(n, 1 + n * f * f, ':', color=INK, lw=1.1, zorder=6)
ax.axhline(ceiling(early), color=SATURATION, lw=.7, ls=(0, (4, 2)), zorder=1)
ax.fill_between(n, matched.min(0), matched.max(0), color=VANISHING, alpha=.2, lw=0)
ax.plot(n, matched.mean(0), '-', color=VANISHING, lw=1.7, alpha=.9, label=LABELS['matched'])
ax.plot(n, standard, '-', color=OTHER, lw=1.7, alpha=.9, label=LABELS['standard'])
ax.plot(n, scratch, '-', color=SATURATION, lw=1.7, alpha=.9, label=LABELS['scratch'])
ax.plot(np.arange(len(predicted)), predicted, ':', color=SATURATION, lw=1.1, zorder=5)
ax.plot(np.arange(len(unanchored)), unanchored, '-', color=DEGRADATION, lw=1.7, alpha=.9, label='From scratch, no anchor')
refit = [1.0]                                                       # no anchor: Proposition 5.2 with a = 1
for _ in range(len(unanchored) - 1):
    refit.append(1 / ((1 - f) ** 2 / refit[-1] + 1))
ax.plot(np.arange(len(refit)), refit, ':', color=DEGRADATION, lw=1.1, zorder=5)
end(ax, 20, matched.mean(0)[-1]); end(ax, 20, standard[-1]); end(ax, 20, scratch[-1])
if len(unanchored) > 20:                                           # at the right edge, below the from-scratch label
    end(ax, 20, unanchored[20], lift=-.15)
else:
    ax.annotate(f'{unanchored[-1]:.2f}', (len(unanchored) - 1, unanchored[-1]),
                xytext=(len(unanchored) - .6, unanchored[-1] - .02), va='center', fontsize=6.4, color=INK)
ax.set(title='(b) Growing anchor', xlim=(0, 20), ylim=(0, 7.8))
ax.set_yticks(range(0, 7, 2))
ax.legend(loc='upper left', frameon=False, handlelength=1.4, borderaxespad=.1, labelspacing=.25)

ax = axes[2]                                                        # (c) the exact copy, 40 generations
G = len(forty) - 1
n = np.arange(G + 1)
x = n * f * f
averaging = ((1 - ALPHA) + ALPHA / (1 + x)) ** (-1 / ALPHA)
ax.plot(n, 1 + x, ':', color=INK, lw=1.1, zorder=6, label=r'$1+nf^2$')
ax.plot(n, averaging, ':', color=SATURATION, lw=1.1, zorder=5, label='Averaging only')
ax.plot(n, np.sqrt(1 + 2 * x), '-.', color=INK, lw=.9, zorder=5, label=r'$\sqrt{1+2nf^2}$ (empirical)')
ax.fill_between(n, averaging, 1 + x, color=OTHER, alpha=.13, lw=0, zorder=0)   # between the two limits of Section 5.4
ax.fill_between(np.arange(21), matched.min(0), matched.max(0), color=VANISHING, alpha=.2, lw=0)
ax.plot(n, forty, '-', color=VANISHING, lw=1.7, alpha=.9, zorder=4, label='Matched masks')
end(ax, G, forty[-1])
end(ax, G, averaging[-1], lift=-.12)
ax.set(title='(c) Exact copy, 40 generations', xlim=(0, G), ylim=(0, 6.6))
ax.set_yticks(range(0, 7, 2))
handles, names = ax.get_legend_handles_labels()
order = [3, 0, 2, 1]
ax.legend([handles[i] for i in order], [names[i] for i in order], loc='lower right', frameon=False, handlelength=1.6,
          borderaxespad=.3, labelspacing=.25)
for ax in axes:
    ax.grid(True, axis='y')
    ax.tick_params(width=.6, length=2.5, pad=2)
    ax.set_xlabel('Generation $n$', labelpad=1)
    ax.set_xticks(range(0, int(ax.get_xlim()[1]) + 1, 5 if ax.get_xlim()[1] <= 20 else 10))
STYLE = '#526171'                                                   # line styles, explained once under the panels
fig.legend([plt.Line2D([], [], color=STYLE, lw=1.7), plt.Line2D([], [], color=STYLE, lw=1.1, ls=':'),
            plt.Line2D([], [], color=STYLE, lw=.8, ls=(0, (4, 2)))],
           ['Measured', 'Theory, nothing fitted', 'Ceiling from theory'], loc='lower center', bbox_to_anchor=(.5, 0),
           ncol=3, frameon=False, handlelength=2.4, columnspacing=2.4, fontsize=6.8)
OUT.mkdir(parents=True, exist_ok=True)
for suffix, options in (('pdf', {}), ('png', dict(dpi=250, facecolor='white'))):
    fig.savefig(OUT / f'fig_lm_causes.{suffix}', **options)

show = [1, 4, 6, 12, 17, 20]
print('controls   ', {k: np.round(v[[1, 4, 12, 17, 20]], 2) for k, v in controls.items()})
print('matched copy loss at generations', [k + 1 for k, _, _ in steps], ':',
      np.round([1 / copy - 1 / teacher for _, teacher, copy in steps], 3), f' mean over 2-4 (interpolated): {early:.3f}')
print('   models copied', np.round([teacher for _, teacher, _ in steps], 2), 'copies', np.round([copy for _, _, copy in steps], 2))
samples_loss, samples_steps = matched_copy_loss(run='copystep', name='distillctx2ep2')
print("the same step anchored on the teacher's samples only:", np.round([1 / copy - 1 / teacher for _, teacher, copy in samples_steps], 3),
      'copies', np.round([copy for _, _, copy in samples_steps], 2),
      'recursion from generation 0', np.round(with_copy_loss(samples_loss)[[k + 1 for k, _, _ in steps]], 2))
lineage = np.diff(1 / controls['scratch'])
print('copy loss of the control lineage at the same generations:', np.round(lineage[[k for k, _, _ in steps]], 3),
      'control at 16-20', np.round(controls['scratch'][16:], 3))
one = [1 / ((1 - f / (1 + strength(k + 1))) ** 2 * (1 / teacher + 1 / copy - 1 / teacher) + (1 / (1 + strength(k + 1))) ** 2)
       for k, teacher, copy in steps]
print('one step ahead from the learner\'s own model:', np.round(one, 2), 'measured', np.round(scratch[[k + 1 for k, _, _ in steps]], 2))
print(f'ceiling for that copy loss: {ceiling(early):.2f} N')
print('from scratch', np.round(scratch[show], 2), f'peak {np.nanmax(scratch):.2f} at {int(np.nanargmax(scratch))}')
print('predicted at the measured generations', np.round(predicted[[k + 1 for k, _, _ in steps]], 2),
      'largest gap through 20:', np.abs(predicted - scratch[:len(predicted)]).max().round(3))
print('predicted   ', np.round(predicted[[1, 4, 6, 12, 17, 20]], 2), f'peak {predicted.max():.2f} at {int(predicted.argmax())};',
      'largest gap through 6:', np.abs(predicted - scratch[:len(predicted)])[:7].max().round(3),
      'through 12:', np.abs(predicted - scratch[:len(predicted)])[:13].max().round(3))
print('standard    ', np.round(standard[show], 2), f'peak {standard.max():.2f} at {int(standard.argmax())}')
print('matched     ', np.round(matched.mean(0)[show], 2), 'seeds at 20:', np.round(matched[:, -1], 2))
print('no anchor   ', np.round(unanchored[[1, 4, 12]], 2), 'predicted', np.round(np.array(refit)[[1, 4, 12]], 2))
print('40 gens     ', np.round(forty[[10, 20, 30, 40]], 2), 'averaging only', np.round(averaging[[10, 20, 30, 40]], 2),
      f'limit {(1 - ALPHA) ** (-1 / ALPHA):.2f}', 'sqrt', np.round(np.sqrt(1 + 2 * x)[[10, 20, 30, 40]], 2),
      'first generation above the averaging-only limit:', int(np.argmax(forty > (1 - ALPHA) ** (-1 / ALPHA))),
      'largest gap to sqrt form:', np.abs(forty / np.sqrt(1 + 2 * x) - 1).max().round(3),
      'efficiency', np.round((forty / (1 + f * n))[[10, 20, 30, 40]], 2), 'first past 4N:', first)
