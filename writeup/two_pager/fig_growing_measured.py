"""Appendix figure: measured effective sample size over 12 generations for the constant (lambda=5) and
growing anchors, against the copy-loss recursion (Eq. 3) driven by the both-fixes copy-only control
(tau^2 = -0.06, 0.078, 0.083, 0.088 at generations 1-4, held at 0.088 afterwards), and the Prop. 3 ceiling. Reads long_summary.json and growing_summary.json."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

f, tau, G = .5, .088, 12
C = list(json.load(open('long_summary.json'))['methods'].values())[0]
R = list(json.load(open('growing_summary.json'))['methods'].values())[0]
SIZES = np.array([2500, 3750, 5000, 7500, 10000, 15000, 20000, 30000, 40000.])
SWEEP = np.array([3.0012, 2.7300, 2.5472, 2.3426, 2.2107, 2.0546, 1.9524, 1.8327, 1.7549])
meff = lambda ce: np.exp(np.interp(ce, SWEEP[::-1], np.log(SIZES[::-1]))) / 1e4


TAUS = [-.06, .078, .083] + [tau] * (G - 3)  # measured by the both-fixes copy-only control (generations 1-4)


def predict(lams):  # Eq. (3) in units of the initial risk: V = N / m_eff
    V, out = 1., [1.]
    for lam, t in zip(lams, TAUS):
        a = 1 / (1 + lam); V = (1 - f * a) ** 2 * (V + t) + a * a; out.append(1 / V)
    return np.array(out)


ceiling = 1 / (.5 * (-tau + np.sqrt(tau ** 2 + 4 * tau / f ** 2)))
n = np.arange(G + 1)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 8,
                     'axes.titlesize': 9.5, 'axes.titleweight': 'bold', 'axes.labelweight': 'bold',
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
PURPLE, ORANGE, GREY = '#5b4ab1', '#f4b47a', '#7d8793'
fig, ax = plt.subplots(figsize=(3.3, 2.35))
fig.subplots_adjust(left=.15, right=.97, bottom=.36, top=.9)
for d, color, lams, name in [(C, PURPLE, [5] * G, 'Constant KL'),
                             (R, ORANGE, [1 + k / 2 for k in range(1, G + 1)], 'Growing KL')]:
    ce, se = np.array(d['test_nll']), np.array(d['standard_error'])
    ax.fill_between(n, meff(ce + se), meff(ce - se), color=color, alpha=.25, lw=0)
    ax.plot(n, meff(ce), color=color, lw=2.4, label=f'{name}, measured')
    ax.plot(n, predict(lams), color=color, lw=1.3, ls='-.', label=f'{name}, Eq. (3)')
ax.axhline(ceiling, color=GREY, ls='--', lw=1, label=f'Prop. 3 ceiling ({ceiling:.2f}N)')
ax.axhline(1, color=GREY, ls=':', lw=.9)
ax.set(xlim=(0, G), ylim=(.95, 1.9), xticks=range(0, G + 1, 2), xlabel='Generation $n$',
       ylabel=r'$m_{\mathrm{eff}}/N$', title='Effective samples, 12 generations')
ax.grid(True, ls='--', lw=.5, alpha=.6)
ax.legend(loc='upper center', bbox_to_anchor=(.45, -.25), ncol=2, frameon=True, fontsize=6.3, columnspacing=.8,
          handlelength=2.2, edgecolor='#cccccc')
fig.savefig('fig_growing_measured.pdf'); fig.savefig('fig_growing_measured.png', dpi=250)
print('ceiling', round(ceiling, 3))
print('growing pred', predict([1 + k / 2 for k in range(1, G + 1)]).round(3))
print('constant pred', predict([5] * G).round(3))
print('growing meas', meff(np.array(R['test_nll'])).round(3))
