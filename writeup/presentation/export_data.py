"""Export the series the slides chart, as data.js, from the same saved results the paper's figures use.

  python3 writeup/presentation/export_data.py      # run from the repository root

Reads (nothing is refitted):
  figures/final_causes.py inputs     the three causes in tractable models, as in the paper's Figure 1 (slide 6)
  figures/final_lm_causes.py inputs  the language model, as in the paper's Figure 2 (slides 7-9)
  figures/two_pager.py, final_report.py, final_lm_warm.py   the learning-curve read-across (backup slide)
"""
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'figures'))
OUT = Path(__file__).resolve().parent / 'data.js'

# The figure scripts draw and save on import. Disable saving so writeup/final is never touched, silence their
# printing, and keep only their arrays.
import matplotlib                   # noqa: E402
matplotlib.use('Agg')
import matplotlib.figure            # noqa: E402
matplotlib.figure.Figure.savefig = lambda *a, **k: None
with redirect_stdout(io.StringIO()):
    import final_causes as fc       # noqa: E402
    import final_lm_causes as fl    # noqa: E402
    sys.argv = [sys.argv[0], '--lm-only']
    import final_report as fr       # noqa: E402
    import final_lm_warm as fw      # noqa: E402
import two_pager as tp              # noqa: E402

r = lambda a, k=4: [None if (x is None or not np.isfinite(x)) else round(float(x), k) for x in a]
STEP = 2                            # tractable models: every 2nd of 300 generations

# --- slide 6: one cause at a time (paper Figure 1) ----------------------------------------------------------------
def panel(arms, keys, theory, **more):
    out = {'n': list(range(0, len(theory), STEP)), 'theory': r(theory[::STEP], 3), **more}
    for key, (label, color, mean, low, high, prediction) in zip(keys, arms):
        out[key] = r(mean[::STEP], 3)
        if prediction is not None:
            out[key + '_pred'] = r(prediction[::STEP], 3)
    return out


arms_a, theory_a = fc.trust()
arms_b, theory_b, ceiling_b, kappa = fc.copy()
arms_c, theory_c, ceiling_c = fc.absorption()
causes = {
    'trust': panel(arms_a, ('growing', 'constant', 'none'), theory_a),
    'copy': panel(arms_b, ('fading', 'best', 'growing'), theory_b, ceiling=round(float(ceiling_b), 3), kappa=kappa),
    'absorption': panel(arms_c, ('evidence', 'root', 'fixed'), theory_c, ceiling=round(float(ceiling_c), 3),
                        f=float(fc.FRESH_C)),
}

# --- slides 7-9: the language model (paper Figure 2) --------------------------------------------------------------
refit = [1.0]                       # no anchor: Proposition 5.2 with a = 1
for _ in range(len(fl.unanchored) - 1):
    refit.append(1 / ((1 - fl.f) ** 2 / refit[-1] + 1))
lm = {
    'f': fl.f, 'alpha': fl.ALPHA,
    'scratch': r(fl.scratch, 6), 'standard': r(fl.standard, 6), 'unanchored': r(fl.unanchored, 6), 'refit': r(refit, 6),
    'matched': r(fl.matched.mean(0), 6), 'matched_lo': r(fl.matched.min(0), 6), 'matched_hi': r(fl.matched.max(0), 6),
    'predicted': r(fl.predicted, 6), 'ceiling': round(float(fl.ceiling(fl.early)), 3), 'early_copy_loss': round(fl.early, 3),
    'controls': {k: r(v, 6) for k, v in fl.controls.items()},
    'steps': [[k, round(float(t), 6), round(float(c), 6)] for k, t, c in fl.steps],
    'forty': r(fl.forty, 6),
}

# --- backup: real-data learning curve, and two learners' measured test loss at the same generation ---------------
GEN = 12
matched_ce = [fw.method(run, 'wm_grow')['test_nll'][GEN] for run in ('warmmatch', 'warmmatch2', 'warmmatch3')]
curve_lm = {'m_over_N': r(tp.SIZES / 1e4, 3), 'test_ce': r(tp.SWEEP, 4), 'gen': GEN, 'f': 0.5,
            'unreg_ce': round(float(fr.S12['Mixed unregularized']['test_nll'][GEN]), 4),
            'matched_ce': round(float(np.mean(matched_ce)), 4)}

# --- slide 9, card 2: risk of the matched-mask learner against two predictions -------------------------------------
# Risk = test NLL minus the floor c of the paper's power-law fit (Appendix D). V_0 is the noise of generation 0 from
# the three-seed probability average (Appendix D, "Noise and systematic error"): 3/2 times the gap to one model.
FLOOR = 1.137
nll = np.array([fw.method(run, 'wm_grow')['test_nll'][:21] for run in ('warmmatch', 'warmmatch2', 'warmmatch3')])
ens0 = json.loads((ROOT / 'reports' / 'tinystory_ensemble.json').read_text())['generations']['0']
risk = nll.mean(0) - FLOOR
V0 = 1.5 * (np.mean(ens0['single_nll']) - ens0['mixture_nll'][-1])
n20 = np.arange(21)
noise_risk = {'n': n20.tolist(), 'measured': r(risk, 4), 'R0': round(float(risk[0]), 4), 'V0': round(float(V0), 4),
              'all_noise': r(risk[0] / (1 + n20 * fl.f ** 2), 4),                 # B = 0: Proposition 5.3
              'with_B': r(risk[0] - V0 + V0 / (1 + n20 * fl.f ** 2), 4)}          # B fixed: Proposition 5.4(i)

data = {'causes': causes, 'lm': lm, 'curve': curve_lm, 'noise_risk': noise_risk}
OUT.write_text('// generated by export_data.py; do not edit by hand\nwindow.DECK_DATA = ' + json.dumps(data) + ';\n')
print(OUT)
last = lambda d, keys: {k: d[k][-1] for k in keys}
print('trust     ', last(causes['trust'], ('growing', 'constant', 'none', 'theory')))
print('copy      ', last(causes['copy'], ('fading', 'best', 'growing')), 'ceiling', causes['copy']['ceiling'])
print('absorption', last(causes['absorption'], ('evidence', 'root', 'fixed', 'theory')), 'ceiling', causes['absorption']['ceiling'])
n = np.arange(len(fl.forty))
print('lm n=20   ', last(lm, ('matched', 'standard', 'scratch', 'predicted')), 'no anchor', lm['unanchored'][-1],
      'ceiling', lm['ceiling'], 'peaks', round(float(np.nanmax(fl.scratch)), 2), round(float(np.nanmax(fl.standard)), 2))
print('risk n=20 ', {k: noise_risk[k][-1] for k in ('measured', 'all_noise', 'with_B')}, 'R0', noise_risk['R0'],
      'V0', noise_risk['V0'])
print('lm n=40   ', lm['forty'][-1], 'efficiency', np.round((fl.forty / (1 + fl.f * n))[[10, 20, 30, 40]], 2))
