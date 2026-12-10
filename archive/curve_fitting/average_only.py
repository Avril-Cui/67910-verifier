"""Curve-fitting toy: what an anchored update can and cannot do when a model's error is not pure noise.

    python curve_fitting/average_only.py            # writes curve_fitting/results/average_only.json

World. A curve is a sum of terms k = 1, 2, 3, ... of shrinking size, theta_k^2 = k^(-beta). One "story" measures
every term with unit noise. A learner with m stories keeps the first K terms (K chosen to minimise test error, so K
grows with m) and stores 0 for the rest. Its error is noise in the K kept terms plus the terms not yet kept.
The learning curve is a power law with exponent alpha = 1 - 1/beta; alpha is the one number taken from the language
model (0.40, the power-law fit to its nine learning-curve points). Nothing else is fitted. All quantities are exact
expectations, so there is no sampling noise. The recursion has the closed form of the report's corollary,
m_eff/N = [(1 - alpha) + alpha/(1 + n b)]^(-1/alpha); the simulated terms are discrete, so the two agree to about 0.01.

Learners without an archive start from a teacher and see a fresh batch of b stories:
  average-only : kept terms get the precision-weighted average of teacher and batch (weight w on the batch);
                 a NEW term may be added only when the batch alone justifies it (theta_k^2 > 1/b).
With every term already kept (error is pure noise) the same update gives the theory exactly; so does refitting on
all stories seen (the archive). Both are reported as `theory`.

Effective sample size is read off this model's own learning curve, as for the language model.
"""
import argparse
import json
from pathlib import Path

import numpy as np

GENERATIONS = 20
BATCHES = (0.125, 0.25, 0.5, 1.0, 2.0)


class World:
    def __init__(self, alpha, terms=4_000_000, stories=1e5):
        self.alpha, self.N = alpha, stories
        beta = 1/(1 - alpha)
        self.th2 = np.arange(1, terms + 1, dtype=float)**(-beta)
        beyond = terms**(1 - beta)/(beta - 1)                      # terms past the last one simulated
        self.tail = np.concatenate([np.cumsum(self.th2[::-1])[::-1], [0.0]]) + beyond   # sum of theta^2 for k > K
        self.sizes = np.exp(np.linspace(np.log(0.1), np.log(80), 400))
        self.curve = np.array([self.reference_loss(m) for m in self.sizes])

    def kept(self, m):
        """Number of terms m stories support: those with theta^2 above the noise 1/m."""
        return int(np.searchsorted(-self.th2, -1/(m*self.N)))

    def reference_loss(self, m):
        K = self.kept(m)
        return self.tail[K] + K/(m*self.N)

    def meff(self, loss):
        return float(np.exp(np.interp(-loss, -self.curve, np.log(self.sizes))))


class Model:
    """Expected state of a learner: how many terms it keeps and the noise variance of each."""
    def __init__(self, world, m):
        self.world, self.var = world, np.full(world.kept(m), 1/(m*world.N))

    @property
    def noise(self):
        return float(self.var.sum())

    @property
    def not_learned(self):
        return float(self.world.tail[len(self.var)])

    @property
    def loss(self):
        return self.noise + self.not_learned

    def update(self, b, w):
        """One anchored update with b fresh stories and weight w on the batch."""
        new = object.__new__(Model)
        new.world = self.world
        new.var = (1 - w)**2*self.var + w**2/(b*self.world.N)
        extra = self.world.kept(b) - len(new.var)                  # terms the batch alone can justify
        if extra > 0:
            new.var = np.concatenate([new.var, np.full(extra, 1/(b*self.world.N))])
        return new


def recursion(world, b):
    """m_eff, noise and gain per generation of the average-only learner, growing anchor (weight b/(1+nb))."""
    model = Model(world, 1)
    rows = [dict(generation=0, theory=1.0, average_only=world.meff(model.loss), closed_form=1.0, loss=model.loss,
                 noise=model.noise)]
    for n in range(1, GENERATIONS + 1):
        w = b/(1 + n*b)
        after = model.update(b, w)
        rows.append(dict(generation=n, theory=1 + n*b, average_only=world.meff(after.loss), loss=after.loss,
                         closed_form=((1 - world.alpha) + world.alpha/(1 + n*b))**(-1/world.alpha),
                         noise=after.noise, weight=w, gain=model.loss - after.loss,
                         gain_over_weight_times_noise=(model.loss - after.loss)/(w*model.noise)))
        model = after
    return rows, model


def level_test(world, start, m0):
    """Gain in m_eff per fresh story from one update, with the weight set from the start model's level."""
    return [(world.meff(start.update(b, b/(m0 + b)).loss) - m0)/b for b in BATCHES]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--alpha', type=float, default=0.40, help='learning-curve exponent (0.40 for the LM)')
    parser.add_argument('--out', type=Path, default=Path(__file__).parent / 'results/average_only.json')
    args = parser.parse_args()
    world = World(args.alpha)
    out = dict(alpha=args.alpha, generations=GENERATIONS, batches=BATCHES,
               limit_of_averaging=world.meff(Model(world, 1).not_learned),
               limit_closed_form=(1 - args.alpha)**(-1/args.alpha),
               noise_share_real_data={str(m): Model(world, m).noise/Model(world, m).loss for m in (1, 2, 3, 4)})
    print(f'alpha = {args.alpha}; a learner that can only average levels off at {out["limit_of_averaging"]:.2f} N '
          f'(closed form {out["limit_closed_form"]:.2f} N)')
    print('noise share of models trained on real data (N, 2N, 3N, 4N):',
          ' '.join(f'{v:.2f}' for v in out['noise_share_real_data'].values()))
    shown = (1, 2, 3, 6, 8, 12, 20)
    for name, b in (('mixed', 0.25), ('fresh_only', 0.5)):         # a mixed batch at f = 0.5 is worth f^2 N fresh
        rows, _ = recursion(world, b)
        out[name] = dict(fresh_equivalent=b, rows=rows)
        print(f'\n{name} (b = {b} N)   generation ' + ' '.join(f'{n:5d}' for n in shown))
        print('  theory (all noise, or archive) ' + ' '.join(f'{rows[n]["theory"]:5.2f}' for n in shown))
        print('  average-only                   ' + ' '.join(f'{rows[n]["average_only"]:5.2f}' for n in shown))
        print('  closed form                    ' + ' '.join(f'{rows[n]["closed_form"]:5.2f}' for n in shown))
        print('  noise share                    ' + ' '.join(f'{rows[n]["noise"]/rows[n]["loss"]:5.2f}' for n in shown))
        print('  gain / (weight x noise)        ' + ' '.join(f'{rows[n]["gain_over_weight_times_noise"]:5.2f}' for n in shown))
    six = Model(world, 1)
    for n in range(1, 7):
        six = six.update(0.25, 0.25/(1 + n*0.25))
    m6 = world.meff(six.loss)
    out['level_test'] = {'real_data_1N': level_test(world, Model(world, 1), 1.0),
                         'real_data_2N': level_test(world, Model(world, 2), 2.0),
                         'real_data_3N': level_test(world, Model(world, 3), 3.0),
                         'learner_generation_6': level_test(world, six, m6)}
    out['learner_generation_6_meff'] = m6
    print('\nlevel test, gain per fresh story for batches', BATCHES)
    for key, row in out['level_test'].items():
        print(f'  {key:22s}', ' '.join(f'{x:.2f}' for x in row))
    # Anchor strength for the generation-7 update: share of the standard update's gain that survives.
    standard = six.loss - six.update(0.25, 0.25/(2.5 + 0.25)).loss
    out['anchor_strength'] = {str(f): (six.loss - six.update(0.25, 0.25/(2.5*f + 0.25)).loss)/standard
                              for f in (0.25, 0.5, 1, 2, 4)}
    print('\nanchor strength x0.25, x0.5, x1, x2, x4: share of the standard gain kept:',
          ' '.join(f'{v:.2f}' for v in out['anchor_strength'].values()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f'\nsaved {args.out}')


if __name__ == '__main__':
    main()
