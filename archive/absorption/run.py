"""Screen tractable learners for the language model's absorption-loss signatures (plan G1, test T4).

    python -m absorption.run [--quick] [--only NAME ...] [--out absorption/results/screen.json]

For every candidate learner, with N rows per generation and fresh fraction f:
  mixed      the recursion with the growing anchor (exact copy: the learner starts at theta_{n-1})
  mixed_x4   the same with lambda x4 (lambda-insensitivity)
  fresh      real-only sequential learner (wo_fresh): fN fresh rows, lambda = m_{n-1}/(fN); ceiling 1 + n f
  level      the update-only control at generation `probe`: one fresh step (B = fN, lambda = m/B) from the mixed
             lineage model, and from a plain fit from scratch on m_eff real rows; gain / B (exact absorption = 1)
Signatures of the language model (all four must hold to pass):
  S1 real-only shortfall    fresh m_eff / (1 + G f) <= 0.85
  S2 history over level     level gain/B: lineage <= 0.8 x from-scratch
  S3 lambda-insensitive     |mixed_x4 - mixed| / mixed <= 0.1 at G   (and the gap is not removed by lambda)
  S4 compounding shortfall  mixed share (m_eff - 1)/(G f^2) <= 0.8 and falling between G/2 and G
"""
import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .core import Arm, Learner, Problem, Yardstick, _state_theta, learning_curve, lineage, one_fresh_step, fit, \
    initial_state, plain_fit, rls_lineage

OUT = Path(__file__).resolve().parent / 'results'

CANDIDATES = {
    # sanity: well-specified, contexts span R^D, exact solves -> the paper's theory (1 + n f^2, real-only 1 + n f)
    'exact_d5': (Problem(dim=5), Learner(solver='exact', tune=False)),
    'exact_d20': (Problem(dim=20), Learner(solver='exact', tune=False)),
    'exact_d50': (Problem(dim=50), Learner(solver='exact', tune=False)),
    # 1: overparameterized, anchor only on contexts; exact = the minimizer closest to theta_{n-1}
    'exact_overparam': (Problem(dim=400), Learner(solver='exact')),
    # 1: overparameterized, warm-started finite gradient descent (implicit regularization toward theta_{n-1})
    'gd_overparam': (Problem(dim=400), Learner(solver='gd', steps=100)),
    'gd_overparam_T1000': (Problem(dim=400), Learner(solver='gd', steps=1000)),
    # 3: ridge tuned for N, re-applied every generation (exact solves)
    'ridge_reapplied': (Problem(dim=400), Learner(solver='exact', ridge=-1.0)),    # -1: tuned at m = N
    # 3, LM-faithful: the same regularizer in the yardstick at every m (dropout is 0.1 in the sweep and in every
    # generation), exact solves / warm-started finite GD (the yardstick is early-stopped with the same ridge)
    'ridge_fixed_exact': (Problem(dim=400), Learner(solver='exact', ridge=-1.0, tune=False)),
    'gd_ridge': (Problem(dim=400), Learner(solver='gd', steps=100, ridge=-1.0)),
    'gd_ridge_half': (Problem(dim=400), Learner(solver='gd', steps=100, ridge=-0.5)),
    # 4: diagonal linear network, warm-started gradient descent on (u, v)
    'dln': (Problem(dim=400), Learner(solver='dln', steps=300, lr=0.5, yard_steps=6000)),
}


def tuned_ridge(problem, N, reps, seed):
    rng = np.random.default_rng(seed)
    grid = list(np.logspace(-6, 0, 25))
    scores = np.zeros(len(grid))
    learner = Learner(solver='exact')
    for _ in range(reps):
        X = problem.inputs(rng, N)
        y = X @ problem.theta_star() + problem.sigma * rng.standard_normal(N)
        scores += [problem.risk(fit(learner, np.zeros(problem.dim), X, y, ridge=r)) for r in grid]
    return float(grid[int(np.argmin(scores))])


def mean_meff(problem, learner, yard, states_by_traj, N):
    """m_eff / N of the trajectory-mean risk at every generation."""
    G = len(states_by_traj[0])
    risk = [np.mean([problem.risk(_state_theta(learner, s[g])) for s in states_by_traj]) for g in range(G)]
    return [yard.meff(r) / N for r in risk], risk


def screen(name, problem, learner, N, f, G, R, probe, seed, reps_yard=40):
    if learner.ridge < 0:     # -x: x times the ridge tuned for one plain fit on N rows
        learner = replace(learner, ridge=-learner.ridge * tuned_ridge(problem, N, 20, seed + 1))
    top = int(N * (1 + G * f) * 1.4)
    low = N // 4 if learner.tune else max(N // 4, problem.dim + 10)
    sizes = np.unique(np.geomspace(low, top, 14).astype(int))
    yard_learner = learner if learner.ridge == 0 else replace(learner, ridge=learner.ridge)
    yard = Yardstick(sizes, learning_curve(problem, yard_learner, sizes, reps=reps_yard, seed=seed + 2))
    out = dict(name=name, problem=asdict(problem), learner=asdict(learner), N=N, f=f, generations=G,
               trajectories=R, yardstick=dict(sizes=sizes.tolist(), risks=yard.risks.tolist()))
    arms = [Arm('mixed'), Arm('mixed_x4', lam_scale=4.0), Arm('fresh', kind='fresh')]
    if learner.ridge > 0:
        arms += [Arm('mixed_anneal', ridge_rule='anneal'), Arm('mixed_relative', ridge_rule='relative')]
    lineages = {}
    for arm in arms:
        trajs = []
        for r in range(R):
            rng = np.random.default_rng(seed + 1000 * r)        # shared generation-0 and arrivals across arms
            trajs.append(lineage(problem, learner, arm, N, f, G, rng))
        lineages[arm.name] = trajs
        meff, risk = mean_meff(problem, learner, yard, trajs, N)
        out[arm.name] = dict(meff=meff, risk=risk)
    # update-only control at generation `probe`: lineage model vs plain fit on the same m_eff
    m_line = out['mixed']['meff'][probe] * N
    B = int(round(f * N))
    gains = dict(lineage=[], scratch=[])
    for r in range(R * 8):                               # 8 probe steps per lineage state (the probe is noisy)
        rng = np.random.default_rng(seed + 777 + r)
        state = lineage_state = lineages['mixed'][r % R][probe]
        X = problem.inputs(rng, int(round(m_line)))
        y = X @ problem.theta_star() + problem.sigma * rng.standard_normal(len(X))
        scratch = plain_fit(problem, learner, X, y)
        for label, st in (('lineage', lineage_state), ('scratch', scratch)):
            before = problem.risk(_state_theta(learner, st))
            after = one_fresh_step(problem, learner, st, m_line, rng, B, 2, N)   # population m, as in the LM
            gains[label].append((before, problem.risk(_state_theta(learner, after))))
    level = {}
    for label, pairs in gains.items():
        b, a = np.mean([p[0] for p in pairs]), np.mean([p[1] for p in pairs])
        level[label] = dict(m_before=yard.meff(b) / N, m_after=yard.meff(a) / N,
                            gain_per_row=(yard.meff(a) - yard.meff(b)) / B)
    out['level'] = level
    if learner.solver == 'exact' and problem.dim < f * N:
        trajs = [rls_lineage(problem, N, f, G, np.random.default_rng(seed + 1000 * r)) for r in range(R)]
        meff, risk = mean_meff(problem, learner, yard, trajs, N)
        out['fresh_rls'] = dict(meff=meff, risk=risk)
    mixed, x4, fresh = out['mixed']['meff'], out['mixed_x4']['meff'], out['fresh']['meff']
    share = lambda g: (mixed[g] - 1) / (g * f * f)
    sig = dict(
        S1=dict(value=fresh[G] / (1 + G * f), passed=fresh[G] / (1 + G * f) <= 0.85),
        S2=dict(value=level['lineage']['gain_per_row'] / level['scratch']['gain_per_row'],
                passed=level['lineage']['gain_per_row'] <= 0.8 * level['scratch']['gain_per_row']),
        S3=dict(value=abs(x4[G] - mixed[G]) / mixed[G], passed=abs(x4[G] - mixed[G]) / mixed[G] <= 0.1),
        S4=dict(value=[share(G // 2), share(G)], passed=share(G) <= 0.8 and share(G) < share(G // 2)),
    )
    out['signatures'] = sig
    out['passed_all'] = all(s['passed'] for s in sig.values())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--only', nargs='*')
    parser.add_argument('--N', type=int, default=100)
    parser.add_argument('--f', type=float, default=0.5)
    parser.add_argument('--out', type=Path, default=OUT / 'screen.json')
    parser.add_argument('--G', type=int)
    parser.add_argument('--R', type=int)
    args = parser.parse_args()
    G, R, probe = (8, 6, 4) if args.quick else (20, 24, 10)
    G, R = args.G or G, args.R or R
    probe = G // 2
    results = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name, (problem, learner) in CANDIDATES.items():
        if args.only and name not in args.only:
            continue
        res = screen(name, problem, learner, args.N, args.f, G, R, probe, seed=91000)
        results[name] = res
        s = res['signatures']
        print(f"{name:20s} mixed {res['mixed']['meff'][G]:.2f} (theory {1 + G * args.f ** 2:.2f})  "
              f"fresh {res['fresh']['meff'][G]:.2f} (ceil {1 + G * args.f:.2f})  "
              f"level lin/scr {res['level']['lineage']['gain_per_row']:.2f}/{res['level']['scratch']['gain_per_row']:.2f}"
              f"  x4 {res['mixed_x4']['meff'][G]:.2f}"
              + (f"  rls {res['fresh_rls']['meff'][G]:.2f}" if 'fresh_rls' in res else '')
              + (f"  anneal {res['mixed_anneal']['meff'][G]:.2f} relative {res['mixed_relative']['meff'][G]:.2f}"
                 if 'mixed_anneal' in res else '')
              + f"  pass {[k for k, v in s.items() if v['passed']]}", flush=True)
        args.out.write_text(json.dumps(results, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
