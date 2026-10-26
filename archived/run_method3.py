"""Compare frozen imperfect verifiers and approval voting on matched candidates."""
import argparse
import json
from pathlib import Path

from linear.linreg_recursion import simulate, MODES, IMPERFECT, VOTING
from linear.verifiers import BallVerifiers, make_verifier_offsets
from util.csv_io import summary_rows, write_long_csv
from util.method3_plotting import plot_method3


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in [('N0',50), ('M',1000), ('d',10), ('k',35), ('gens',10),
                          ('seeds',500), ('validation-seeds',200), ('seed',0),
                          ('verifiers',3), ('verifier-seed',0)]:
        p.add_argument('--'+name, type=int, default=default)
    for name, default in [('sigma',1.), ('bias',.1), ('radius',.1), ('slack',.1),
                          ('cosine',0.), ('oracle-threshold',.1)]:
        p.add_argument('--'+name, type=float, default=default)
    p.add_argument('--variant', choices=['A','B','both'], default='both')
    p.add_argument('--out', type=Path, default=Path('results/method3'))
    a = p.parse_args()
    if min(a.seeds, a.validation_seeds) < 2 or a.gens < 2:
        p.error('need at least 2 trajectories and 2 generations')
    offsets = make_verifier_offsets(a.d, a.verifiers, a.bias, a.cosine, a.verifier_seed)
    config = BallVerifiers(offsets, a.radius, a.slack)
    methods = {'random': ('random', None), 'oracle': ('oracle', None)}
    methods.update({f'single_{j}': (IMPERFECT, config.subset([j])) for j in range(a.verifiers)})
    methods['voting'] = (VOTING, config)
    methods['identical'] = (VOTING, config.subset([0]*a.verifiers))
    common = dict(d=a.d, T=a.N0, sigma=a.sigma, n_gens=a.gens,
                  initial_size=a.N0, candidate_size=a.M, k=a.k,
                  oracle_threshold=a.oracle_threshold)
    a.out.mkdir(parents=True, exist_ok=True)
    metadata = {**vars(a), 'out': str(a.out), 'offsets': offsets.tolist(),
                'truth_in_every_ball': bool(config.contains_truth.all()),
                'validation_seed': a.seed+10000, 'best_single': {},
                'selection': 'top k among candidates with at least one approval; uniform random boundary ties; fail if fewer than k qualify',
                'kl_lambda': 0.0}
    for variant in ('A','B') if a.variant == 'both' else (a.variant,):
        results, rows, diagnostics, best = {}, [], [], {}
        for mode in MODES:
            scores = {}
            for j in range(a.verifiers):
                name = f'single_{j}'
                verifier, cfg = methods[name]
                r = simulate(**common, mode=mode, reestimate_sigma=variant=='B',
                             n_seeds=a.validation_seeds, seed=a.seed+10000,
                             verifier=verifier, verifier_config=cfg)
                scores[name] = float(r.err[-1].mean())
            best[mode] = min(scores, key=scores.get)
            metadata['best_single'][variant+'_'+mode] = dict(selected=best[mode], validation_errors=scores)
            results[mode] = {}
            for name, (verifier, cfg) in methods.items():
                r = simulate(**common, mode=mode, reestimate_sigma=variant=='B',
                             n_seeds=a.seeds, seed=a.seed, verifier=verifier, verifier_config=cfg)
                results[mode][name] = r
                n = range(1,a.gens+1)
                for metric, values in [('error',r.err), ('sigma2',r.sigma2), ('eligible',r.eligible_counts)]:
                    rows.extend(summary_rows(variant,mode,name,n,values,metric))
                for metric, values in r.verifier_diagnostics.items():
                    diagnostics.extend(summary_rows(variant,mode,name,n,values,metric)[1:])
                print(f'{variant} {mode:10s} {name:10s} final error={r.err[-1].mean():.6g}', flush=True)
        write_long_csv(a.out/f'method3_{variant}_summary.csv', rows)
        write_long_csv(a.out/f'method3_{variant}_diagnostics.csv', diagnostics)
        plot_method3(a.out/f'method3_{variant}.png', rows, best, variant,
                     a.sigma**2*a.d/(a.N0-a.d-1), sigma2=a.sigma**2)
    (a.out/'run.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    main()
