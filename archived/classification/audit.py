"""Verify saved experiments, not just isolated numerical routines."""
import json
from pathlib import Path
import numpy as np
from classification.model import predictive_kl
from classification.simulation import MODES, RISK_METRICS, augment


def audit_results(out):
    out=Path(out)
    cases=[]
    accepted=0
    skips=0
    for manifest_path in sorted(out.glob('*/run.json')):
        info=json.loads(manifest_path.read_text())
        if set(info['completed'])!=set(MODES):
            continue
        c=info['signature']['config']
        seed=info['signature']['seed']
        for mode in MODES:
            with np.load(manifest_path.parent/f'trajectories_{mode}.npz') as data:
                for method in ('unfiltered','method1_fixed','method1_adaptive','random_fixed',
                               'random_adaptive','frozen_initial','oracle_real'):
                    parameters=data[f'{method}__parameters']
                    assert parameters.shape==(c['generations'],c['trajectories'],c['d']+1)
                    assert np.isfinite(parameters).all()
                    assert (.5*c['ridge']*(parameters**2).sum(axis=2)<=np.log(2)+1e-6).all()
                    for metric in RISK_METRICS:
                        assert np.isfinite(data[f'{method}__{metric}']).all(),(info['case'],mode,method,metric)
                    if method in ('frozen_initial','oracle_real'):
                        continue
                    count=data[f'{method}__selected_count']
                    assert (count<=data[f'{method}__pool_size']).all()
                    np.testing.assert_array_equal(data[f'{method}__real_selected']+data[f'{method}__synthetic_selected'],count)
                for policy in ('fixed','adaptive'):
                    method=f'method1_{policy}'; random=f'random_{policy}'
                    np.testing.assert_array_equal(data[f'{method}__selected_count'],data[f'{random}__selected_count'])
                    skip=data[f'{method}__skipped'].astype(bool)
                    np.testing.assert_array_equal(skip,data[f'{random}__skipped'].astype(bool))
                    for learner in (method,random):
                        parameters=data[f'{learner}__parameters']
                        np.testing.assert_array_equal(parameters[1:][skip[1:]],parameters[:-1][skip[1:]])
                    successful=~skip[1:]
                    D=data[f'{method}__selected_kl'][1:]
                    used=data[f'{method}__delta_used'][1:]
                    delta=info['chosen'][mode][policy]['delta']
                    cap=c['cap'] if policy=='adaptive' else 1.
                    assert np.isfinite(D[successful]).all()
                    assert (D[successful]<=used[successful]*(1+1e-8)).all()
                    assert (used[successful]<=cap*delta*(1+1e-8)).all()
                    accepted+=int(successful.sum()); skips+=int(skip[1:].sum())
                    # Recompute reference KL independently from saved parameters.
                    for s in range(min(c['trajectories'],5)):
                        R=augment(np.random.default_rng([seed,s,6]).normal(size=(c['reference_size'],c['d'])))
                        anchor=data[f'{method}__parameters'][0,s]
                        for g in range(1,c['generations']):
                            if not skip[g,s]:
                                actual=predictive_kl(R@anchor,R@data[f'{method}__parameters'][g,s])
                                np.testing.assert_allclose(actual,data[f'{method}__selected_kl'][g,s],rtol=1e-8,atol=1e-10)
                if mode!='replenish':
                    np.testing.assert_array_equal(data['oracle_real__parameters'],data['frozen_initial__parameters'])
        cases.append(info['case'])
    report=dict(passed=True,cases=cases,accepted_filtered_updates=accepted,skipped_filtered_updates=skips,
                checks=['finite fits and risks','ridge norm bound','exact count/skip matching',
                        'freeze on skipped update','origin-count accounting','accepted KL and caps',
                        'reference KL recomputed from saved parameters','real-only reference without new real data'])
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Verified {len(cases)} cases: {accepted} accepted filter updates and {skips} matched skips',flush=True)
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'results')
    audit_results(parser.parse_args().out)
