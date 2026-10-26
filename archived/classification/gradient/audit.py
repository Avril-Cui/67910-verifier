"""Audit saved KL, protected history, fitted stationarity, and matched counts."""
import argparse
import json
from pathlib import Path
import numpy as np
from classification.gradient.simulation import Config
from classification.gradient.tests import audit


def verify(path):
    manifest=json.loads((path/'run.json').read_text())
    c=Config(**manifest['config'])
    result={}
    with np.load(path/'trajectories.npz') as arrays:
        for key in arrays.files:
            name,metric=key.split('__',1)
            result.setdefault(name,{})[metric]=arrays[key]
    chosen=manifest['chosen']
    checks=audit(result,c,chosen['gradient_select']['delta'],chosen['kl_only']['delta'],.02)
    return dict(case=path.name,passed=True,exact_step_KL_checks=checks,
                matched_arrival_counts=True,protected_history=True,
                maximum_fitted_gradient=float(max(np.nanmax(result[n]['stationarity'])
                    for n in ('gradient_select','kl_only','unfiltered','random_select','random_kl'))))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'results')
    args=parser.parse_args()
    reports=[verify(path.parent) for path in sorted(args.out.glob('*/run.json'))]
    assert len(reports)==4
    (args.out/'verification.json').write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps(reports,indent=2))


if __name__=='__main__':
    main()
