"""Reconstruct saved empirical KL penalties, row counts, and lambda-zero controls."""
import argparse
import json
from pathlib import Path
import numpy as np
from classification.method2.simulation import Config
from classification.method2.tests import audit


def verify(path):
    manifest=json.loads((path/'run.json').read_text())
    signature=manifest['signature']
    c=Config(**signature['config'])
    result={}
    with np.load(path/'trajectories.npz') as arrays:
        for key in arrays.files:
            name,metric=key.split('__',1)
            result.setdefault(name,{})[metric]=arrays[key]
    checks=audit(result,c,signature['mode'],manifest['chosen'])
    return dict(case=path.parent.name,regime=path.name,passed=True,
                reconstructed_KL_penalties=checks,
                maximum_original_objective_gradient=float(max(np.nanmax(result[n]['stationarity']) for n in manifest['chosen'])))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'results')
    args=parser.parse_args()
    reports=[verify(path.parent) for path in sorted(args.out.glob('*/*/run.json'))]
    if not reports:
        raise ValueError('no saved runs')
    (args.out/'verification.json').write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps(reports,indent=2))


if __name__=='__main__':
    main()
