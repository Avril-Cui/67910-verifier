"""Reconstruct promotion decisions from saved validation data, independently."""
import argparse
import json
from pathlib import Path
import numpy as np
from classification.model import sigmoid
from classification.dynamic.simulation import Config, POLICIES
from classification.dynamic.tests import audit
from classification.dynamic.storage import load


def verify_case(path):
    manifest = json.loads((path/'run.json').read_text())
    c = Config(**manifest['config'])
    result = load(path/'trajectories.npz')
    accepted = audit(result, manifest['chosen'], c)
    data = result['_audit']
    checked = promoted = 0
    for p in POLICIES:
        r = result['filter_'+p]
        for s in range(c.trajectories):
            V, y = data['validation_Z'][s], data['validation_y'][s]
            q = sigmoid(V@r['parameters'][0, s])
            for g in range(1, c.generations):
                if not r['admitted'][g, s] or not r['feasible'][g, s]:
                    assert not r['promoted'][g, s]
                    continue
                theta = r['parameters'][g, s]
                candidate = sigmoid(V@theta)
                qclip = np.clip(q, 1e-12, 1-1e-12)
                cclip = np.clip(candidate, 1e-12, 1-1e-12)
                difference = (-y*np.log(cclip)-(1-y)*np.log1p(-cclip)
                              + y*np.log(qclip)+(1-y)*np.log1p(-qclip))
                improvement = -difference.mean()
                threshold = c.margin+c.z*difference.std(ddof=1)/np.sqrt(len(y))
                np.testing.assert_allclose(improvement, r['validation_improvement'][g, s], atol=1e-12)
                np.testing.assert_allclose(threshold, r['promotion_threshold'][g, s], atol=1e-12)
                expected = p == 'ema' or (p == 'gated' and improvement > threshold)
                assert bool(r['promoted'][g, s]) == expected
                if expected:
                    q = (1-c.eta)*q+c.eta*candidate
                    promoted += 1
                checked += 1
    return dict(case=path.name, accepted_KL_checks=accepted,
                reconstructed_reference_decisions=checked, promotions=promoted, passed=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'results')
    args = parser.parse_args()
    reports = [verify_case(p.parent) for p in sorted(args.out.glob('*/run.json'))]
    assert len(reports) == 4
    (args.out/'verification.json').write_text(json.dumps(reports, indent=2)+'\n')
    print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
