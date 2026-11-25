"""Make a model that an earlier run saved the starting model (generation 0) of a newly planned run.

  python language_model/tinystory_v2/engaging/start_from.py SRC FOLDER OUT

FOLDER is the model's folder inside SRC, with {seed} for the seed: 'wm_grow_s{seed}/g06' (generation 6 of a learner)
or 'sweep_m20000_s{seed}/fit' (a learning-curve model). Without {seed} every seed of OUT starts from that one model
(the main sweep kept its models for seed 3100 only); OUT's seeds then differ in their data and randomness only. Run it after `experiment plan` and before
`experiment submit`. For every seed of OUT it copies that folder (model, AdamW state if present, metrics) to
OUT/initial_s<seed>/g00, so OUT's learners start from that model and OUT's generation-0 row reports its test NLL and
m_eff. The source is recorded in OUT/start.json. The learners of OUT must not be given real stories the starting
model has seen: set their fresh_start to the number of real stories it received (N + n f N for a mixed learner at
generation n, m for a learning-curve model of size m). Learning-curve models and learners that do not carry the AdamW
state save none, so learners that start from them cannot use carry_optimizer.

It refuses if the two runs differ in a model, optimizer or data setting (every key except those that may differ
between a sweep and a recursion run), or if OUT already has a different generation 0.
"""
import argparse
import json
import shutil
from pathlib import Path

MAY_DIFFER = {'stories', 'fresh_fraction', 'generations', 'epochs', 'lambdas', 'variants', 'seeds', 'generation_batch',
              'baselines', 'plasticity'}      # experiment.RECURSION_ONLY


def read(path):
    return json.loads(Path(path).read_text())


def start_from(src, folder, out):
    a, b = read(src / 'config.json'), read(out / 'config.json')
    differ = sorted(k for k in set(a) | set(b) if k not in MAY_DIFFER and a.get(k) != b.get(k))
    if differ:
        raise SystemExit(f'Settings differ from {src.name}: {differ}. Refusing to start from its model.')
    carrying = any(v.get('carry_optimizer') for v in b['variants'])
    started = {}
    for seed in b['seeds']:
        source, target = src / folder.format(seed=seed), out / f'initial_s{seed}/g00'
        missing = [f for f in ['metrics.json', 'model.pt'] + (['optimizer.pt'] if carrying else [])
                   if not (source / f).exists()]
        if missing:
            raise SystemExit(f'{source} is missing {missing}: that fit is not finished, or it did not keep the AdamW '
                             f'state that a carry_optimizer learner continues from.')
        wanted = read(source / 'metrics.json')['checkpoint_hash']
        if (target / 'metrics.json').exists():
            if read(target / 'metrics.json').get('checkpoint_hash') != wanted:
                raise SystemExit(f'{target} already holds a different model. Use a new output directory.')
            print(f'  exists, kept: {target.relative_to(out)}')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, target, ignore=shutil.ignore_patterns('training.pt*', '*.npy'))
            metrics = read(target / 'metrics.json')
            if 'generation' not in metrics:      # a learning-curve fit: the reports expect a generation number
                (target / 'metrics.json').write_text(json.dumps(dict(metrics, generation=0), indent=2) + '\n')
            print(f'  copied {source.relative_to(src)} -> {target.relative_to(out)}')
        started[f'initial_s{seed}'] = dict(source=str(source), checkpoint_hash=wanted)
    (out / 'start.json').write_text(json.dumps(started, indent=2) + '\n')
    return started


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('src', type=Path)
    parser.add_argument('folder')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    start_from(args.src.expanduser().resolve(), args.folder, args.out.expanduser().resolve())


if __name__ == '__main__':
    main()
