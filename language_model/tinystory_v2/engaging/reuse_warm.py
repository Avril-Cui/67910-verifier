"""Copy finished generations from an earlier warm-start run into a new run directory, so the new run resumes from them.

  python language_model/tinystory_v2/engaging/reuse_warm.py SRC OUT [--variants NAME ...] [--allow-code-change]

Copies initial_s<seed>/g00 for every seed of OUT, and g01..g<last> of each listed variant (last = SRC's generation count),
for the seeds both runs share. It refuses unless the copied fits are exactly what OUT would train:
  * every shared setting is equal (all keys except generations, seeds, baselines, variants);
  * each listed variant has the same training keys in both runs (name, seeds and control may differ);
  * the training code (model.py, run.py) of the two frozen copies is identical, unless --allow-code-change is given:
    then the differing files are listed and recorded in OUT/reuse.json. Use it only when the change does not touch the
    code path of the reused variants (e.g. an option they do not set), since the earlier and later generations of one
    learner are then trained by different versions of the code;
  * each copied generation's metrics.json records the strength, epochs, initialization and optimizer that OUT's
    config gives for that generation, and the files a resumed run needs (model.pt, and optimizer.pt when carrying).
Run it after `experiment plan` (so OUT/config.json and OUT/code exist) and before `experiment submit`.
Existing targets are left alone, so rerunning is safe. Generations are then trained from the next one on.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

TRAINING_CODE = ('model.py', 'run.py')
NOT_TRAINING = {'name', 'seeds', 'control'}


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('src', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--variants', nargs='*', default=[])
    parser.add_argument('--allow-code-change', action='store_true')
    args = parser.parse_args()
    src, out = args.src.expanduser().resolve(), args.out.expanduser().resolve()
    a, b = read(src / 'config.json'), read(out / 'config.json')
    sys.path.insert(0, str(out / 'code'))
    from language_model.tinystory_v2.common import optimizer_settings, variant_epochs, variant_strength

    ignore = {'generations', 'seeds', 'baselines', 'variants'}
    differ = sorted(k for k in set(a) | set(b) if k not in ignore and a.get(k) != b.get(k))
    if differ:
        sys.exit(f'Shared settings differ from {src.name}: {differ}. Refusing to reuse its generations.')
    changed = {}
    for name in TRAINING_CODE:
        path = 'code/language_model/tinystory_v2/' + name
        old, new = (src / path).read_bytes(), (out / path).read_bytes()
        if old != new:
            if not args.allow_code_change:
                sys.exit(f'Training code ({name}) differs from the frozen copy in {src.name}. Refusing to reuse; '
                         f'relaunch with the third argument noreuse to train every generation here instead.')
            changed[name] = dict(source_sha256=hashlib.sha256(old).hexdigest(), this_sha256=hashlib.sha256(new).hexdigest())
    if changed:
        print(f'  NOTE: training code differs from {src.name} in {sorted(changed)}; reusing anyway (--allow-code-change).')
    variants = {}
    for name in args.variants:
        va = next((v for v in a['variants'] if v['name'] == name), None)
        vb = next((v for v in b['variants'] if v['name'] == name), None)
        if va is None or vb is None:
            sys.exit(f'Variant {name} is missing from one of the two configs.')
        ka = {k: v for k, v in va.items() if k not in NOT_TRAINING}
        kb = {k: v for k, v in vb.items() if k not in NOT_TRAINING}
        if ka != kb:
            sys.exit(f'Variant {name} trains differently in the two runs: {ka} vs {kb}.')
        variants[name] = (vb, set(va.get('seeds', a['seeds'])) & set(vb.get('seeds', b['seeds'])))

    def copy(source, target, needs):
        missing = [f for f in needs if not (source / f).exists()]
        if missing:
            sys.exit(f'{source} is missing {missing}: that generation has not finished.')
        if target.exists():
            print(f'  exists, kept: {target.relative_to(out)}')
            return
        shutil.copytree(source, target, ignore=shutil.ignore_patterns('training.pt*'))
        print(f'  copied {target.relative_to(out)}')

    for seed in b['seeds']:
        copy(src / f'initial_s{seed}/g00', out / f'initial_s{seed}/g00', ['metrics.json', 'model.pt', 'optimizer.pt'])
    last = a['generations']
    for name, (v, seeds) in variants.items():
        needs = ['metrics.json', 'model.pt'] + (['optimizer.pt'] if v.get('carry_optimizer') else [])
        for seed in sorted(seeds):
            for g in range(1, last + 1):
                source = src / f'{name}_s{seed}/g{g:02d}'
                m = read(source / 'metrics.json') if (source / 'metrics.json').exists() else {}
                recorded = (m.get('strength'), m.get('epochs'), m.get('initialization'), m.get('optimizer'))
                wanted = (variant_strength(b, v, g), variant_epochs(b, v),
                          'previous' if v.get('init', 'scratch') == 'warm' else 'random', optimizer_settings(b, v, g))
                if m and recorded != wanted:
                    sys.exit(f'{source}: recorded (strength, epochs, initialization, optimizer) = {recorded}, '
                             f'but this run would train {wanted}. Refusing to reuse.')
                copy(source, out / f'{name}_s{seed}/g{g:02d}', needs)
    (out / 'reuse.json').write_text(json.dumps(dict(
        source=str(src), variants=sorted(variants), generations=[0, last if variants else 0],
        training_code_changed=changed), indent=2) + '\n')
    print(f'Reused generations 0-{last if variants else 0} from {src.name}; the rest will be trained.')


if __name__ == '__main__':
    main()
