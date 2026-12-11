"""Copy the finished generations of an earlier run into a newly planned run, so the new run continues from them.

  python language_model/tinystory_v2/engaging/reuse.py SRC OUT [--variants NAME ...] [--baselines unregularized]
                                                              [--allow-code-change]

Run it after `experiment plan` (so OUT/config.json and OUT/code exist) and before `experiment submit`.
For every seed the two runs share it copies SRC's generation 0 and, for each listed variant, the generations SRC has
finished (g01, g02, ... up to the first unfinished one, at most OUT's generation count). A learner whose generation
has a metrics.json is not retrained, so OUT trains from the next generation on. Existing targets are kept, so
rerunning is safe. A mixed learner's data at generation n does not depend on the run's generation count.
Without --variants only generation 0 is copied: new learners then start from the same model as SRC's learners.
--baselines unregularized continues the learner with no anchor in the same way. It has no variant entry: every
generation is a fit from random weights with strength 0 and the shared epochs and optimizer, and its batch at
generation n does not depend on the run's generation count (fresh_reset's does, so it cannot be continued).
Generation 0 is a fit on N real stories and does not depend on the fresh fraction, so a run that copies only
generation 0 may use another fresh_fraction than SRC.

It refuses unless the copied fits are what OUT would have trained:
  * every shared setting is equal (all keys except generations, seeds, baselines, variants; and fresh_fraction
    when only generation 0 is copied);
  * each listed variant has the same training keys in both runs (name, seeds and control may differ);
  * every copied generation recorded the strength, epochs, initialization and optimizer that OUT's config gives it
    (a field an older run did not record is skipped);
  * a generation 0 already in OUT is the one SRC's learners started from;
  * model.py and run.py are identical in the two frozen code copies, unless --allow-code-change is given. The
    differing files are then listed and recorded in OUT/reuse.json. Use it only when the change does not touch the
    code path of the reused variants (for example an option they do not set), because the earlier and later
    generations of one learner are then trained by different versions of the code.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

TRAINING_CODE = ('model.py', 'run.py')
NOT_TRAINING = {'name', 'seeds', 'control'}
SHARED_EXCEPT = {'generations', 'seeds', 'baselines', 'variants'}


def read(path):
    return json.loads(Path(path).read_text())


def reuse(src, out, names, allow_code_change=False, baselines=()):
    """Copy what can be reused from run `src` into planned run `out`; returns {task: last reused generation}."""
    a, b = read(src / 'config.json'), read(out / 'config.json')
    sys.path.insert(0, str(out / 'code'))      # OUT's frozen copy decides what OUT would train
    from language_model.tinystory_v2.common import optimizer_settings, variant_epochs, variant_strength

    free = SHARED_EXCEPT | (set() if names or baselines else {'fresh_fraction'})   # generation 0 does not depend on f
    differ = sorted(k for k in set(a) | set(b) if k not in free and a.get(k) != b.get(k))
    if differ:
        raise SystemExit(f'Shared settings differ from {src.name}: {differ}. Refusing to reuse its generations.')
    changed = {}
    for name in TRAINING_CODE:
        path = 'code/language_model/tinystory_v2/' + name
        old, new = (src / path).read_bytes(), (out / path).read_bytes()
        if old != new:
            if not allow_code_change:
                raise SystemExit(f'Training code ({name}) differs from the frozen copy in {src.name}. Refusing to '
                                 f'reuse; relaunch with a third argument noreuse to train every generation here.')
            changed[name] = dict(source_sha256=hashlib.sha256(old).hexdigest(),
                                 this_sha256=hashlib.sha256(new).hexdigest())
    if changed:
        print(f'  NOTE: training code differs from {src.name} in {sorted(changed)}; reusing anyway '
              f'(--allow-code-change).')

    variants = {}
    for name in names:
        va = next((v for v in a['variants'] if v['name'] == name), None)
        vb = next((v for v in b['variants'] if v['name'] == name), None)
        if va is None or vb is None:
            raise SystemExit(f'Variant {name} is missing from one of the two configs.')
        ka = {k: v for k, v in va.items() if k not in NOT_TRAINING}
        kb = {k: v for k, v in vb.items() if k not in NOT_TRAINING}
        if ka != kb:
            raise SystemExit(f'Variant {name} trains differently in the two runs: {ka} vs {kb}.')
        variants[name] = (vb, sorted(set(va.get('seeds', a['seeds'])) & set(vb.get('seeds', b['seeds']))))

    def copy(source, target):
        if target.exists():
            print(f'  exists, kept: {target.relative_to(out)}')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, target, ignore=shutil.ignore_patterns('training.pt*'))
            print(f'  copied {target.relative_to(out)}')

    # Generation 0: the model every reused learner descends from.
    seeds = sorted({s for _, shared in variants.values() for s in shared} | (set(a['seeds']) & set(b['seeds'])))
    carrying = any(v.get('carry_optimizer') for v in b['variants'])
    for seed in seeds:
        source, target = src / f'initial_s{seed}/g00', out / f'initial_s{seed}/g00'
        needs = ['metrics.json', 'model.pt'] + (['optimizer.pt'] if carrying else [])
        missing = [f for f in needs if not (source / f).exists()]
        if missing:
            raise SystemExit(f'{source} is missing {missing}: generation 0 of {src.name} cannot be reused.')
        if (target / 'metrics.json').exists() and \
                read(target / 'metrics.json').get('checkpoint_hash') != read(source / 'metrics.json').get('checkpoint_hash'):
            raise SystemExit(f'{target} is a different generation-0 model than the one in {src.name}; the reused '
                             f'learners would not descend from it. Use a new output directory.')
        copy(source, target)

    reused = {}
    for name, (v, shared) in variants.items():
        needs = ['metrics.json', 'model.pt'] + (['optimizer.pt'] if v.get('carry_optimizer') else [])
        for seed in shared:
            task, last = f'{name}_s{seed}', 0
            for g in range(1, min(a['generations'], b['generations']) + 1):
                source = src / task / f'g{g:02d}'
                if not all((source / f).exists() for f in needs):
                    break                                          # first unfinished generation: train from here
                m = read(source / 'metrics.json')
                wanted = dict(strength=variant_strength(b, v, g), epochs=variant_epochs(b, v),
                              initialization='previous' if v.get('init', 'scratch') == 'warm' else 'random',
                              optimizer=optimizer_settings(b, v))
                wrong = {k: (m[k], w) for k, w in wanted.items() if k in m and m[k] != w}
                if wrong or 'strength' not in m or 'epochs' not in m:
                    raise SystemExit(f'{source}: recorded settings differ from what this run would train '
                                     f'(recorded, wanted): {wrong or "strength/epochs not recorded"}. Refusing to reuse.')
                last = g
            for g in range(1, last + 1):
                copy(src / task / f'g{g:02d}', out / task / f'g{g:02d}')
            reused[task] = last
            rest = f'will train g{last + 1:02d}-g{b["generations"]:02d}' if last < b['generations'] else 'nothing left to train'
            print(f'{task}: reused {"g01-g%02d" % last if last else "no generation"} from {src.name}; {rest}')
    for name in baselines:
        if name != 'unregularized':
            raise SystemExit(f'Baseline {name} cannot be continued; only unregularized can.')
        if any(name not in c.get('baselines', ('unregularized', 'fresh_reset')) for c in (a, b)):
            raise SystemExit(f'Baseline {name} is not run by both configs.')
        for seed in sorted(set(a['seeds']) & set(b['seeds'])):
            task, last = f'{name}_s{seed}', 0
            for g in range(1, min(a['generations'], b['generations']) + 1):
                source = src / task / f'g{g:02d}'
                if not all((source / f).exists() for f in ('metrics.json', 'model.pt')):
                    break                                          # first unfinished generation: train from here
                m = read(source / 'metrics.json')
                wanted = dict(strength=0.0, epochs=b['epochs'], initialization='random', optimizer=optimizer_settings(b))
                wrong = {k: (m[k], w) for k, w in wanted.items() if k in m and m[k] != w}
                if wrong or 'epochs' not in m:
                    raise SystemExit(f'{source}: recorded settings differ from what this run would train '
                                     f'(recorded, wanted): {wrong or "epochs not recorded"}. Refusing to reuse.')
                last = g
            for g in range(1, last + 1):
                copy(src / task / f'g{g:02d}', out / task / f'g{g:02d}')
            reused[task] = last
            rest = f'will train g{last + 1:02d}-g{b["generations"]:02d}' if last < b['generations'] else 'nothing left to train'
            print(f'{task}: reused {"g01-g%02d" % last if last else "no generation"} from {src.name}; {rest}')
    (out / 'reuse.json').write_text(json.dumps(dict(source=str(src), reused_through_generation=reused,
                                                    training_code_changed=changed), indent=2) + '\n')
    return reused


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('src', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--variants', nargs='*', default=[])
    parser.add_argument('--baselines', nargs='*', default=[])
    parser.add_argument('--allow-code-change', action='store_true')
    args = parser.parse_args()
    reuse(args.src.expanduser().resolve(), args.out.expanduser().resolve(), args.variants, args.allow_code_change,
          args.baselines)


if __name__ == '__main__':
    main()
