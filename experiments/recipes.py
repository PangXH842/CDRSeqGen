"""Named experiment commands: discover recipes, show and plan them, refuse hidden legacy overrides."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .core import needs_generation
from .plan import build_plan
from .spec import (
    DIMENSIONS,
    PRESETS,
    SUITES,
    parse_seeds,
    parse_set_overrides,
    spec_trials,
)


LEGACY_OVERRIDES = {
    'DATA_PATH', 'DRY_RUN', 'EXPERIMENT_DIR', 'SWEEP_DIR', 'SEED',
    'ENCODER_INIT', 'FREEZE_ENCODER', 'GEN_EVAL', 'RANK_METRIC', 'SELECT_METRIC',
    'GEN_EXAMPLES', 'GEN_SAMPLES', 'PATIENCE', 'STOP_THRESHOLD', 'SCHEDULER',
    *DIMENSIONS.values(),
}

SPEC_SOURCES = (
    ('template', Path('experiments/specs/templates')),
    ('study', Path('experiments/specs/studies')),
    ('recipe', Path('experiments/specs')),
)


def recipe_entries():
    """Return [(kind, name, path)] across templates/, studies/, and top-level specs; reject collisions."""
    entries, seen = [], set()
    for kind, directory in SPEC_SOURCES:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob('*.json')):
            spec = json.loads(path.read_text())
            name = spec['name']
            if name in seen or name in SUITES or name.startswith('sweep:'):
                raise ValueError(f'Ambiguous experiment name {name!r}: {path}; use unique names')
            seen.add(name)
            entries.append((kind, name, path))
    return entries


def recipes():
    """Index declared specs (templates, studies, and top-level recipes) by name."""
    return {name: path for _, name, path in recipe_entries()}


def table(headers, rows):
    """Print a small aligned table, preserving readable names and missing values."""
    rows = [[str(value) for value in row] for row in rows]
    widths = [max([len(header), *(len(row[i]) for row in rows)])
              for i, header in enumerate(headers)]
    for row in [headers, *rows]:
        print('  '.join(value.ljust(width) for value, width in zip(row, widths)).rstrip())


def show_list(kind=None):
    """List available choices without hashing corpora or importing model code."""
    rows = []
    for entry_kind, name, path in recipe_entries():
        if kind and entry_kind != kind:
            continue
        trials, _ = spec_trials(path, {})
        rows.append((entry_kind, name, len(trials), str(path)))
    if kind is None:
        rows.extend(('suite', name, len(set(paths)), 'built-in model/loop group')
                    for name, paths in SUITES.items())
        rows.extend(('sweep', f'sweep:{name}', 'grid', 'use --config and optionally --grid')
                    for name in PRESETS)
    table(['KIND', 'NAME', 'TRIALS', 'DEFINITION'], rows)


def explicit_environment():
    """Refuse hidden legacy experiment choices; keep ordinary runtime/cache vars."""
    stale = sorted(key for key in LEGACY_OVERRIDES if os.environ.get(key))
    if stale:
        raise ValueError('Named commands use configs and flags. Clear legacy overrides first: '
                         'unset ' + ' '.join(stale))
    return dict(os.environ)


def make_plan(args):
    """Translate a named template/study/spec, suite, or explicit sweep grid into the shared plan."""
    env = explicit_environment()
    if args.data:
        env['DATA_PATH'] = args.data
    set_entries = getattr(args, 'set', None) or []
    seeds_arg = getattr(args, 'seeds', None)
    spec_options = None
    if args.experiment.startswith('sweep:'):
        if set_entries or seeds_arg is not None:
            raise ValueError('Use --grid for sweep:PRESET (e.g. --grid seed=42,43)')
        preset = args.experiment.removeprefix('sweep:')
        base = args.config or 'configs/mlm/heavy/h3_scratch.json'
        for entry in args.grid:
            dimension, separator, values = entry.partition('=')
            if not separator or dimension not in DIMENSIONS:
                raise ValueError('Use --grid DIM=VALUE,VALUE; dimensions: '
                                 + ', '.join(DIMENSIONS))
            parts = values.split(',')
            if not all(part.strip() for part in parts):
                raise ValueError(f'Empty grid value: {entry}')
            key = DIMENSIONS[dimension]
            if key in env:
                raise ValueError(f'Duplicate grid dimension: {dimension}')
            env[key] = ' '.join(part.strip() for part in parts)
        arguments = [args.gpus, 'sweep', preset, base]
    elif args.experiment in SUITES:
        if args.config or args.grid or set_entries or seeds_arg is not None:
            raise ValueError('--config, --grid, --set and --seeds do not apply to built-in suites')
        arguments = [args.gpus, args.experiment]
    else:
        if args.grid:
            raise ValueError('--grid applies to sweep:PRESET only; use --set KEY=VALUE and --seeds for templates/specs')
        if args.experiment.endswith('.json'):
            spec_path = args.experiment
        else:
            path = recipes().get(args.experiment)
            if path is None:
                raise ValueError(f'Unknown experiment {args.experiment!r}; use run.sh list')
            spec_path = str(path)
        extra_overrides = parse_set_overrides(set_entries) if set_entries else None
        seeds = parse_seeds(seeds_arg)
        if args.config or extra_overrides or seeds is not None:
            spec_options = dict(base_config=args.config, extra_overrides=extra_overrides, seeds=seeds)
        arguments = [args.gpus, 'spec', spec_path]
    plan, devices = build_plan(arguments, env, spec_options=spec_options)
    return plan, devices, env


def show_plan(plan, devices):
    """Show resolved arms and the evaluation information that matters to a comparison."""
    print(f"{plan['name']}: {len(plan['trials'])} trials; GPU(s) {','.join(devices)}")
    rows = []
    for trial in plan['trials']:
        c = trial['config']
        partner = 'with' if c.get('include_partner_chain', False) else 'without'
        evaluation = 'with+without' if c.get('gen_eval_context_ablation') else partner
        length = c.get('gen_length_mode', 'fixed_native') if c['method'] == 'mlm' else 'EOS'
        budget = (f"{c.get('gen_num_examples', 150)}x{c.get('gen_num_samples', 20)}"
                  if needs_generation(c) else 'disabled')
        rows.append((trial['suffix'] or Path(trial['source']).stem, c['method'],
                     c['model_type'], c.get('seed', 42), partner,
                     c.get('context_dropout', 0), evaluation, length, budget,
                     c.get('gen_judge_partner_context', 'trained')))
    table(['TRIAL', 'METHOD', 'MODEL', 'SEED', 'TRAIN', 'DROP', 'EVAL',
           'LENGTH', 'DRAWS', 'JUDGE CONTEXT'], rows)
    for path, data in plan['datasets'].items():
        print(f"Data: {path}\nSHA-256: {data['sha256']}; splits: {data['splits']}")
    print(f"Source: {plan['runtime']['source_sha256']}")
