"""Training-experiment CLI: `python -m experiments ...` (or `./experiments/run.sh ...`).

  list | plan | run | status | resume      named templates, specs, suites, and sweeps

`experiments/run.sh` activates the `cdrprj` environment (when present) and invokes `python -m experiments`.
For cross-model benchmarking and audits, use `experiments/benchmark.sh` (`python -m benchmark`).
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys

from .catalog import GRID_DIMENSIONS, PRESETS, SUITES
from .core import batch_status, needs_generation
from .execute import execute
from .plan import build_plan, frozen_resume_plan, gpu_devices
from .spec import spec_trials

ROOT = Path(__file__).resolve().parents[1]
PROG = 'python -m experiments'

LEGACY_OVERRIDES = {
    'DATA_PATH', 'DRY_RUN', 'EXPERIMENT_DIR', 'SWEEP_DIR', 'SEED',
    'ENCODER_INIT', 'FREEZE_ENCODER', 'GEN_EVAL', 'RANK_METRIC', 'SELECT_METRIC',
    'GEN_EXAMPLES', 'GEN_SAMPLES', 'PATIENCE', 'STOP_THRESHOLD', 'SCHEDULER',
    'LRS', 'WARMUPS', 'WEIGHT_DECAYS', 'EPOCH_LIST', 'HIDDEN_SIZES',
    'NUM_LAYERS', 'LOSS_TYPES', 'CORE_WEIGHTS', 'ANCHOR_WEIGHTS', 'SEEDS',
}

SPEC_SOURCES = (
    ('template', Path('configs/templates')),
)


# --- CLI Override Parsers ------------------------------------------------------------------------


def parse_override_value(raw):
    """Parse a CLI --set value as JSON when valid (numbers, bools, null), else keep as string."""
    text = raw.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def parse_set_overrides(entries):
    """Parse repeatable KEY=VALUE CLI overrides into a typed dictionary."""
    overrides = {}
    for entry in entries or ():
        key, sep, raw = entry.partition('=')
        key = key.strip()
        if not sep or not key or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key):
            raise ValueError(f'Use --set KEY=VALUE with a valid config key, got {entry!r}')
        if key in overrides:
            raise ValueError(f'Duplicate --set override for key {key!r}')
        overrides[key] = parse_override_value(raw)
    return overrides


def parse_seeds(raw):
    """Parse comma/space-separated nonnegative unique integer seeds, e.g. '42,43,44'."""
    if raw is None:
        return None
    parts = [part for part in re.split(r'[,\s]+', str(raw).strip()) if part]
    if not parts or any(not re.fullmatch(r'[0-9]+', part) for part in parts):
        raise ValueError(f'Use nonnegative integer seeds (e.g. --seeds 42,43), got {raw!r}')
    seeds = [int(part) for part in parts]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f'Duplicate seeds are not allowed: {raw!r}')
    return seeds


def parse_grid_overrides(entries):
    """Parse repeatable DIM=V1,V2 CLI sweep overrides into {dimension: [values]}."""
    overrides = {}
    for entry in entries or ():
        dimension, separator, values = entry.partition('=')
        if not separator or dimension not in GRID_DIMENSIONS:
            raise ValueError(
                'Use --grid DIM=VALUE,VALUE; dimensions: ' + ', '.join(GRID_DIMENSIONS)
            )
        parts = [part.strip() for part in values.split(',')]
        if not all(parts):
            raise ValueError(f'Empty grid value: {entry}')
        if dimension in overrides:
            raise ValueError(f'Duplicate grid dimension: {dimension}')
        overrides[dimension] = parts
    return overrides


# --- Template Discovery & Environment Guard ------------------------------------------------------


def recipe_entries():
    """Return [(kind, name, path)] across `SPEC_SOURCES` (`configs/templates/`); reject collisions."""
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
    """Index declared experiment templates by name."""
    return {name: path for _, name, path in recipe_entries()}


def explicit_environment():
    """Refuse hidden legacy experiment choices; keep ordinary runtime/cache vars."""
    stale = sorted(key for key in LEGACY_OVERRIDES if os.environ.get(key))
    if stale:
        raise ValueError('Named commands use configs and flags. Clear legacy overrides first: '
                         'unset ' + ' '.join(stale))
    return dict(os.environ)


# --- Terminal Formatting & Plan Translation ------------------------------------------------------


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
        trials, _ = spec_trials(path)
        rows.append((entry_kind, name, len(trials), str(path)))
    if kind is None:
        rows.extend(('suite', name, len(set(paths)), 'built-in model/loop group')
                    for name, paths in SUITES.items())
        rows.extend(('sweep', f'sweep:{name}', 'grid', 'use --config and optionally --grid')
                    for name in PRESETS)
    table(['KIND', 'NAME', 'TRIALS', 'DEFINITION'], rows)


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


def make_plan(args):
    """Translate a named template/spec, suite, or explicit sweep grid into a frozen plan."""
    env = explicit_environment()
    set_entries = getattr(args, 'set', None) or []
    seeds_arg = getattr(args, 'seeds', None)
    if args.experiment.startswith('sweep:'):
        if set_entries or seeds_arg is not None:
            raise ValueError('Use --grid for sweep:PRESET (e.g. --grid seed=42,43)')
        plan, devices = build_plan(
            'sweep',
            args.experiment.removeprefix('sweep:'),
            gpus=args.gpus,
            data_path=args.data,
            base_config=args.config,
            grid=parse_grid_overrides(args.grid),
        )
    elif args.experiment in SUITES:
        if args.config or args.grid or set_entries or seeds_arg is not None:
            raise ValueError('--config, --grid, --set and --seeds do not apply to built-in suites')
        plan, devices = build_plan(
            'suite',
            args.experiment,
            gpus=args.gpus,
            data_path=args.data,
        )
    else:
        if args.grid:
            raise ValueError('--grid applies to sweep:PRESET only; use --set KEY=VALUE and --seeds for templates/specs')
        if args.experiment.endswith('.json'):
            spec_path = args.experiment
        else:
            path = recipes().get(args.experiment)
            if path is None:
                raise ValueError(f'Unknown experiment {args.experiment!r}; use experiments/run.sh list')
            spec_path = str(path)
        plan, devices = build_plan(
            'spec',
            spec_path,
            gpus=args.gpus,
            data_path=args.data,
            base_config=args.config,
            extra_overrides=parse_set_overrides(set_entries) if set_entries else None,
            seeds=parse_seeds(seeds_arg),
        )
    return plan, devices, env


# --- Argument Parser & Subcommand Handlers -------------------------------------------------------


def parser():
    result = argparse.ArgumentParser(
        prog=PROG,
        description='Plan, launch, and inspect CDRSeqGen training experiments.',
    )
    commands = result.add_subparsers(dest='command')
    list_cmd = commands.add_parser('list', help='list templates, suites, and sweeps')
    list_cmd.add_argument('--templates', action='store_true', help='show only reusable templates')
    for name in ('plan', 'run'):
        command = commands.add_parser(name, help=('inspect without running' if name == 'plan'
                                                  else 'start a fresh batch'))
        command.add_argument('experiment', help='template name, spec JSON path, suite, or sweep:PRESET')
        command.add_argument('--gpus', default='0', help='comma-separated GPU IDs (default: 0)')
        command.add_argument('--data', help='explicit corpus override')
        command.add_argument('--config', help='base config override for a template/spec or sweep:PRESET')
        command.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                             help='override a shared config key on a template/spec (repeatable), '
                                  'e.g. --set learning_rate=3e-5 --set target_region=h1')
        command.add_argument('--seeds', help='expand/replace template seeds (comma-separated ints, e.g. 42,43,44)')
        command.add_argument('--grid', action='append', default=[], metavar='DIM=VALUES',
                             help='sweep dimension for sweep:PRESET, e.g. --grid seed=42,43')
        if name == 'plan':
            command.add_argument('--json', action='store_true', help='print the full resolved plan')
        else:
            command.add_argument('--output', help='new batch directory (default: timestamped)')
    status = commands.add_parser('status', help='read batch progress and verify completed artifacts')
    status.add_argument('batch', help='batch directory containing plan.json')
    status.add_argument('--json', action='store_true')
    resume = commands.add_parser('resume', help='skip completed trials; restart unfinished training')
    resume.add_argument('batch', help='batch directory containing plan.json')
    resume.add_argument('--gpus', default='0')
    return result


def _cmd_list(args):
    show_list(kind='template' if args.templates else None)
    return 0


def _cmd_plan(args):
    plan, devices, _ = make_plan(args)
    if args.json:
        print(json.dumps(plan, indent=2))
    else:
        show_plan(plan, devices)
    return 0


def _cmd_run(args):
    plan, devices, env = make_plan(args)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    tag = ('sweep_' if plan['mode'] == 'sweep' else '') + plan['name']
    batch = Path(args.output or f'results/runs/{stamp}_{tag}').expanduser().resolve()
    if batch.exists() and (not batch.is_dir() or any(batch.iterdir())):
        raise ValueError(f'{batch} already exists; use experiments/run.sh resume BATCH')
    show_plan(plan, devices)
    return execute(plan, devices, batch, env)


def _cmd_status(args):
    status = batch_status(Path(args.batch).expanduser().resolve())
    if args.json:
        print(json.dumps(status, indent=2))
        return 0
    print(f"{status['name']}: {status['completed']}/{status['total']} complete; "
          f"batch lock {'active' if status['active'] else 'inactive'}")
    table(['TRIAL', 'SEED', 'STATUS', 'RUN DIRECTORY'],
          [(row['trial'], row['seed'], row['status'], row['run_dir'])
           for row in status['trials']])
    if not status['active'] and any(row['status'] == 'running' for row in status['trials']):
        print('The running journal row has an inactive batch lock; inspect its log.')
    return 0


def _cmd_resume(args):
    env = explicit_environment()
    devices = gpu_devices(args.gpus)
    batch = Path(args.batch).expanduser().resolve()
    plan = frozen_resume_plan(batch)
    show_plan(plan, devices)
    print('Batch resume skips verified completed trials. Unfinished training restarts '
          'from scratch; checkpoint recovery is a separate operation.', flush=True)
    return execute(plan, devices, batch, env)


COMMANDS = {
    'list': _cmd_list,
    'plan': _cmd_plan,
    'run': _cmd_run,
    'status': _cmd_status,
    'resume': _cmd_resume,
}


def main(argv=None):
    """Run only the requested command; an empty invocation displays help."""
    os.chdir(ROOT)
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    if args.command is None:
        argument_parser.print_help()
        return 0
    try:
        return COMMANDS[args.command](args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('Interrupted. Inspect the saved batch with experiments/run.sh status BATCH.', file=sys.stderr)
        return 130
