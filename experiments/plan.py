"""Turn trials into a frozen plan, validate corpora, and re-check a stored plan before resume."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re

from cdrseqgen.artifacts import sha256_file

from .core import fingerprint, read_plan, source_identity
from .spec import spec_trials, suite_trials, sweep_trials


def gpu_devices(value):
    """Parse an explicit device list (e.g. '0' or '0,1,2')."""
    devices = re.split(r'[,\s]+', str(value).strip())
    if (not devices or any(not re.fullmatch(r'[0-9]+', device) for device in devices)
            or len(set(devices)) != len(devices)):
        raise ValueError('Use distinct nonnegative GPU IDs, e.g. --gpus 0,1')
    return devices


def _inspect_corpus(path):
    """Hash a dataset JSON once and summarize its splits, antigen coverage, and chain presence."""
    with Path(path).open() as handle:
        entries = json.load(handle)
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Empty or invalid corpus: {path}")
    splits, antigen = {}, {}
    chains = {"heavy": {}, "light": {}}
    for row in entries:
        split = row.get("split")
        if not isinstance(split, str):
            raise ValueError(f"{path}: every entry must declare a named split")
        splits[split] = splits.get(split, 0) + 1
        if row.get("antigen"):
            antigen[split] = antigen.get(split, 0) + 1
        # Counted per chain because an unpaired corpus carries only one of them, and the
        # partner chain a run needs depends on which loop it targets.
        for chain, seen in chains.items():
            if row.get(chain):
                seen[split] = seen.get(split, 0) + 1
    return dict(sha256=sha256_file(path), splits=splits, antigen=antigen, chains=chains)


def validate_datasets(trials, mode):
    """Inspect each effective corpus once and enforce split, antigen, and partner-chain gates."""
    datasets = {}
    for trial in trials:
        config = trial["config"]
        path = str(Path(config["data_path"]).expanduser().resolve())
        config["data_path"] = path
        info = datasets.setdefault(path, None)
        if info is None:
            info = datasets[path] = _inspect_corpus(path)
        evaluation = config.get("eval_split")
        needed = {"train", "validation", "test"} if mode == "sweep" else {"train", evaluation}
        if not evaluation or needed - info["splits"].keys():
            raise ValueError(f"{trial['source']}: {path} must contain {sorted(needed, key=str)} "
                             "and declare an explicit eval_split")
        if config.get("include_antigen") and any(
                not info["antigen"].get(split) for split in ("train", evaluation)):
            raise ValueError(f"{trial['source']}: antigen context requested but missing from "
                             f"train/{evaluation} in {path}")
        # Refuse partner context that an unpaired corpus cannot supply, rather than silently
        # training uncontextualised under a partner-tagged run name.
        target = str(config.get("target_region", "h3")).lower()
        partner = "heavy" if target.startswith("l") else "light"
        if config.get("include_partner_chain") and any(
                not info.get("chains", {}).get(partner, {}).get(split)
                for split in ("train", evaluation)):
            raise ValueError(f"{trial['source']}: partner-chain context requested for target "
                             f"{target} but {path} has no {partner} chain in train/{evaluation}. "
                             "An unpaired corpus can only run without partner context.")
    return datasets


def finalize_plan(mode, name, trials, *, rank_metric=None):
    """Validate corpora, compute frozen trial identities, and assemble a plan dict."""
    if not trials:
        raise ValueError("The experiment contains no trials")
    datasets = validate_datasets(trials, mode)
    runtime = source_identity()
    for trial in trials:
        c = trial["config"]
        dataset = datasets[c["data_path"]]["sha256"]
        # The corpus hash pins content; its resolved location remains provenance, not identity.
        identity = {k: v for k, v in c.items() if k != "data_path"}
        trial["trial_id"] = fingerprint(dict(config=identity, dataset=dataset, runtime=runtime))
        setting = {k: v for k, v in identity.items() if k not in {"seed", "data_seed"}}
        trial["setting_id"] = fingerprint(dict(config=setting, dataset=dataset, runtime=runtime))
    # Devices/output are execution choices, not part of scientific identity.
    return dict(schema_version=1, mode=mode, name=name, rank_metric=rank_metric,
                runtime=runtime, datasets=datasets, trials=trials)


def build_plan(
    kind,
    target,
    *,
    gpus="0",
    data_path=None,
    base_config=None,
    extra_overrides=None,
    seeds=None,
    grid=None,
):
    """Resolve a spec, suite, or sweep into a frozen (plan, devices) pair."""
    devices = gpu_devices(gpus)
    if kind == "spec":
        if not target:
            raise ValueError("Specify a spec JSON path")
        trials, name = spec_trials(
            target,
            data_path=data_path,
            base_config=base_config,
            extra_overrides=extra_overrides,
            seeds=seeds,
        )
        mode, rank = "suite", None  # Reuse suite validation, execution, reports and resume.
    elif kind == "sweep":
        base = base_config or "configs/mlm/scratch.json"
        trials, rank = sweep_trials(target, base, grid=grid, data_path=data_path)
        mode, name = "sweep", target
    elif kind == "suite":
        names = [target] if isinstance(target, str) else list(target)
        if not names:
            raise ValueError("Specify at least one suite name")
        trials = suite_trials(names, data_path=data_path)
        mode, name, rank = "suite", "_".join(dict.fromkeys(names)), None
    else:
        raise ValueError(f"Unknown plan kind {kind!r}; expected 'spec', 'suite', or 'sweep'")
    return finalize_plan(mode, name, trials, rank_metric=rank), devices


def frozen_resume_plan(batch):
    """Validate stored settings against current code/data, without rereading templates or specs.

    Recompute trial identities as well as corpus hashes so a modified frozen
    config cannot be executed under an old trial ID or skip an incompatible run.
    """
    plan = read_plan(batch)
    if source_identity() != plan['runtime']:
        raise ValueError('Source/runtime differs from the frozen plan; use the original '
                         'checkout/environment or start a new batch')
    checked = copy.deepcopy(plan)
    actual_data = validate_datasets(checked['trials'], checked['mode'])
    if actual_data != plan['datasets'] or checked != plan:
        raise ValueError('Dataset differs from the frozen plan; restore the original corpus')
    seen = set()
    for trial in plan['trials']:
        config = {k: v for k, v in trial['config'].items() if k != 'data_path'}
        dataset = actual_data[trial['config']['data_path']]['sha256']
        identity = fingerprint(dict(config=config, dataset=dataset, runtime=plan['runtime']))
        setting = {k: v for k, v in config.items() if k not in {'seed', 'data_seed'}}
        setting_id = fingerprint(dict(config=setting, dataset=dataset, runtime=plan['runtime']))
        if (identity != trial['trial_id'] or setting_id != trial['setting_id']
                or identity in seen):
            raise ValueError('Frozen trial identity differs from its config; restore plan.json')
        seen.add(identity)
    return plan
