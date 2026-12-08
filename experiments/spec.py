"""Trial expansion: turn suites, spec files, and sweep presets into resolved trial dicts.

The built-in suite/preset catalog lives in `catalog.py`; corpus validation and plan freezing
live in `plan.py`; CLI flag parsing lives in `cli.py`.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import re

from cdrseqgen.methods.registry import resolve
from cdrseqgen.visualization.sweep_table import RANKERS

from .catalog import GRID_DIMENSIONS, PRESETS, SUITES
from .core import fingerprint


def load_config(path, overrides=None, *, data_path=None):
    with Path(path).open() as handle:
        config = json.load(handle)
    config.update(overrides or {})
    config["method"] = resolve(config.get("method", "mlm")).name
    if data_path:
        config["data_path"] = data_path
    if not config.get("data_path"):
        raise ValueError(f"{path}: specify data_path in the config or pass --data")
    return config


def suite_trials(names, *, data_path=None):
    entries = []
    for name in names:
        if name not in SUITES:
            raise ValueError(f"Unknown suite {name!r}. Choose: {', '.join(SUITES)}")
        entries.extend(SUITES[name])
    compare_set = set(SUITES["compare"]) if "compare" in names else set()
    trials = []
    for entry in dict.fromkeys(entries):
        path, raw_overrides, suffix = entry
        config = load_config(path, dict(raw_overrides), data_path=data_path)
        if entry in compare_set:
            # Apply the generation protocol to every arm; do not rely on coinciding defaults.
            config.update(max_len=384, gen_top_p=0.9, gen_top_k=0, gen_temperature=1.0,
                          gen_num_examples=150, gen_num_samples=20, gen_seed=42,
                          gen_stratify=False, gen_judge="Exscientia/IgBert",
                          run_generative_eval=True)
            if config["method"] == "mlm":
                config["gen_length_mode"] = "inferred"
        trials.append(dict(source=path, config=config, grid={}, suffix=suffix))
    return trials


def _seed_neutral_stem(label):
    """Strip a trailing _s<int> or bare s<int> seed suffix so --seeds can re-expand cleanly."""
    if re.fullmatch(r"s[0-9]+", label):
        return ""
    return re.sub(r"_s[0-9]+$", "", label)


def _expand_arms_for_seeds(arms, seeds):
    """Replace any existing seed axis on `arms` with an explicit expansion over `seeds`."""
    unique_bases, seen = [], set()
    for arm in arms:
        stem = _seed_neutral_stem(arm["name"])
        base_overrides = {
            k: v for k, v in arm.get("overrides", {}).items()
            if k not in {"seed", "data_seed"}
        }
        key = (stem, arm.get("base_config"), json.dumps(base_overrides, sort_keys=True))
        if key not in seen:
            seen.add(key)
            unique_bases.append((stem, arm.get("base_config"), base_overrides))
    expanded = []
    for stem, arm_base, base_overrides in unique_bases:
        for seed in seeds:
            trial_name = f"{stem}_s{seed}" if stem else f"s{seed}"
            entry = {"name": trial_name, "overrides": {**base_overrides, "seed": seed, "data_seed": seed}}
            if arm_base is not None:
                entry["base_config"] = arm_base
            expanded.append(entry)
    return expanded


def _apply_s2s_depth_split(config, explicit_overrides, label):
    """Split an S2S scratch total `num_layers` override evenly into encoder/decoder depths."""
    if not (config["method"] == "s2s" and config.get("model_type") == "scratch"
            and "num_layers" in explicit_overrides
            and "num_encoder_layers" not in explicit_overrides
            and "num_decoder_layers" not in explicit_overrides):
        return
    total_layers = config["num_layers"]
    if not isinstance(total_layers, int) or isinstance(total_layers, bool) or total_layers < 2 or total_layers % 2:
        raise ValueError(
            f"{label}: S2S scratch requires even num_layers or explicit "
            f"num_encoder_layers/num_decoder_layers, got {total_layers!r}"
        )
    config["num_encoder_layers"] = total_layers // 2
    config["num_decoder_layers"] = total_layers // 2


def spec_trials(path, *, data_path=None, base_config=None, extra_overrides=None, seeds=None):
    """Expand a declarative recipe or template into the ordinary suite execution format.

    Paths use the repository root, like suite configs. Merge order is
    base < spec overrides < CLI --set overrides < trial overrides;
    --config swaps base_config on single-backbone specs, --seeds expands/replaces
    the seed axis, and --data may relocate the corpus.
    """
    with Path(path).open() as handle:
        spec = json.load(handle)

    def fields(value, allowed, where):
        if not isinstance(value, dict) or value.keys() - allowed:
            raise ValueError(f"{where}: expected an object with fields {sorted(allowed)}")

    def name(value, where):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
            raise ValueError(f"{where}: use a nonempty name containing letters, digits, '_' or '-'")
        return value

    fields(spec, {"name", "base_config", "overrides", "trials"}, "Experiment spec")
    experiment = name(spec.get("name"), "Experiment name")
    shared = spec.get("overrides", {})
    if not isinstance(shared, dict):
        raise ValueError("Spec overrides must be an object")
    cli_overrides = dict(extra_overrides or {})
    arms = spec.get("trials")
    if not isinstance(arms, list) or not arms:
        raise ValueError("Spec trials must be a nonempty list")

    for arm in arms:
        fields(arm, {"name", "base_config", "overrides"}, "Trial")
        name(arm.get("name"), "Trial name")
        if not isinstance(arm.get("overrides", {}), dict):
            raise ValueError(f"{arm.get('name')}: overrides must be an object")

    if base_config is not None and any(arm.get("base_config") for arm in arms):
        raise ValueError(
            f"{experiment}: cannot use --config on a multi-backbone spec whose trials "
            "declare their own base_config"
        )
    if seeds is not None:
        arms = _expand_arms_for_seeds(arms, seeds)

    trials, labels, identities = [], set(), set()
    for arm in arms:
        label = arm["name"]
        if label in labels:
            raise ValueError(f"Duplicate trial name: {label}")
        labels.add(label)
        base = base_config if base_config is not None else arm.get("base_config", spec.get("base_config"))
        if not isinstance(base, str) or not base:
            raise ValueError(f"{label}: specify base_config on the spec or trial")
        overrides = arm.get("overrides", {})
        config = load_config(base, {**shared, **cli_overrides, **overrides}, data_path=data_path)
        _apply_s2s_depth_split(config, {**cli_overrides, **overrides}, label)
        identity = fingerprint(config)
        if identity in identities:
            raise ValueError(f"{label}: duplicate resolved config; use distinct settings or seeds")
        identities.add(identity)
        trials.append(dict(source=base, config=config, grid={}, suffix=label))
    return trials, experiment


def _apply_loss_grid(config, grid_row):
    """Apply and normalize MLM weighted-loss sweep settings on `config` and `grid_row`."""
    if config["method"] != "mlm":
        raise ValueError("Loss sweeps require MLM; AR/S2S do not implement weighted loss")
    loss = grid_row["loss"]
    if loss not in {"cross_entropy", "weighted_cross_entropy"}:
        raise ValueError(f"Unsupported loss: {loss}")
    cw, aw = ((1., 1.) if loss == "cross_entropy" else
              (float(grid_row["core_w"]), float(grid_row["anchor_w"])))
    if min(cw, aw) < 0 or cw + aw <= 0:
        raise ValueError("Loss weights must be nonnegative with a positive total")
    # Only the ratio changes the objective; equal weights are plain CE.
    if cw == aw:
        loss, cw, aw = "cross_entropy", 1., 1.
    else:
        cw, aw = (cw / aw, 1.) if aw else (1., 0.)
    config.update(loss_type=loss, core_loss_weight=cw, anchor_loss_weight=aw)
    grid_row.update(loss=loss, core_w=str(cw), anchor_w=str(aw))


def _sweep_suffix(grid_row):
    suffix = (f"lr{grid_row['lr']}_wu{grid_row['warmup']}_wd{grid_row['weight_decay']}"
              f"_ep{grid_row['epochs']}_s{grid_row['seed']}")
    if grid_row["hidden"] != "__keep__":
        suffix += f"_h{grid_row['hidden']}"
    if grid_row["layers"] != "__keep__":
        suffix += f"_l{grid_row['layers']}"
    if grid_row["loss"] != "__keep__":
        suffix += f"_{grid_row['loss']}_{grid_row['core_w']}-{grid_row['anchor_w']}"
    return suffix


def sweep_trials(preset, base, *, grid=None, data_path=None):
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Choose: {', '.join(PRESETS)}")
    settings = dict(PRESETS[preset])
    for dimension, values in (grid or {}).items():
        if dimension not in GRID_DIMENSIONS:
            raise ValueError(f"Unknown grid dimension {dimension!r}; choose: {', '.join(GRID_DIMENSIONS)}")
        settings[dimension] = list(values)
    config = load_config(base, data_path=data_path)
    rank = settings.get("rank_metric", "core")
    select = settings.get("select_metric", "core_accuracy")
    generate = bool(settings.get("gen_eval", False))
    if rank not in RANKERS:
        raise ValueError(f"rank_metric must be one of {', '.join(RANKERS)}")
    if select not in {"core_accuracy", "accuracy"}:
        raise ValueError("select_metric must be core_accuracy or accuracy")
    if RANKERS[rank][0] != "epoch" and not generate:
        raise ValueError(f"rank_metric={rank} needs gen_eval=True")
    grids = [settings.get(dim, ["__keep__"]) for dim in GRID_DIMENSIONS]
    trials, seen = [], set()
    for values in itertools.product(*grids):
        grid_row = dict(zip(GRID_DIMENSIONS, values))
        c = dict(config)
        c.update(eval_split="validation", learning_rate=float(grid_row["lr"]),
                 warmup_ratio=float(grid_row["warmup"]), warmup_steps=0,
                 weight_decay=float(grid_row["weight_decay"]), num_train_epochs=float(grid_row["epochs"]),
                 lr_scheduler_type=settings.get("scheduler", "linear"),
                 early_stopping_patience=int(settings.get("patience", 5)),
                 early_stopping_threshold=float(settings.get("stop_threshold", 0.0001)),
                 metric_for_best_model=select, greater_is_better=True,
                 load_best_model_at_end=True, save_total_limit=1,
                 seed=int(grid_row["seed"]), data_seed=int(grid_row["seed"]),
                 run_generative_eval=generate)
        if grid_row["hidden"] != "__keep__" or grid_row["layers"] != "__keep__":
            if c.get("model_type") != "scratch":
                raise ValueError("Architecture sweeps currently require a scratch backbone")
        if grid_row["hidden"] != "__keep__":
            c.update(hidden_size=int(grid_row["hidden"]), intermediate_size=None)
        if grid_row["layers"] != "__keep__":
            c["num_layers"] = int(grid_row["layers"])
            if c["method"] == "s2s":
                c.update(num_encoder_layers=int(grid_row["layers"]),
                         num_decoder_layers=int(grid_row["layers"]))
        if grid_row["loss"] != "__keep__":
            _apply_loss_grid(c, grid_row)
        for setting_key, config_key in (("gen_examples", "gen_num_examples"),
                                        ("gen_samples", "gen_num_samples")):
            if setting_key in settings:
                c[config_key] = int(settings[setting_key])
        identity = fingerprint(c)
        if identity in seen:
            continue
        seen.add(identity)
        trials.append(dict(source=base, config=c, grid=grid_row, suffix=_sweep_suffix(grid_row)))
    return trials, rank
