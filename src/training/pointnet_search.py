"""Joint Sobol sampling and local refinement for the radar models."""

import math
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf
from scipy.stats import qmc

from config.models import ModelConfig
from config.training import TrainingConfig, TuneConfig
from evaluation.records import Candidate, Setting

AUGMENT = "model.augment."
LR = "training.lr"
DECAY = "training.weight_decay"
RATIO = "training.oversample_ratio"
CLASS_WEIGHTS = "training.class_weights"
INTEGER_AXES = {"batch_size", "width", "hidden", "feat_dim"}
REVERSAL_MODES = ("time_reverse", "doppler_reverse")


@dataclass
class RefinementConfig:
    """Resolution and state transitions for the local search."""

    log_factor: float
    log_subdivisions: int
    weight_decay_from_off: list[float]
    oversample_from_off: list[float]
    steps: dict[str, float]
    orientation_modes: Sequence[str] = ()
    yaw_from_off: Sequence[float] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.log_factor) or self.log_factor <= 1:
            raise ValueError("refinement.log_factor must be finite and greater than one")
        if type(self.log_subdivisions) is not int or self.log_subdivisions < 1:
            raise ValueError("refinement.log_subdivisions must be a positive integer")
        bounds = self.weight_decay_from_off
        if len(bounds) != 2 or not 0 < bounds[0] <= bounds[1] < math.inf:
            raise ValueError("refinement.weight_decay_from_off needs two positive, ordered bounds")
        if not self.oversample_from_off or any(not 0 < value <= 1 for value in self.oversample_from_off):
            raise ValueError("refinement.oversample_from_off needs ratios in (0, 1]")
        if any(not 0 < value <= 180 for value in self.yaw_from_off):
            raise ValueError("refinement.yaw_from_off needs angles in (0, 180]")
        if set(self.orientation_modes) - {"off", "mirror", "yaw"}:
            raise ValueError("refinement.orientation_modes must use off, mirror or yaw")
        if any(not math.isfinite(step) or step <= 0 for step in self.steps.values()):
            raise ValueError("refinement steps must be finite and positive")
        if any(self.steps.get(key, 1) % 1 for key in INTEGER_AXES):
            raise ValueError("refinement steps for model sizes and batch size must be integers")


@dataclass
class SearchSpace:
    learning_rate: list[float]
    learning_rate_levels: int
    weight_decay: list[float]
    weight_decay_levels: int
    architecture: dict[str, list[float]]
    training: dict[str, list[Any]]
    augmentation: dict[str, list[float | str]]
    balance_control_ratio: float
    mild_augmentation: dict[str, Any]
    refinement: RefinementConfig

    @classmethod
    def load(cls, path: Path) -> "SearchSpace":
        try:
            values = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
            if not isinstance(values, dict):
                raise ValueError("expected a YAML mapping")
            for key in ("weight_decay_zero_share", "oversampling_off_share",
                        "augmentation_off_share", "orientation_mirror_share"):
                values.pop(key, None)  # Older search files now use equal shares as well.
            # Search files created before discretization inherit the new resolution settings.
            if ({"learning_rate_levels", "weight_decay_levels", "refinement"} - values.keys()
                    or "log_subdivisions" not in values["refinement"]):
                defaults_path = Path(__file__).resolve().parents[2] / "config/search/pointnet.yaml"
                defaults = OmegaConf.load(defaults_path)
                for key in ("learning_rate_levels", "weight_decay_levels"):
                    values.setdefault(key, defaults[key])
                values.setdefault("refinement", OmegaConf.to_container(defaults.refinement, resolve=True))
                values["refinement"].setdefault("log_subdivisions", defaults.refinement.log_subdivisions)
            values["refinement"] = RefinementConfig(**values["refinement"])
            return cls(**values)
        except (OSError, ValueError, TypeError) as error:
            raise ValueError(f"Invalid Sobol search space at {path}: {error}") from error

    def __post_init__(self) -> None:
        for bounds in (self.learning_rate, self.weight_decay):
            if len(bounds) != 2 or not 0 < bounds[0] <= bounds[1] < math.inf:
                raise ValueError("log ranges need two positive, ordered bounds")
        if any(type(levels) is not int or levels < 2 for levels in
               (self.learning_rate_levels, self.weight_decay_levels)):
            raise ValueError("phase-one log grids must have at least two levels")
        if any(not choices or len(set(choices)) != len(choices)
               for group in (self.architecture, self.training, self.augmentation) for choices in group.values()):
            raise ValueError("search choices must be non-empty lists of distinct values")
        numeric_augment = {name for name, choices in self.augmentation.items()
                           if name != "reversal" and not all(isinstance(value, bool) for value in choices)}
        missing = {"batch_size", "oversample_ratio", *self.architecture, *numeric_augment} - self.refinement.steps.keys()
        if missing:
            raise ValueError(f"refinement steps missing for {', '.join(sorted(missing))}")
        if "orientation" in self.augmentation and not (self.refinement.orientation_modes and
                                                        self.refinement.yaw_from_off):
            raise ValueError("orientation refinement needs orientation_modes and yaw_from_off")
        if "reversal" in self.augmentation:
            if set(self.augmentation["reversal"]) - {0, *REVERSAL_MODES}:
                raise ValueError("reversal choices must be 0, time_reverse or doppler_reverse")
            if set(REVERSAL_MODES) & self.augmentation.keys():
                raise ValueError("reversal cannot be combined with a separate reversal switch")

    @cached_property
    def learning_rate_grid(self) -> tuple[float, ...]:
        return _log_grid(self.learning_rate, self.learning_rate_levels, self.refinement.log_subdivisions)

    @cached_property
    def weight_decay_grid(self) -> tuple[float, ...]:
        return _log_grid(self.weight_decay, self.weight_decay_levels, self.refinement.log_subdivisions)


def default_setting(model: str = "pointnet") -> Setting:
    training = asdict(TrainingConfig())
    model_config = ModelConfig(name=model)
    return {
        **{f"model.arch.{name}": value for name, value in asdict(model_config.arch).items()},
        **{f"{AUGMENT}{name}": value for name, value in asdict(model_config.augment).items()},
        **{f"training.{name}": training[name]
           for name in ("batch_size", "class_weights", "oversample_ratio", "lr", "weight_decay")},
    }


def _controls(space: SearchSpace, model: str = "pointnet") -> list[Setting]:
    default = default_setting(model)
    no_augment = {name: False if value is False else 0 for name, value in default.items() if name.startswith(AUGMENT)}
    ratio = space.balance_control_ratio
    balances = [(True, None), (False, None), (False, ratio), (True, ratio)]
    controls = [
        {**default, **augment, CLASS_WEIGHTS: weights, RATIO: ratio}
        for augment in ({}, no_augment)
        for weights, ratio in balances
    ]
    controls.append({**default, **{f"{AUGMENT}{name}": value for name, value in space.mild_augmentation.items()}})
    return controls


def _pick(u: float, values: Sequence) -> Any:
    return values[min(int(u * len(values)), len(values) - 1)]


def _log_grid(bounds: list[float], levels: int, subdivisions: int) -> tuple[float, ...]:
    """Return a fine logarithmic grid whose every subdivision-th entry is a coarse choice."""
    low, high = bounds
    if low == high:
        return (low,)
    return tuple(np.geomspace(low, high, (levels - 1) * subdivisions + 1).tolist())


def _augment_setting(name: str, value: float | str) -> Setting:
    if name == "orientation":
        return {f"{AUGMENT}yaw_deg": 0 if value == "mirror" else value,
                f"{AUGMENT}mirror": value == "mirror"}
    if name == "reversal":
        return {f"{AUGMENT}{mode}": value == mode for mode in REVERSAL_MODES}
    return {f"{AUGMENT}{name}": value}


def _sample(row: np.ndarray, space: SearchSpace) -> Setting:
    lr, decay, *coordinates = row.tolist()
    stride = space.refinement.log_subdivisions
    setting = {
        LR: _pick(lr, space.learning_rate_grid[::stride]),
        DECAY: _pick(decay, (0.0, *space.weight_decay_grid[::stride])),
    }
    draws = iter(coordinates)
    for name, values in space.architecture.items():
        setting[f"model.arch.{name}"] = _pick(next(draws), values)
    for name, values in space.training.items():
        if name == "oversample_ratio":
            values = [None, *values]
        setting[f"training.{name}"] = _pick(next(draws), values)
    for name, values in space.augmentation.items():
        choices = values if 0 in values else [0.0, *values]
        value = _pick(next(draws), choices)
        setting.update(_augment_setting(name, value))
    return setting


def _local_choices(
    choices: Sequence[float], current: float, step: float, *, from_off: bool = False,
) -> list[float]:
    """Build a local grid using midpoints to the nearest coarse choices."""
    values = sorted({Decimal(str(value)) for value in choices})
    center = min(max(Decimal(str(current)), values[0]), values[-1])
    i = bisect_left(values, center)
    right = i + (values[i] == center)
    low = (values[i - 1] + center) / 2 if i else values[0]
    high = (values[right] + center) / 2 if right < len(values) else values[-1]
    if from_off and center == 0 and len(values) > 1:
        high = values[1]
    quantum = Decimal(str(step))
    ticks = range(math.ceil(low / quantum), math.floor(high / quantum) + 1)
    points = {center, *(tick * quantum for tick in ticks)}
    return [float(value) for value in sorted(points)]


def _log_bounds(value: float, bounds: list[float], factor: float) -> tuple[float, float]:
    low, high = bounds
    center = min(high, max(low, value))
    return max(low, center / factor), min(high, center * factor)


@dataclass
class _RefinementAxis:
    current: Any
    choices: Sequence[Any] = ()

    def draw(self, rng: np.random.Generator) -> Any:
        choices = [value for value in dict.fromkeys(self.choices) if value != self.current]
        return _pick(rng.random(), choices) if choices else self.current


def _model_axes(parent: Setting, space: SearchSpace) -> dict[str, _RefinementAxis]:
    rules = space.refinement
    decay = parent[DECAY]
    if decay:
        decay_bounds = _log_bounds(decay, space.weight_decay, rules.log_factor)
    else:
        low, high = space.weight_decay
        start, end = rules.weight_decay_from_off
        decay_bounds = min(high, max(low, start)), min(high, max(low, end))
    lr_bounds = _log_bounds(parent[LR], space.learning_rate, rules.log_factor)
    ratio = parent[RATIO]
    ratios = space.training["oversample_ratio"]
    ratio_choices = (_local_choices(ratios, ratio, rules.steps["oversample_ratio"]) if ratio is not None
                     else [value for value in rules.oversample_from_off if min(ratios) <= value <= max(ratios)])
    if not ratio_choices:
        ratio_choices = [min(ratios)]
    batch = "training.batch_size"
    axes = {
        LR: _RefinementAxis(parent[LR], [value for value in space.learning_rate_grid
                                        if lr_bounds[0] <= value <= lr_bounds[1]]),
        DECAY: _RefinementAxis(decay, [0.0, *(value for value in space.weight_decay_grid
                                             if decay_bounds[0] <= value <= decay_bounds[1])]),
        batch: _RefinementAxis(parent[batch], [int(value) for value in _local_choices(
            space.training["batch_size"], parent[batch], rules.steps["batch_size"])]),
        CLASS_WEIGHTS: _RefinementAxis(parent[CLASS_WEIGHTS], space.training["class_weights"]),
        RATIO: _RefinementAxis(ratio, [None, *ratio_choices]),
    }
    for name, choices in space.architecture.items():
        key = f"model.arch.{name}"
        local = _local_choices(choices, parent[key], rules.steps[name])
        axes[key] = _RefinementAxis(parent[key], [int(value) for value in local] if name in INTEGER_AXES else local)
    return axes


def _orientation_axis(parent: Setting, space: SearchSpace) -> _RefinementAxis:
    rules = space.refinement
    configured = space.augmentation["orientation"]
    yaw = [float(value) for value in configured if isinstance(value, (float, int)) and value > 0]
    current = "mirror" if parent[f"{AUGMENT}mirror"] else parent[f"{AUGMENT}yaw_deg"]
    options: list[float | str] = []
    if "off" in rules.orientation_modes:
        options.append(0.0)
    if "mirror" in rules.orientation_modes and "mirror" in configured:
        options.append("mirror")
    if "yaw" in rules.orientation_modes and yaw:
        if isinstance(current, (int, float)) and current > 0:
            options.extend(value for value in _local_choices([0.0, *yaw], current, rules.steps["orientation"])
                           if value > 0)
        else:
            mild = [value for value in rules.yaw_from_off if value <= max(yaw)]
            options.extend(mild or [min(yaw)])
    return _RefinementAxis(current, options)


def _augmentation_axes(parent: Setting, space: SearchSpace) -> dict[str, _RefinementAxis]:
    axes = {}
    for name, choices in space.augmentation.items():
        key = f"{AUGMENT}{name}"
        if name == "orientation":
            axes[key] = _orientation_axis(parent, space)
        elif name == "reversal":
            current_mode = next((mode for mode in REVERSAL_MODES if parent.get(f"{AUGMENT}{mode}")), 0)
            axes[key] = _RefinementAxis(current_mode, choices if 0 in choices else [0.0, *choices])
        elif all(isinstance(value, bool) for value in choices):
            axes[key] = _RefinementAxis(parent[key], choices)
        else:
            current = parent[key]
            values = [0.0, *(float(value) for value in choices)]
            local = _local_choices(values, current, space.refinement.steps[name], from_off=True)
            axes[key] = _RefinementAxis(current, [0.0, *[value for value in local if value != 0]])
    return axes


def _vary(
    parent: Setting, axes: dict[str, _RefinementAxis], names: Sequence[str],
    rng: np.random.Generator,
) -> Setting:
    setting = dict(parent)
    for name in names:
        value = axes[name].draw(rng)
        if name.startswith(AUGMENT):
            setting.update(_augment_setting(name.removeprefix(AUGMENT), value))
        else:
            setting[name] = value
    return setting


@dataclass
class SobolSearch:
    config: TuneConfig
    space: SearchSpace
    model: str = "pointnet"

    def __post_init__(self) -> None:
        cfg = self.config
        if cfg.samples < 9 or cfg.sampler_seed < 0 or cfg.finalists < 1:
            raise ValueError("Sobol tuning needs at least 9 samples, a non-negative sampler seed and at least one finalist")
        if min(cfg.refine_top, cfg.refine_per_candidate, cfg.additional_seeds) < 0:
            raise ValueError("Sobol tuning refinement counts and additional seeds must be non-negative")

    def initial(self) -> list[Setting]:
        settings = _controls(self.space, self.model)
        seen = {tuple(sorted(setting.items())) for setting in settings}
        if len(seen) != len(settings):
            raise ValueError(f"the {self.model} phase-one controls must be distinct")
        if len(settings) == self.config.samples:
            return settings
        power = (self.config.samples - 1).bit_length()
        dimensions = 2 + len(self.space.architecture) + len(self.space.training) + len(self.space.augmentation)
        sampler = qmc.Sobol(d=dimensions, seed=self.config.sampler_seed)
        # A discrete projection can map different Sobol coordinates to the same settings.
        for batch in range(4):
            for row in sampler.random_base2(power + max(0, batch - 1)):
                setting = _sample(row, self.space)
                key = tuple(sorted(setting.items()))
                if key not in seen:
                    seen.add(key)
                    settings.append(setting)
                    if len(settings) == self.config.samples:
                        return settings
        raise ValueError(f"could not generate enough distinct {self.model} phase-one configurations")

    def refine(self, ranked: list[Candidate]) -> list[Setting]:
        """Generate a contiguous block of distinct refinements per selected candidate."""
        rng = np.random.default_rng(self.config.sampler_seed)
        seen = {tuple(sorted(candidate.setting.items())) for candidate in ranked}
        settings = []
        count = self.config.refine_per_candidate
        group_counts = ((count + 1) // 2, count // 2)
        for candidate in ranked[:self.config.refine_top]:
            parent = candidate.setting
            groups = (_model_axes(parent, self.space), _augmentation_axes(parent, self.space))
            for i in range(count):
                group, index = i % 2, i // 2
                axes = groups[group]
                names = tuple(axes)
                singles = (group_counts[group] + 1) // 2
                preferred = (names[index % len(names)],) if index < singles else ()
                for attempt in range(128):
                    # Fixed axes or previously sampled one-setting changes can exhaust a probe.
                    changes = (preferred if preferred and attempt < 16 else
                               tuple(rng.choice(names, size=min(2, len(names)), replace=False)))
                    setting = _vary(parent, axes, changes, rng)
                    key = tuple(sorted(setting.items()))
                    if key not in seen:
                        seen.add(key)
                        settings.append(setting)
                        break
                else:
                    kind = "augmentation" if group else "model and training"
                    raise ValueError(f"could not generate enough distinct {self.model} {kind} refinements")
        return settings


PointNetSearch = SobolSearch
