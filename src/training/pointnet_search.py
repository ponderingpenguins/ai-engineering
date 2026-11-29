"""Joint Sobol sampling and local refinement for PointNet."""

import math
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf
from scipy.stats import qmc

from config.models import PointAugmentConfig, PointNetArchitecture
from config.training import TrainingConfig, TuneConfig
from evaluation.records import Candidate, Setting

AUGMENT = "model.augment."
LR = "training.lr"
DECAY = "training.weight_decay"
RATIO = "training.oversample_ratio"
CLASS_WEIGHTS = "training.class_weights"
TRAINING_REFINEMENTS = (
    (), ("batch_size",),
    (), ("class_weights",),
    (), ("oversample_ratio",),
    (), ("class_weights", "oversample_ratio"),
)


@dataclass
class SearchSpace:
    learning_rate: list[float]
    weight_decay: list[float]
    weight_decay_zero_share: float
    architecture: dict[str, list[float]]
    training: dict[str, list[Any]]
    oversampling_off_share: float
    augmentation_off_share: float
    orientation_mirror_share: float
    augmentation: dict[str, list[float | str]]
    balance_control_ratio: float
    mild_augmentation: dict[str, Any]

    @classmethod
    def load(cls, path: Path) -> "SearchSpace":
        try:
            values = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
            if not isinstance(values, dict):
                raise ValueError("expected a YAML mapping")
            return cls(**values)
        except (OSError, ValueError, TypeError) as error:
            raise ValueError(f"Invalid PointNet search space at {path}: {error}") from error

    def __post_init__(self) -> None:
        for bounds in (self.learning_rate, self.weight_decay):
            if len(bounds) != 2 or not 0 < bounds[0] <= bounds[1] < math.inf:
                raise ValueError("log ranges need two positive, ordered bounds")
        shares = (self.weight_decay_zero_share, self.oversampling_off_share,
                  self.augmentation_off_share, self.orientation_mirror_share)
        if any(not 0 <= share <= 1 for share in shares) or sum(shares[-2:]) > 1:
            raise ValueError("sampling shares must lie between 0 and 1 and orientation shares must fit within 1")
        if any(not choices for group in (self.architecture, self.training, self.augmentation)
               for choices in group.values()):
            raise ValueError("search choices must be non-empty lists")


def default_setting() -> Setting:
    training = asdict(TrainingConfig())
    return {
        **{f"model.arch.{name}": value for name, value in asdict(PointNetArchitecture()).items()},
        **{f"{AUGMENT}{name}": value for name, value in asdict(PointAugmentConfig()).items()},
        **{f"training.{name}": training[name]
           for name in ("batch_size", "class_weights", "oversample_ratio", "lr", "weight_decay")},
    }


def _controls(space: SearchSpace) -> list[Setting]:
    default = default_setting()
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


def _log_sample(u: float, low: float, high: float) -> float:
    return math.exp(math.log(low) + u * math.log(high / low))


def _augment_setting(name: str, value: float | str) -> Setting:
    if name == "orientation":
        return {f"{AUGMENT}yaw_deg": 0 if value == "mirror" else value,
                f"{AUGMENT}mirror": value == "mirror"}
    return {f"{AUGMENT}{name}": value}


def _sample(row: np.ndarray, space: SearchSpace) -> Setting:
    lr, decay, *coordinates = row.tolist()
    setting = {
        LR: _log_sample(lr, *space.learning_rate),
        DECAY: 0 if decay < space.weight_decay_zero_share else _log_sample(
            (decay - space.weight_decay_zero_share) / (1 - space.weight_decay_zero_share), *space.weight_decay),
    }
    draws = iter(coordinates)
    for name, values in space.architecture.items():
        setting[f"model.arch.{name}"] = _pick(next(draws), values)
    for name, values in space.training.items():
        u = next(draws)
        if name == "oversample_ratio":
            off = space.oversampling_off_share
            setting[RATIO] = None if u < off else _pick((u - off) / (1 - off), values)
        else:
            setting[f"training.{name}"] = _pick(u, values)
    off = space.augmentation_off_share
    for name, values in space.augmentation.items():
        u = next(draws)
        if name == "orientation":
            yaw = [value for value in values if value not in (0, "mirror")]
            mirror = off + (space.orientation_mirror_share if "mirror" in values else 0)
            if off <= u < mirror:
                value = "mirror"
            else:
                value = 0 if u < off or not yaw else _pick((u - mirror) / (1 - mirror), yaw)
        else:
            active = [value for value in values if value != 0]
            value = 0 if u < off or not active else _pick((u - off) / (1 - off), active)
        setting.update(_augment_setting(name, value))
    return setting


def _neighbors(choices: list[float], current: float) -> list[float]:
    values = sorted(choices)
    index = bisect_left(values, current)
    stop = index + (2 if index < len(values) and values[index] == current else 1)
    return values[max(0, index - 1):stop]


def _refine_model(parent: Setting, rng: np.random.Generator, space: SearchSpace,
                  training_changes: tuple[str, ...]) -> Setting:
    setting = dict(parent)
    for name, bounds in ((LR, space.learning_rate), (DECAY, space.weight_decay)):
        value = parent[name]
        if value:
            low, high = bounds
            value = min(high, max(low, value))
            setting[name] = _log_sample(rng.random(), max(low, value / 3), min(high, value * 3))
    for name, choices in space.architecture.items():
        key = f"model.arch.{name}"
        setting[key] = _pick(rng.random(), _neighbors(choices, parent[key]))
    for name in training_changes:
        key = f"training.{name}"
        choices = space.training[name]
        if name == "batch_size":
            choices = _neighbors(choices, parent[key])
        elif name == "oversample_ratio":
            choices = [None, *choices]
        alternatives = [value for value in choices if value != parent[key]]
        if alternatives:
            setting[key] = _pick(rng.random(), alternatives)
    return setting


def _refine_augment(parent: Setting, rng: np.random.Generator, space: SearchSpace) -> Setting:
    setting = dict(parent)
    for name in rng.choice(tuple(space.augmentation), size=rng.integers(1, 3), replace=False):
        setting.update(_augment_setting(name, _pick(rng.random(), space.augmentation[name])))
    return setting


@dataclass
class PointNetSearch:
    config: TuneConfig
    space: SearchSpace

    def __post_init__(self) -> None:
        cfg = self.config
        if cfg.samples < 9 or cfg.sampler_seed < 0 or cfg.finalists < 1:
            raise ValueError("Sobol tuning needs at least 9 samples, a non-negative sampler seed and at least one finalist")
        if min(cfg.refine_top, cfg.refine_per_candidate, cfg.additional_seeds) < 0:
            raise ValueError("Sobol tuning refinement counts and additional seeds must be non-negative")

    def initial(self) -> list[Setting]:
        controls = _controls(self.space)
        power = (self.config.samples - 1).bit_length()
        dimensions = 2 + len(self.space.architecture) + len(self.space.training) + len(self.space.augmentation)
        sampler = qmc.Sobol(d=dimensions, seed=self.config.sampler_seed)
        points = sampler.random_base2(power)
        return controls + [_sample(row, self.space) for row in points[:self.config.samples - len(controls)]]

    def refine(self, ranked: list[Candidate]) -> list[Setting]:
        rng = np.random.default_rng(self.config.sampler_seed)
        seen = {tuple(sorted(candidate.setting.items())) for candidate in ranked}
        settings = []
        for candidate in ranked[:self.config.refine_top]:
            for i in range(self.config.refine_per_candidate):
                for _ in range(128):
                    if i % 2:
                        setting = _refine_augment(candidate.setting, rng, self.space)
                    else:
                        changes = TRAINING_REFINEMENTS[i // 2 % len(TRAINING_REFINEMENTS)]
                        setting = _refine_model(candidate.setting, rng, self.space, changes)
                    key = tuple(sorted(setting.items()))
                    if key not in seen:
                        seen.add(key)
                        settings.append(setting)
                        break
                else:
                    raise ValueError("could not generate enough distinct PointNet refinements")
        return settings
