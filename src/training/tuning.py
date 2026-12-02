"""Choose hyperparameters using inner leave-one-person-out validation.

Compare candidates by validation loss with class weights pooled over training people.
Choose refit epochs from the median best epoch and save the final choice in tuned.yaml.
"""

import json
import logging
import math
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any, cast

import numpy as np
from omegaconf import OmegaConf

from config.loader import check_run_config
from config.training import RunConfig
from data.resample import RandomOversampler
from evaluation.metrics import macro_f1
from evaluation.records import BestSetting, Candidate, InnerFold, Setting, Tuning
from models.model import BaseModel
from training.fitting import FitConfig, History, fit_fold
from training.pointnet_search import PointNetSearch
from training.splitting import inner_splits

logger = logging.getLogger(__name__)
FitJob = tuple[Setting, int]


def hyperparameter_names(cfg: RunConfig) -> list[str]:
    """List tunable config paths that leave data selection and splits unchanged.

    Raises:
        ValueError: If the selected model is the majority-class baseline.
    """
    if cfg.model.name == "baseline":
        raise ValueError("tuning is only defined for trainable models, not baseline")
    names = [f"model.{section}.{f.name}" for section in ("arch", "augment")
             for f in fields(getattr(cfg.model, section))]
    names += [f"training.{f.name}" for f in fields(cfg.training)
              if f.name != "validation"]
    return names


def with_setting(cfg: RunConfig, setting: Setting) -> RunConfig:
    """Return a validated config copy with one candidate's dotted overrides applied."""
    validate_grid([setting], hyperparameter_names(cfg))
    override = OmegaConf.create({})
    for key, value in setting.items():
        OmegaConf.update(override, key, value)
    merged = OmegaConf.merge(OmegaConf.structured(cfg), override)
    candidate = cast(RunConfig, OmegaConf.to_object(merged))
    check_run_config(candidate)
    return candidate


def validate_grid(grid: Sequence[Setting], allowed: Sequence[str]) -> None:
    """Check candidate keys against the allowed hyperparameters and reject duplicates.

    Raises:
        ValueError: If a key is unsupported or a setting appears more than once.
    """
    for setting in grid:
        unknown = sorted(set(setting) - set(allowed))
        if unknown:
            raise ValueError(f"unknown hyperparameter {unknown} in {setting}, choose from {sorted(allowed)}")
    if len({tuple(sorted(s.items())) for s in grid}) != len(grid):
        raise ValueError("the tuning grid has the same setting twice")


def best_epoch(history: History | None) -> int | None:
    """Return the one-based epoch containing the selected training step.

    Fall back to the last trained step. Return None if no training step exists.
    """
    if history is None:
        return None
    step = history.best_step or (history.train_steps[-1] if history.train_steps else None)
    return None if step is None else math.ceil(step / history.steps_per_epoch)


def kept_val_loss(history: History | None) -> float | None:
    """Return loss at the selected step, or the minimum recorded loss; None if unavailable."""
    if history is None or not history.val_loss:
        return None
    if history.best_step in history.val_steps:
        return history.val_loss[history.val_steps.index(history.best_step)]
    return min(history.val_loss)


def median_epoch(epochs: Sequence[int]) -> int:
    """Return the median epoch count, rounded up and bounded below by one."""
    return max(1, math.ceil(float(np.median(epochs))))


def _fit_config(candidate: FitConfig | BaseModel) -> FitConfig:
    return candidate if isinstance(candidate, FitConfig) else FitConfig(candidate)


@dataclass
class _CandidateEvaluator:
    make_candidate: Callable[[Setting], FitConfig | BaseModel]
    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    classes: np.ndarray
    inner: list[tuple[np.ndarray, np.ndarray]]
    resampler: RandomOversampler | None

    def __call__(self, job: FitJob) -> Candidate:
        setting, seed_offset = job
        true, pred, folds, epochs = [], [], [], []
        for fit_idx, val_idx in self.inner:
            candidate = _fit_config(self.make_candidate(setting))
            model = candidate.model
            seed = candidate.seed + seed_offset
            history = fit_fold(model, self.x, self.y, fit_idx, val_idx, training=candidate.training,
                               augment=candidate.augment, seed=seed, resampler=self.resampler,
                               val_weight_labels=self.y).history
            predicted = model.predict(self.x[val_idx])
            y_val = self.y[val_idx]
            epoch, loss = best_epoch(history), kept_val_loss(history)
            if loss is None:
                raise ValueError("the model reports no validation loss, so settings cannot be compared")
            folds.append(InnerFold(str(self.groups[val_idx][0]), epoch, loss, macro_f1(y_val, predicted, self.classes), seed))
            true.append(y_val)
            pred.append(predicted)
            if epoch is not None:
                epochs.append(epoch)
        if not epochs:
            raise ValueError("the model reports no best epoch, so no epoch count can be chosen")
        predictions = np.concatenate(pred)
        return Candidate(setting, float(np.mean([fold.val_loss for fold in folds])), median_epoch(epochs),
                         folds, macro_f1(np.concatenate(true), predictions, self.classes),
                         dict(Counter(predictions.tolist())))


_worker_evaluator: _CandidateEvaluator | None = None


def _init_worker(evaluator: _CandidateEvaluator) -> None:
    global _worker_evaluator
    _worker_evaluator = evaluator


def _evaluate_in_worker(job: FitJob) -> Candidate:
    assert _worker_evaluator is not None
    return _worker_evaluator(job)


@dataclass
class Tuner:
    """Compare settings on inner person-wise folds and build the chosen refit model."""

    make_candidate: Callable[[Setting], FitConfig | BaseModel]  # Fresh model and fitting settings.
    grid: list[Setting]
    resampler: RandomOversampler | None = None  # Repeat inner training windows only.
    search: PointNetSearch | None = None
    workers: int = 1

    def __post_init__(self) -> None:
        """Reject an empty candidate grid before starting any training."""
        if not self.grid:
            raise ValueError("the tuning grid is empty")

    def tune(self, x: np.ndarray, y: np.ndarray, groups: np.ndarray, train: np.ndarray,
             classes: np.ndarray, *, refinement_path: Path | None = None) -> Tuning:
        """Choose settings using only people in the outer training fold.

        Args:
            x: Model inputs for the full dataset.
            y: String window labels for the full dataset.
            groups: Person names aligned with x and y.
            train: Outer training indices, excluding every outer test person.
            classes: Fixed label set used for informational validation macro F1.
            refinement_path: Optional file for the refinement candidates before they are fitted.

        Returns:
            The setting with the lowest mean inner validation loss, its median best
            epoch count and all candidate results.

        Raises:
            ValueError: If inner splits need more people, a candidate has no validation
                loss, or no usable epoch count is recorded.
        """
        train_groups = groups[train]
        inner = inner_splits(np.arange(len(train)), train_groups)
        evaluator = _CandidateEvaluator(self.make_candidate, x[train], y[train], train_groups, classes, inner, self.resampler)
        if self.workers == 1:
            return self._search(partial(map, evaluator), refinement_path)
        pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=get_context("spawn"),
                                   initializer=_init_worker, initargs=(evaluator,))
        try:
            return self._search(partial(pool.map, _evaluate_in_worker), refinement_path)
        finally:
            pool.shutdown(cancel_futures=True)

    def _search(self, evaluate: Callable[[Iterable[FitJob]], Iterable[Candidate]],
                refinement_path: Path | None = None) -> Tuning:
        candidates = []
        for number, result in enumerate(evaluate((setting, 0) for setting in self.grid), start=1):
            candidates.append(result)
            logger.info("tune %d/%d %s: val loss %.4f (macro_f1 %s)", number, len(self.grid), result.setting,
                        result.score, result.macro_f1)

        finalists = candidates
        if self.search is not None:
            default = candidates[0]
            phase_one = sorted(enumerate(candidates, start=1), key=lambda trial: trial[1].score)
            refinements = self.search.refine([candidate for _, candidate in phase_one])
            if refinement_path is not None:
                _save_refinements(refinement_path, self.search, phase_one, refinements)
            logger.info("tune: evaluating %d refinements", len(refinements))
            candidates.extend(evaluate((setting, 0) for setting in refinements))
            ranked = sorted((c for c in candidates if c is not default), key=lambda c: c.score)
            finalists = [*ranked[:self.search.config.finalists - 1], default]
            additional = self.search.config.additional_seeds
            logger.info("tune: confirming %d finalists on %d additional seeds", len(finalists), additional)
            if additional:
                jobs = ((finalist.setting, offset) for finalist in finalists for offset in range(1, additional + 1))
                confirmed = iter(evaluate(jobs))
                for finalist in finalists:
                    repeats = [next(confirmed) for _ in range(additional)]
                    f1s = [c.macro_f1 for c in [finalist, *repeats] if c.macro_f1 is not None]
                    counts = Counter(finalist.predicted_classes)
                    for repeat in repeats:
                        finalist.folds.extend(repeat.folds)
                        counts.update(repeat.predicted_classes)
                    finalist.score = float(np.mean([fold.val_loss for fold in finalist.folds]))
                    finalist.epochs = median_epoch([fold.best_epoch for fold in finalist.folds if fold.best_epoch is not None])
                    finalist.macro_f1 = float(np.mean(f1s)) if f1s else None
                    finalist.predicted_classes = dict(counts)

        best = min(finalists, key=lambda c: c.score)
        logger.info("tune: best setting %s, %d epochs", best.setting, best.epochs)
        return Tuning(best.setting, best.epochs, best.score, candidates)

    def build(self, tuning: Tuning) -> FitConfig:
        """Build a fresh candidate with the winning overrides and selected epoch count."""
        return _fit_config(self.make_candidate({**tuning.setting, "training.epochs": tuning.epochs}))


def _save_refinements(path: Path, search: PointNetSearch, phase_one: list[tuple[int, Candidate]],
                      settings: list[Setting]) -> None:
    """Save the candidate settings and their one-based phase-one trial IDs atomically."""
    count = search.config.refine_per_candidate
    parents = []
    for index, (trial, candidate) in enumerate(phase_one[:search.config.refine_top]):
        block = settings[index * count:(index + 1) * count]
        parents.append({
            "phase_one_trial": trial,
            "phase_one_score": candidate.score,
            "setting": candidate.setting,
            "variants": [
                {"setting": setting,
                 "changed_fields": sorted(key for key in setting if setting[key] != candidate.setting[key])}
                for setting in block
            ],
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"sampler_seed": search.config.sampler_seed, "parents": parents}, indent=2),
                         encoding="utf-8")
    temporary.replace(path)


def best_overall(tunings: Sequence[Tuning]) -> BestSetting:
    """Choose the final setting by its number of outer-fold wins.

    Break ties using the mean validation loss of the wins. Use the median epoch
    count of those wins, rounded up. tunings must contain at least one result.
    """
    wins: dict[str, list[Tuning]] = {}
    for tuning in tunings:
        wins.setdefault(json.dumps(tuning.setting, sort_keys=True), []).append(tuning)
    key = min(wins, key=lambda k: (-len(wins[k]), float(np.mean([t.score for t in wins[k]]))))
    won = wins[key]
    return BestSetting(won[0].setting, median_epoch([t.epochs for t in won]), len(won), len(tunings),
                       float(np.mean([t.score for t in won])))


def save_tuned(path: Path, best: BestSetting, model: str, windowing: dict[str, Any]) -> None:
    """Save the winning setting, epoch count, model name and window signature as YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create({"model": model, "windowing": dict(windowing), **asdict(best)}), path)


def apply_tuned(cfg: RunConfig, tuned: dict[str, Any]) -> RunConfig:
    """Return a config copy with the saved winner and epoch count applied.

    Raises:
        ValueError: If model or window settings differ, or the saved overrides
            include unsupported hyperparameters or invalid values.
    """
    saved = tuned.get("windowing", tuned.get("window_spec"))
    if tuned.get("model") != cfg.model.name or saved != cfg.windowing.signature():
        raise ValueError("the tuned model or windowing settings differ from this run; tune again")
    return with_setting(cfg, {**tuned["setting"], "training.epochs": tuned["epochs"]})



def load_tuned(path: Path) -> dict[str, Any]:
    """Load a YAML file written by save_tuned.

    Raises:
        FileNotFoundError: If the file is missing; the message explains how to tune.
    """
    if not path.is_file():
        raise FileNotFoundError(f"no tuned config at {path}; run tuning first (python main.py tune 'tune.grid=[...]')")
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)  # type: ignore[return-value]
