"""Fit the focused grid, ablate augmentations, and evaluate on held-out people."""

import argparse
import hashlib
import json
import logging
import math
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from shutil import copyfile
from statistics import mean
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from sklearn.metrics import confusion_matrix

from config.data import WindowConfig
from config.loader import load_run_config
from config.training import RunConfig
from evaluation.metrics import fmt, per_class, scores
from evaluation.records import Setting, Tuning
from evaluation.report import _table
from models.model import BaseModel, pick_device
from training.fitting import fit_fold
from training.pipelines import _CandidateFactory, _PreparedData, _prepare_data
from training.splitting import GroupKFoldSplitter, inner_splits
from training.tuning import best_epoch, best_overall, kept_val_loss, median_epoch, save_tuned, with_setting

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
PRESET = ROOT / "config/search/focused.yaml"
SEEDS = (0, 1, 2)
AUG = "model.augment."
F1 = ("micro_f1", "macro_f1", "weighted_f1")
STAGES = ("model-grid", "ablations", "refinement")
STAGE_FILES = ("checkpoint.pt", "checkpoint.json", "report.md", "validation-loss.png")
EXCLUSIVE = {
    "pointnet": (("yaw_deg", "mirror"),),
    "rnn": (("time_reverse", "doppler_reverse"), ("range_shift_bins", "floor_jitter")),
}
POINT_NOISE = ("jitter", "localization_range_std_m", "localization_angle_std_deg", "snr_jitter_db")
Record = dict[str, Any]
Evaluate = Callable[[list[Setting], Sequence[int], str], list[list[Record]]]
SaveStage = Callable[[str, Record, list[str], list[tuple[str, float]], str], None]


def _read(path: Path) -> Record:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: Record) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        json.dump(data, file, indent=2, allow_nan=False)
        name = file.name
    Path(name).replace(path)


def model_grid(model: str, grid: Record) -> list[Setting]:
    size = "width" if model == "pointnet" else "hidden"
    keys = ("training.lr", "training.weight_decay", "model.arch.dropout", f"model.arch.{size}")
    levels = (grid["learning_rate"], grid["weight_decay"], grid["dropout"], grid["size"])
    settings = [dict(zip(keys, row, strict=True)) for row in product(*levels)]
    if not settings or len({tuple(row.values()) for row in settings}) != len(settings):
        raise ValueError("the focused grid must contain distinct configurations")
    return settings


def paired_comparison(candidate: list[Record], baseline: list[Record], people: Sequence[str]) -> Record:
    keys = set(product(people, SEEDS))
    changed = {(row["person"], row["seed"]): row for row in candidate}
    original = {(row["person"], row["seed"]): row for row in baseline}
    if len(people) != 3 or set(changed) != keys or set(original) != keys or len(candidate) != 9 or len(baseline) != 9:
        raise ValueError("ablation comparison requires exactly three seeds for each of three inner validation people")
    pairs = []
    for person, seed in sorted(keys):
        trial, off = changed[person, seed], original[person, seed]
        f1_delta = {}
        for key in F1:
            trial_f1, baseline_f1 = trial["metrics"][key], off["metrics"][key]
            f1_delta[key] = trial_f1 - baseline_f1 if trial_f1 is not None and baseline_f1 is not None else None
        pairs.append({"person": person, "seed": seed, "fit_id": trial["fit_id"], "baseline_id": off["fit_id"],
                      "loss_delta": trial["val_loss"] - off["val_loss"], "f1_delta": f1_delta})
    deltas = {person: mean(p["loss_delta"] for p in pairs if p["person"] == person) for person in people}
    overall = mean(deltas.values())
    improved = sum(value < 0 for value in deltas.values())
    return {"pairs": pairs, "per_person_loss_delta": deltas, "mean_loss_delta": overall,
            "lower_mean_loss": overall < 0, "people_improved": improved, "passed": overall < 0 and improved >= 2}


def _metrics(y: np.ndarray, predicted: np.ndarray, classes: np.ndarray) -> Record:
    return {"metrics": scores(y, predicted, classes), "per_class": per_class(y, predicted, classes),
            "confusion_matrix": confusion_matrix(y, predicted, labels=classes).tolist()}


@dataclass
class _InnerFits:
    factory: _CandidateFactory
    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    classes: np.ndarray
    splits: list[tuple[np.ndarray, np.ndarray]]

    def __call__(self, job: Record) -> Record:
        fit, val = self.splits[job["split"]]
        try:
            candidate = self.factory(job["setting"])
            result = fit_fold(candidate.model, self.x, self.y, fit, val, training=candidate.training,
                              augment=candidate.augment, seed=job["seed"], val_weight_labels=self.y)
            history = result.history
            loss, epoch = kept_val_loss(history), best_epoch(history)
            if history is None or loss is None or epoch is None or not math.isfinite(loss):
                raise ValueError("fit produced no finite validation loss and best epoch")
            return {**job, "status": "ok", "val_loss": loss, "best_epoch": epoch,
                    "epochs_run": math.ceil(history.train_steps[-1] / history.steps_per_epoch),
                    "optimizer_steps": len(history.train_steps), "stopped_early": history.stopped_early,
                    "seconds": result.seconds, **_metrics(self.y[val], candidate.model.predict(self.x[val]), self.classes)}
        except Exception as error:
            return {**job, "status": "error", "error": f"{type(error).__name__}: {error}"}


_worker: _InnerFits | None = None


def _start_worker(fits: _InnerFits) -> None:
    global _worker
    _worker = fits


def _run_inner(job: Record) -> Record:
    assert _worker is not None
    return _worker(job)


def _completed(path: Path) -> dict[str, Record]:
    completed = {}
    if path.exists():
        with path.open("rb+") as file:
            while line := file.readline():
                if not line.endswith(b"\n"):
                    file.truncate(file.tell() - len(line))
                    break
                row = json.loads(line)
                if row["status"] == "ok":
                    completed[row["fit_id"]] = row
    return completed


def _evaluate(fits: _InnerFits, path: Path, fold: int, pool: ProcessPoolExecutor | None) -> Evaluate:
    cached = _completed(path)

    def evaluate(settings: list[Setting], seeds: Sequence[int], stage: str) -> list[list[Record]]:
        batches, pending = [], {}
        for setting in settings:
            group = []
            for seed, (split, (_, val)) in product(seeds, enumerate(fits.splits)):
                raw = json.dumps([setting, split, seed], sort_keys=True).encode()
                fit_id = hashlib.sha256(raw).hexdigest()[:24]
                group.append(fit_id)
                if fit_id not in cached:
                    pending[fit_id] = {"fit_id": fit_id, "stage": stage, "fold": fold, "seed": seed,
                                       "person": str(fits.groups[val[0]]), "model": fits.factory.cfg.model.name,
                                       "split": split, "setting": setting,
                                       "augmentation": {key.removeprefix(AUG): value for key, value in setting.items()
                                                        if key.startswith(AUG)}}
            batches.append(group)
        if pending:
            logger.info("fold %d %s: %d new fits", fold, stage, len(pending))
            with path.open("a", encoding="utf-8", newline="\n", buffering=1) as log:
                rows = pool.map(_run_inner, pending.values()) if pool else map(fits, pending.values())
                for row in rows:
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    if row["status"] != "ok":
                        raise ValueError(f"fit {row['fit_id']} failed in {stage}: {row['error']}")
                    cached[row["fit_id"]] = row
        return [[cached[fit_id] for fit_id in group] for group in batches]

    return evaluate


def _loss(rows: list[Record]) -> float:
    return mean(row["val_loss"] for row in rows)


def _recipe(setting: Setting, rows: list[Record]) -> Record:
    return {"setting": setting, "mean_val_loss": _loss(rows),
            "epochs": median_epoch([row["best_epoch"] for row in rows])}


def _stage_writer(directory: Path, factory: _CandidateFactory, data: _PreparedData, train: np.ndarray) -> SaveStage:
    checkpoints: dict[str, Path] = {}

    def save_stage(stage: str, recipe: Record, lines: list[str], bars: list[tuple[str, float]], xlabel: str) -> None:
        target = directory / stage
        target.mkdir(exist_ok=True)
        checkpoint, metadata, report, plot = (target / name for name in STAGE_FILES)
        setting = {**recipe["setting"], "training.epochs": recipe["epochs"]}
        key = json.dumps(setting, sort_keys=True)
        if not (checkpoint.is_file() and metadata.is_file()):
            if key in checkpoints:
                previous = checkpoints[key]
                copyfile(previous / checkpoint.name, checkpoint)
                seconds = _read(previous / metadata.name)["seconds"]
            else:
                candidate = factory(setting)
                result = fit_fold(candidate.model, data.x, data.y, train, training=candidate.training,
                                  augment=candidate.augment, seed=SEEDS[0])
                candidate.model.save(checkpoint, data.windowing)
                seconds = result.seconds
            _write(metadata, {"seconds": seconds})
        checkpoints[key] = target
        if not plot.is_file():
            figure = Figure(figsize=(7, max(2.5, 0.35 * len(bars) + 1)), layout="constrained")
            ax = figure.subplots()
            if bars:
                labels, values = zip(*bars)
                ax.barh(labels, values)
                ax.invert_yaxis()
            ax.set_xlabel(xlabel)
            temporary = plot.with_suffix(".tmp")
            figure.savefig(temporary, format="png", dpi=150)
            temporary.replace(plot)
        if not report.is_file():
            selected = _table(["Setting", "Checkpoint value"], [[k, str(v)] for k, v in setting.items()])
            temporary = report.with_suffix(".tmp")
            temporary.write_text("\n".join([
                f"# {stage.replace('-', ' ').title()}", "", *lines, "",
                f"![Validation loss]({plot.name})", "", f"## [Checkpoint]({checkpoint.name})", "",
                f"The selected recipe's mean inner validation loss was {fmt(recipe['mean_val_loss'])}.", "",
                *selected,
            ]), encoding="utf-8")
            temporary.replace(report)

    return save_stage


def _selection(grid: list[Setting], augmentations: Record, model: str, people: list[str],
               evaluate: Evaluate, save_stage: SaveStage) -> Record:
    screening = evaluate(grid, SEEDS[:1], "grid")
    ranked = sorted(((setting, _loss(rows)) for setting, rows in zip(grid, screening, strict=True)),
                    key=lambda pair: pair[1])
    configs = [setting for setting, _ in ranked[:4]]
    confirmed = evaluate(configs, SEEDS, "confirm")
    baseline, base_fits = min(zip(configs, confirmed), key=lambda pair: _loss(pair[1]))
    off = _recipe(baseline, base_fits)
    keys = [key for key in baseline if not key.startswith(AUG)]
    confirmations = [(f"Grid rank {rank}", _loss(rows)) for rank, rows in enumerate(confirmed, 1)]
    save_stage("model-grid", off, [
        "## Finalists across three seeds", "",
        *_table(["Finalist", "Mean validation loss"], [[name, fmt(loss)] for name, loss in confirmations]), "",
        "## Full grid at seed 0", "",
        *_table(["Rank", *(key.rsplit(".", 1)[-1] for key in keys), "Mean validation loss"],
                [[str(rank), *(str(setting[key]) for key in keys), fmt(loss)]
                 for rank, (setting, loss) in enumerate(ranked, 1)]),
    ], confirmations, "Mean inner validation loss")
    names = list(augmentations)
    singles = [{**baseline, AUG + name: augmentations[name]["nominal"]} for name in names]
    ablations = {}
    for name, rows in zip(names, evaluate(singles, SEEDS, "ablation"), strict=True):
        ablations[name] = {**augmentations[name], **paired_comparison(rows, base_fits, people)}
        logger.info("ablation %s=%s %s: pass=%s, mean loss delta=%+.4f, people improved=%d/3",
                    name, ablations[name]["nominal"], ablations[name]["unit"], ablations[name]["passed"],
                    ablations[name]["mean_loss_delta"], ablations[name]["people_improved"])

    passing = sorted((name for name in names if ablations[name]["passed"]),
                     key=lambda name: ablations[name]["mean_loss_delta"])
    excluded = {}
    for group in EXCLUSIVE[model]:
        supported = [name for name in passing if name in group]
        for name in supported[1:]:
            passing.remove(name)
            excluded[name] = f"{supported[0]} had lower or equal single-augmentation loss"
    noise = [name for name in passing if model == "pointnet" and name in POINT_NOISE]
    passing = [name for name in passing if name not in noise[1:]]
    nominal = {**baseline, **{AUG + name: augmentations[name]["nominal"] for name in passing}}
    nominal_fits = evaluate([nominal], SEEDS, "nominal")[0]
    overlap = {}
    for name in noise[1:]:
        setting = {**nominal, AUG + name: augmentations[name]["nominal"]}
        rows = evaluate([setting], SEEDS, "overlap")[0]
        overlap[name] = paired_comparison(rows, nominal_fits, people)
        if overlap[name]["passed"]:
            passing.append(name)
            nominal, nominal_fits = setting, rows
        else:
            excluded[name] = "did not pass the incremental comparison against the current recipe"

    nominal_recipe = _recipe(nominal, nominal_fits)
    save_stage("ablations", nominal_recipe, [
        "Negative loss changes favor the augmentation over augmentation off.", "",
        *_table(["Augmentation", "Nominal strength", "Mean loss change", *people, "Pass"],
                [[name, f"{row['nominal']} {row['unit']}", f"{row['mean_loss_delta']:+.4f}",
                  *(f"{row['per_person_loss_delta'][person]:+.4f}" for person in people),
                  "Yes" if row["passed"] else "No"] for name, row in ablations.items()]), "",
        *(f"- {name}: {reason}." for name, reason in excluded.items()),
    ], [(name, row["mean_loss_delta"]) for name, row in ablations.items()], "Mean loss change vs augmentation off")

    tuned, tuned_fits = nominal, nominal_fits
    strength_checks = {}
    for name in passing:
        key = AUG + name
        values = [value for value in augmentations[name].get("strengths", []) if value != tuned[key]]
        if not values:
            continue
        alternatives = [{**tuned, key: value} for value in values]
        trials = evaluate(alternatives, SEEDS, "strength")
        strength_checks[name] = [{"value": setting[key], "unit": augmentations[name]["unit"],
                                  **paired_comparison(result, tuned_fits, people)}
                                 for setting, result in zip(alternatives, trials, strict=True)]
        tuned, tuned_fits = min([(tuned, tuned_fits), *zip(alternatives, trials)], key=lambda pair: _loss(pair[1]))

    recipes = {"off": off, "nominal": nominal_recipe, "tuned": _recipe(tuned, tuned_fits)}
    winner = min(recipes, key=lambda recipe: recipes[recipe]["mean_val_loss"])
    comparison = [(name, recipe["mean_val_loss"]) for name, recipe in recipes.items()]
    strengths = [[name, f"{row['value']} {row['unit']}", f"{row['mean_loss_delta']:+.4f}"]
                 for name, checks in strength_checks.items() for row in checks]
    strength_lines = (_table(["Augmentation", "Strength", "Mean loss change vs current recipe"], strengths)
                      if strengths else ["Zero numeric strength trials in this fold."])
    save_stage("refinement", recipes[winner], [
        f"Selected recipe: **{winner}**.", "",
        *_table(["Recipe", "Mean validation loss"], [[name, fmt(loss)] for name, loss in comparison]),
        "## Strengths evaluated", "", *strength_lines,
    ], comparison, "Mean inner validation loss")
    return {"winner": winner, "ablations": ablations, "excluded": excluded,
            "overlap": overlap, "strength_checks": strength_checks, "recipes": recipes}


def _run_fold(cfg: RunConfig, data: _PreparedData, train: np.ndarray, test: np.ndarray,
              number: int, out: Path, grid: list[Setting], augmentations: Record, workers: int,
              window_ids: list[tuple[str, int]]) -> None:
    directory = out / f"fold-{number:02d}"
    directory.mkdir(exist_ok=True)
    result_path = directory / "evaluation.json"
    selection_path = directory / "selection.json"
    classes = np.array(["lying", "not_lying"])
    if selection_path.is_file() and all((directory / stage / name).is_file() for stage in STAGES for name in STAGE_FILES):
        selection = _read(selection_path)
    else:
        train_groups = data.groups[train]
        people = sorted(set(train_groups.tolist()))
        factory = _CandidateFactory(cfg)
        splits = inner_splits(np.arange(len(train)), train_groups)
        fits = _InnerFits(factory, data.x[train], data.y[train], train_groups, classes, splits)
        if any(len(np.unique(fits.y[fit])) != len(classes) for fit, _ in splits):
            raise ValueError("each inner training split must contain both classes")
        pool = None
        if workers > 1:
            pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                       initializer=_start_worker, initargs=(fits,))
        try:
            evaluate = _evaluate(fits, directory / "fits.jsonl", number, pool)
            selection = _selection(grid, augmentations, cfg.model.name, people, evaluate,
                                   _stage_writer(directory, factory, data, train))
        finally:
            if pool:
                pool.shutdown(cancel_futures=True)
        _write(selection_path, selection)

    if result_path.is_file():
        return
    results: dict[str, Record] = {}
    for name, recipe, stage in (("off", "off", "model-grid"), ("selected", selection["winner"], "refinement")):
        if recipe == "off" and name == "selected":
            results[name] = {**results["off"], "checkpoint": f"{stage}/checkpoint.pt"}
            continue
        spec = selection["recipes"][recipe]
        checkpoint = f"{stage}/checkpoint.pt"
        model, _ = BaseModel.load(directory / checkpoint)
        predicted = model.predict(data.x[test])
        seconds = _read(directory / stage / "checkpoint.json")["seconds"]
        results[name] = {"predictions": predicted.tolist(), "seconds": seconds, "checkpoint": checkpoint,
                         "mean_inner_val_loss": spec["mean_val_loss"],
                         **_metrics(data.y[test], predicted, classes)}
    _write(result_path, {"person": str(data.groups[test[0]]), "labels": data.y[test].tolist(),
                         "window_ids": [window_ids[index] for index in test],
                         "selected_recipe": selection["winner"], **results})


def summarize(out: Path) -> None:
    run = _read(out / "run.json")
    paths = sorted(out.glob("fold-*/evaluation.json"))
    if len(paths) != len(run["people"]):
        raise ValueError(f"Only {len(paths)} of {len(run['people'])} outer folds are complete")
    folds = [_read(path) for path in paths]
    if sorted(row["person"] for row in folds) != run["people"]:
        raise ValueError("Saved evaluations must cover each held-out person exactly once")
    selections = [_read(path.with_name("selection.json")) for path in paths]
    model_spec = run["preset"]["models"][run["model"]]
    fixed = {f"training.{key}": value for key, value in run["preset"]["training"].items() if key != "epochs"}
    fixed.update({f"model.arch.{key}": value for key, value in model_spec["fixed"].items()})
    tunings = []
    for selection in selections:
        recipe = selection["recipes"][selection["winner"]]
        tunings.append(Tuning({**fixed, **recipe["setting"]}, recipe["epochs"], recipe["mean_val_loss"]))
    best = best_overall(tunings)

    true = np.array([label for fold in folds for label in fold["labels"]])
    pooled = {name: _metrics(true, np.array([p for fold in folds for p in fold[name]["predictions"]]),
                             np.array(["lying", "not_lying"])) for name in ("off", "selected")}
    for name in pooled:
        pooled[name]["mean_inner_val_loss"] = mean(fold[name]["mean_inner_val_loss"] for fold in folds)
    _write(out / "results.json", {"model": run["model"], "cohort_sha256": run["cohort_sha256"],
                                  "folds": folds, "pooled": pooled})
    lines = [f"# Focused tuning for {run['model']}", "",
             "| Person | Recipe | Inner val loss off → selected | Micro F1 off → selected | Macro F1 off → selected | Weighted F1 off → selected |",
             "|---|---|---|---|---|---|"]
    for row in [*folds, {"person": "Pooled", "selected_recipe": "Per-fold choices", **pooled}]:
        metrics = [f"{fmt(row['off']['metrics'][key])} → {fmt(row['selected']['metrics'][key])}" for key in F1]
        loss = f"{fmt(row['off']['mean_inner_val_loss'])} → {fmt(row['selected']['mean_inner_val_loss'])}"
        lines.append("| " + " | ".join([row["person"], row["selected_recipe"], loss, *metrics]) + " |")
    lines += ["", "## Inner ablation outcomes", "",
              "Loss changes are relative to augmentation off. Negative values favor the augmentation.", "",
              "| Outer holdout | Augmentation | Nominal value | Mean loss change | Inner people improved | Pass |",
              "|---|---|---|---|---|---|"]
    for selection, fold in zip(selections, folds, strict=True):
        for name, row in selection["ablations"].items():
            lines.append(f"| {fold['person']} | {name} | {row['nominal']} {row['unit']} | "
                         f"{row['mean_loss_delta']:+.3f} | {row['people_improved']}/3 | "
                         f"{'Yes' if row['passed'] else 'No'} |")
    lines += ["", "## Stage reports", ""]
    for path, fold in zip(paths, folds, strict=True):
        links = [f"[{stage}]({path.parent.name}/{stage}/report.md)"
                 for stage in STAGES if (path.parent / stage / "report.md").is_file()]
        if links:
            lines.append(f"- {fold['person']}: " + ", ".join(links))
    lines += ["", "Each fold's `selection.json` records the paired ablation decisions and selected settings. "
              "The matching `fits.jsonl` records augmentation values, validation loss, per-class scores, and confusion matrices.",
              "", "## Final training", "",
              f"The recipe in [tuned.yaml](tuned.yaml) won {best.wins} of {best.of_folds} outer folds by inner "
              f"validation loss. Train it on all participants for {best.epochs} epochs.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    tuned_path = out / "tuned.yaml"
    temporary = tuned_path.with_suffix(".yaml.tmp")
    save_tuned(temporary, best, run["model"], WindowConfig(**run["windowing"]).signature())
    temporary.replace(tuned_path)


def run(model: str, baked: Path, out: Path, preset: Path = PRESET, fold: int | None = None, workers: int = 1) -> None:
    if workers < 1 or (workers > 1 and pick_device().type != "cpu"):
        raise ValueError("workers must be positive and parallel fits require CPU execution")
    spec = OmegaConf.to_container(OmegaConf.load(preset), resolve=True)
    if not isinstance(spec, dict):
        raise ValueError("the focused preset must be a YAML mapping")
    cfg = load_run_config(ROOT, [f"model={model}"])
    cfg.paths.baked_dir = str(baked.resolve())
    off = {AUG + name: False if isinstance(value, bool) else 0.0
           for name, value in asdict(cfg.model.augment).items()}
    model_spec = spec["models"][model]
    cfg = with_setting(cfg, {**off, **{f"training.{key}": value for key, value in spec["training"].items()},
                             **{f"model.arch.{key}": value for key, value in model_spec["fixed"].items()}})
    grid = [{**setting, **off} for setting in model_grid(model, spec["grid"])]
    augmentations = model_spec["augmentations"]
    for name, rule in augmentations.items():
        for value in [rule["nominal"], *rule.get("strengths", [])]:
            with_setting(cfg, {AUG + name: value})
    window_ids: list[tuple[str, int]] = []
    data = _prepare_data(cfg, ROOT, window_ids=window_ids)
    people = sorted(set(data.groups.tolist()))
    if len(people) != 4 or set(data.y.tolist()) != {"lying", "not_lying"}:
        raise ValueError("the focused study requires four participants and both binary labels")
    splits = GroupKFoldSplitter(seed=cfg.seed).split(data.y, data.groups)
    if fold is not None and not 1 <= fold <= len(splits):
        raise ValueError("fold must be between 1 and 4")
    cohort = json.dumps(sorted(zip(window_ids, data.y.tolist(), data.groups.tolist(), strict=True))).encode()
    digest = hashlib.sha256(np.ascontiguousarray(data.x).view(np.uint8))
    digest.update(json.dumps(window_ids).encode())
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run.json"
    metadata = {"format": 1, "model": model, "people": people, "data_sha256": digest.hexdigest(), "preset": spec,
                "cohort_sha256": hashlib.sha256(cohort).hexdigest(),
                "windowing": asdict(cfg.windowing), "split_seed": cfg.seed, "seeds": list(SEEDS)}
    if manifest.exists():
        if _read(manifest) != metadata:
            raise ValueError("the output directory belongs to a different focused run")
    else:
        _write(manifest, metadata)
    for number, (train, test) in enumerate(splits, start=1):
        if fold is None or number == fold:
            _run_fold(cfg, data, train, test, number, out, grid, augmentations, workers, window_ids)
    if fold is None:
        summarize(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("run")
    start.add_argument("--model", choices=("pointnet", "rnn"), required=True)
    start.add_argument("--baked-dir", type=Path, required=True)
    start.add_argument("--out-dir", type=Path, required=True)
    start.add_argument("--preset", type=Path, default=PRESET)
    start.add_argument("--fold", type=int)
    start.add_argument("--workers", type=int, default=1)
    commands.add_parser("summarize").add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "summarize":
            summarize(args.out_dir)
        else:
            run(args.model, args.baked_dir, args.out_dir, args.preset, args.fold, args.workers)
    except (OSError, ValueError, KeyError, TypeError, OmegaConfBaseException) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
