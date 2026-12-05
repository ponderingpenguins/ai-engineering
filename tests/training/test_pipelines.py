import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from datasets import Dataset

from data.preprocess import CONFIG_4
from config.models import ModelConfig
from config.training import RunConfig
from config.data import WindowConfig
from config.loader import check_run_config
from training.pipelines import run_cv, run_train_final, run_tune, tuned_model_config
from evaluation.records import BestSetting
from training.tuning import save_tuned

PERIOD = 0.2


def tiny_dataset(path: Path, people=("Bob", "Dave", "Frank", "Ian"), frames=48,
                 pointcloud=False, heatmap=False) -> None:
    """One recording per person with a short lying run, saved like the baked dataset."""
    rows: dict[str, list] = {k: [] for k in ("recording", "person", "frame_idx", "timestamp", "label_pose", "lying_annotation",
                                              "heatmap_ok", "num_range_bins", "num_doppler_bins", "cfg_file")}
    start = datetime(2026, 1, 1)
    if pointcloud:
        rows["pointcloud"] = []
    if heatmap:
        rows["heatmap"] = []
        standing_heatmap = [[0.0] * 16 for _ in range(256)]
        lying_heatmap = [[1.0] * 16 for _ in range(256)]
    for person in people:
        for i in range(frames):
            rows["recording"].append(f"rec_{person}")
            rows["person"].append(person)
            rows["frame_idx"].append(i)
            rows["timestamp"].append(start + timedelta(seconds=PERIOD * i))
            lying = 20 <= i < 22
            rows["label_pose"].append("lying_left" if lying else "standing")
            rows["lying_annotation"].append("lying" if lying else "not_lying")
            rows["heatmap_ok"].append(True)
            rows["num_range_bins"].append(256)
            rows["num_doppler_bins"].append(16)
            rows["cfg_file"].append(CONFIG_4)
            if pointcloud:
                rows["pointcloud"].append([[0.1, 2.0, 0.2 if lying else 1.2, 0.0, 20.0, 40.0, 255.0]])
            if heatmap:
                rows["heatmap"].append(lying_heatmap if lying else standing_heatmap)
    Dataset.from_dict(rows).save_to_disk(str(path))


def make_cfg(tmp_path: Path, **eval_overrides) -> RunConfig:
    cfg = RunConfig()
    cfg.paths.raw_root = "unused"
    cfg.paths.baked_dir = str(tmp_path / "baked")
    cfg.model.name = "baseline"
    cfg.out_dir = str(tmp_path / "results")
    for key, value in eval_overrides.items():
        setattr(cfg.cv, key, value)
    return cfg


# ---- check_run_config ----------------------------------------------------------------------------------

def test_the_default_config_is_valid():
    check_run_config(RunConfig())


def test_unknown_model_is_refused():
    cfg = RunConfig()
    cfg.model.name = "nope"
    with pytest.raises(ValueError, match="model must be one of"):
        check_run_config(cfg)


def test_geometric_augmentation_needs_config_4_when_its_modality_is_selected():
    cfg = RunConfig()
    cfg.model = ModelConfig(name="pointnet")
    cfg.model.augment.shift_m = 0.3
    check_run_config(cfg)
    cfg.selection.sensor_config = None
    with pytest.raises(ValueError, match="Config_4"):
        check_run_config(cfg)


def test_label_dependent_augmentations_need_matching_window_labels():
    cfg = RunConfig()
    cfg.model.augment.time_reverse = True
    cfg.windowing.label_rule = "last"
    with pytest.raises(ValueError, match="any_lying"):
        check_run_config(cfg)
    cfg = RunConfig()
    cfg.model = ModelConfig(name="pointnet")
    cfg.model.augment.mirror = True
    cfg.windowing.collapse_lying = False
    with pytest.raises(ValueError, match="collapse_lying"):
        check_run_config(cfg)


# ---- tuned_model_config ----------------------------------------------------------------------------

WINDOWING = RunConfig().windowing.signature()
BEST = BestSetting({"model.arch.hidden": 16}, 3, 1, 1, 0.5)


def test_tuned_config_needs_a_tuned_file_and_no_grid(tmp_path):
    cfg = RunConfig()
    cfg.tune.best_path = "tuned.yaml"
    with pytest.raises(ValueError, match="run tuning first"):
        tuned_model_config(cfg, tmp_path)


def test_tuned_config_applies_the_saved_setting_and_checks_windowing(tmp_path):
    cfg = RunConfig()
    cfg.tune.best_path = "tuned.yaml"
    save_tuned(tmp_path / "tuned.yaml", BEST, "rnn", WINDOWING)
    model_cfg, tuned = tuned_model_config(cfg, tmp_path)
    assert model_cfg.model.arch.hidden == 16 and model_cfg.training.epochs == 3 and tuned["wins"] == 1
    cfg.windowing.window_len = 8
    with pytest.raises(ValueError, match="tune again"):
        tuned_model_config(cfg, tmp_path)


def test_the_baseline_has_no_tuned_setting(tmp_path):
    cfg = RunConfig()
    cfg.model.name = "baseline"
    # final mode is selected by the command
    with pytest.raises(ValueError, match="only defined for"):
        tuned_model_config(cfg, tmp_path)


# ---- run -------------------------------------------------------------------------------------------

def test_run_cross_validates_and_writes_the_results(tmp_path):
    tiny_dataset(tmp_path / "baked")
    results = run_cv(make_cfg(tmp_path), tmp_path)
    assert len(results.folds) == 4 and results.pooled.n > 0
    out = next((tmp_path / "results").iterdir())
    config = json.loads((out / "results.json").read_text())["config"]
    assert config["input_type"] == "none"
    assert config["window_coverage"]["frames_total"] == config["window_coverage"]["frames_kept"] == 192
    assert config["window_coverage"]["windows_kept"] == results.pooled.n
    assert config["window_coverage"]["windows_gap_skipped"] == 0
    assert (out / "report.md").is_file()


def test_run_reports_a_missing_dataset(tmp_path):
    with pytest.raises(ValueError, match="No baked dataset"):
        run_cv(make_cfg(tmp_path), tmp_path)


def test_run_reports_too_many_folds(tmp_path):
    tiny_dataset(tmp_path / "baked")
    with pytest.raises(ValueError):
        run_cv(make_cfg(tmp_path, folds=9), tmp_path)


def test_run_limits_the_windows_per_person(tmp_path):
    tiny_dataset(tmp_path / "baked")
    results = run_cv(make_cfg(tmp_path, max_windows_per_person=3), tmp_path)
    assert results.pooled.n == 4 * 3
    assert results.config["window_coverage"]["windows_kept"] == 4 * 3


def test_run_leaves_out_the_excluded_recordings(tmp_path):
    tiny_dataset(tmp_path / "baked")
    cfg = make_cfg(tmp_path)
    cfg.selection.exclude_recordings = ["rec_Bob"]
    results = run_cv(cfg, tmp_path)
    assert len(results.folds) == 3  # one fold per remaining person
    assert all("Bob" not in fold.test_groups for fold in results.folds)


def test_the_report_names_the_target_and_the_recordings_it_used(tmp_path, caplog):
    tiny_dataset(tmp_path / "baked")
    ds = Dataset.load_from_disk(str(tmp_path / "baked"))
    # a second target in which only three of the four recordings are labelled, like a partly reviewed track
    labels = [None if rec == "rec_Ian" else "not_lying" for rec in ds["recording"]]
    ds.remove_columns("lying_annotation").add_column("lying_annotation", labels).save_to_disk(str(tmp_path / "with_annotation"))
    cfg = make_cfg(tmp_path)
    cfg.paths.baked_dir = str(tmp_path / "with_annotation")
    cfg.windowing.target = "lying_annotation"
    with caplog.at_level("WARNING"):
        results = run_cv(cfg, tmp_path)
    assert results.config["recordings_used"] == ["rec_Bob", "rec_Dave", "rec_Frank"]
    assert results.config["recordings_unlabelled"] == ["rec_Ian"]
    coverage = results.config["window_coverage"]
    assert coverage["recordings_used"] == results.config["recordings_used"]
    assert coverage["recordings_unlabelled"] == ["rec_Ian"]
    assert coverage["frames_total"] == 192 and coverage["frames_unlabelled"] == 48
    assert coverage["frames_kept"] == 144
    assert "rec_Ian" in caplog.text and "not used" in caplog.text
    report = (next((tmp_path / "results").iterdir()) / "report.md").read_text()
    assert "Target: `lying_annotation`. 3 recordings used" in report
    assert "no labels for this target: rec_Ian" in report


@pytest.mark.parametrize("grid,match", [
    ([], "non-empty"),
    ([{"training.unknown": 1}], "unknown hyperparameter"),
    ([{"training.epochs": 0}], "epochs"),
    ([{"model.augment.jitter": -0.1}], "non-negative"),
])
def test_tuning_rejects_invalid_candidates_before_loading_data(tmp_path, monkeypatch, grid, match):
    import training.pipelines as pipelines

    cfg = make_cfg(tmp_path)
    cfg.model = ModelConfig(name="pointnet")
    cfg.tune.grid = grid
    monkeypatch.setattr(pipelines, "load_from_disk", lambda *a: pytest.fail("must validate before loading data"))
    with pytest.raises(ValueError, match=match):
        run_tune(cfg, tmp_path)


@pytest.mark.parametrize("mismatch", [False, True])
def test_final_validates_tuned_settings_before_loading_data(tmp_path, monkeypatch, mismatch):
    import training.pipelines as pipelines

    cfg = make_cfg(tmp_path)
    cfg.model = ModelConfig(name="rnn")
    cfg.tune.best_path = "tuned.yaml"
    if mismatch:
        save_tuned(tmp_path / "tuned.yaml", BEST, "pointnet", cfg.windowing.signature())
    monkeypatch.setattr(pipelines, "load_from_disk", lambda *a: pytest.fail("must validate before loading data"))
    with pytest.raises(ValueError, match="tune again" if mismatch else "run tuning first"):
        run_train_final(cfg, tmp_path)


def pointnet_cfg(tmp_path):
    cfg = make_cfg(tmp_path, folds=2)
    cfg.model = ModelConfig(name="pointnet")
    cfg.model.arch.width = 8
    cfg.model.augment.point_drop = cfg.model.augment.jitter = 0
    cfg.training.epochs = 1
    cfg.seed = 7
    cfg.tune.best_path = "tuned.yaml"
    return cfg


def test_tuning_applies_all_candidate_settings_to_inner_fits_and_outer_refits(tmp_path, monkeypatch):
    import training.fitting as fitting
    from models.model import BaseModel
    from training.tuning import load_tuned

    tiny_dataset(tmp_path / "baked", pointcloud=True)
    cfg = pointnet_cfg(tmp_path)
    cfg.training.oversample_ratio = 1.0
    cfg.tune.grid = [
        {"model.arch.width": 8, "model.augment.jitter": 0.02, "training.lr": 0.002, "training.class_weights": False,
         "training.oversample_ratio": None},
        {"model.arch.width": 16, "model.augment.jitter": 0.04, "training.lr": 0.004, "training.class_weights": True},
    ]
    seen = []
    fit_torch = fitting.fit_torch

    def record(model, x, y, **kwargs):
        training, augment = kwargs["training"], kwargs["augment"]
        seen.append((model.width, augment.jitter, training.lr, training.class_weights,
                     training.epochs, kwargs["seed"], kwargs["val"], kwargs["val_weight_labels"], len(y)))
        return fit_torch(model, x, y, **kwargs)

    monkeypatch.setattr(fitting, "fit_torch", record)
    results = run_tune(cfg, tmp_path)
    assert len(results.folds) == 2 and results.tuned is not None and len(seen) == 10
    inner = [row for row in seen if row[6] is not None]
    refits = [row for row in seen if row[6] is None]
    assert {row[:6] for row in inner} == {(8, 0.02, 0.002, False, 1, 7), (16, 0.04, 0.004, True, 1, 7)}
    assert all(len(row[7]) == 2 * len(row[6][1]) for row in inner)  # pooled training-person labels
    assert all(row[8] == len(row[6][1]) if row[0] == 8 else row[8] > len(row[6][1]) for row in inner)
    assert len(refits) == 2
    out = next((tmp_path / "results").iterdir())
    assert load_tuned(tmp_path / "tuned.yaml") == load_tuned(out / "tuned.yaml")
    for row, fold in zip(refits, results.folds):
        setting = fold.tuning.setting
        assert row[:6] == (setting["model.arch.width"], setting["model.augment.jitter"],
                           setting["training.lr"], setting["training.class_weights"], fold.tuning.epochs, 7)
        restored, _ = BaseModel.load(out / fold.checkpoint)
        assert restored.width == setting["model.arch.width"]
        assert fold.n_train_after_resampling == (fold.n_train if restored.width == 8 else 12)


@pytest.mark.parametrize(("model", "workers"), [("pointnet", 1), ("pointnet", 2), ("rnn", 1)])
def test_sobol_tuning_refines_and_confirms_only_finalists(tmp_path, model, workers):
    tiny_dataset(tmp_path / "baked", pointcloud=model == "pointnet", heatmap=model == "rnn")
    relative = Path("config/search") / f"{model}.yaml"
    source = Path(__file__).resolve().parents[2] / relative
    search_file = tmp_path / relative
    search_file.parent.mkdir(parents=True)
    cfg = pointnet_cfg(tmp_path)
    if model == "pointnet":
        name, size = "width", 64
        search_file.write_text(source.read_text().replace("width: [32, 64, 96, 128, 192, 256, 384]", "width: [64]"))
    else:
        name, size = "hidden", 32
        search_file.write_text(source.read_text().replace("hidden: [32, 64, 96, 128, 192, 256]", "hidden: [32]"))
        cfg.model = ModelConfig(name="rnn")
        cfg.cv.max_windows_per_person = 4
        cfg.windowing.window_len = cfg.windowing.stride = 2
    cfg.cv.folds = None
    cfg.tune.strategy = "sobol"
    cfg.tune.workers = workers
    cfg.tune.samples = 10
    cfg.tune.refine_top = 1
    cfg.tune.refine_per_candidate = 2
    cfg.tune.finalists = 2
    cfg.tune.additional_seeds = 1

    results = run_tune(cfg, tmp_path)
    out = next((tmp_path / "results").iterdir())
    initial = json.loads((out / "candidates.json").read_text())
    assert len(initial) == 10 and len(results.folds) == 4
    key = f"model.arch.{name}"
    assert initial[0][key] == 128 and initial[9][key] == size
    assert results.config["search_space"]["architecture"][name] == [size]
    if model == "rnn":
        assert all(isinstance(setting["model.augment.time_reverse"], bool) for setting in initial)
        assert all(isinstance(setting["model.augment.doppler_reverse"], bool) for setting in initial)
    for fold in results.folds:
        tuning = fold.tuning
        assert [c.setting for c in tuning.candidates[:10]] == initial
        assert len(tuning.candidates) == 12
        manifest = json.loads((out / f"refinements-fold-{fold.fold:02d}.json").read_text(encoding="utf-8"))
        assert manifest["sampler_seed"] == cfg.tune.sampler_seed
        parent, = manifest["parents"]
        assert parent["setting"] == initial[parent["phase_one_trial"] - 1]
        assert [variant["setting"] for variant in parent["variants"]] == [c.setting for c in tuning.candidates[10:]]
        for variant in parent["variants"]:
            assert variant["changed_fields"] == sorted(
                key for key, value in variant["setting"].items() if value != parent["setting"][key])
        confirmed = [c for c in tuning.candidates if len(c.folds) == 6]
        assert len(confirmed) == 2 and tuning.candidates[0] in confirmed
        assert tuning.setting == min(confirmed, key=lambda c: c.score).setting
        for candidate in tuning.candidates:
            assert not set(fold.test_groups).intersection(f.val_group for f in candidate.folds)
            assert [f.seed for f in candidate.folds] == ([7] * 3 + [8] * 3 if candidate in confirmed else [7] * 3)


@pytest.mark.parametrize(("model", "dimensions"), [("pointnet", 19), ("rnn", 13)])
def test_sobol_initial_allocates_equal_shares_to_each_value(model, dimensions):
    from collections import Counter

    from config.training import TuneConfig
    from training.pointnet_search import SearchSpace, SobolSearch

    root = Path(__file__).resolve().parents[2]
    space = SearchSpace.load(root / "config/search" / f"{model}.yaml")
    search = SobolSearch(TuneConfig(), space, model)
    initial = search.initial()
    sampled = initial[9:]
    stride = space.refinement.log_subdivisions
    assert len({tuple(sorted(setting.items())) for setting in initial}) == 4096
    choices = {
        "training.lr": space.learning_rate_grid[::stride],
        "training.weight_decay": (0.0, *space.weight_decay_grid[::stride]),
        **{f"training.{name}": values for name, values in space.training.items()},
        "training.oversample_ratio": [None, *space.training["oversample_ratio"]],
        **{f"model.arch.{name}": values for name, values in space.architecture.items()},
        **{f"model.augment.{name}": values for name, values in space.augmentation.items()},
    }
    assert len(choices) == dimensions
    for key, values in choices.items():
        if key == "model.augment.orientation":
            counts = Counter("mirror" if row["model.augment.mirror"] else row["model.augment.yaw_deg"]
                             for row in sampled)
        elif key == "model.augment.reversal":
            assert all(not (row["model.augment.time_reverse"] and row["model.augment.doppler_reverse"])
                       for row in sampled)
            counts = Counter("time_reverse" if row["model.augment.time_reverse"] else
                             "doppler_reverse" if row["model.augment.doppler_reverse"] else 0 for row in sampled)
        else:
            counts = Counter(row[key] for row in sampled)
        assert set(counts) == set(values)
        assert all(count / len(sampled) == pytest.approx(1 / len(values), abs=.002) for count in counts.values()), key


def test_sobol_refinement_samples_finer_values_for_every_setting():
    from config.training import TuneConfig
    from evaluation.records import Candidate
    from training.pointnet_search import PointNetSearch, SearchSpace, _model_axes, default_setting

    root = Path(__file__).resolve().parents[2]
    search = PointNetSearch(TuneConfig(), SearchSpace.load(root / "config/search/pointnet.yaml"))
    parent = default_setting()
    variants = search.refine([Candidate(parent, 0.0, 1)])
    assert len({tuple(sorted(variant.items())) for variant in variants}) == 64
    assert variants == search.refine([Candidate(parent, 0.0, 1)])
    assert all(variant[key] == parent[key] for variant in variants[::2]
               for key in parent if key.startswith("model.augment."))
    assert all(variant[key] == parent[key] for variant in variants[1::2]
               for key in parent if not key.startswith("model.augment."))
    sampled = {key: {variant[key] for variant in variants} for key in parent}
    orientation = {"model.augment.yaw_deg", "model.augment.mirror"}
    assert all(values - {parent[key]} for key, values in sampled.items() if key not in orientation)
    assert any(sampled[key] - {parent[key]} for key in orientation)
    assert sampled["model.arch.dropout"] <= {.425, .45, .475, .5, .525, .55}
    assert sampled["model.arch.dropout"] - set(search.space.architecture["dropout"])
    assert sampled["model.arch.width"] <= {112, 128, 144, 160}
    assert sampled["training.batch_size"] <= {24, 32, 40, 48}
    assert sampled["training.oversample_ratio"] <= {None, .5, .55, .6}
    assert 0 in _model_axes(parent, search.space)["training.weight_decay"].choices
    assert all(.0005 <= value <= .002 for value in sampled["training.lr"])
    assert all(.005 <= value <= .02 for value in sampled["training.weight_decay"] if value)
    stride = search.space.refinement.log_subdivisions
    rates = sampled["training.lr"] - {parent["training.lr"]}
    decay = sampled["training.weight_decay"] - {0, parent["training.weight_decay"]}
    assert rates <= set(search.space.learning_rate_grid)
    assert decay <= set(search.space.weight_decay_grid)
    assert rates - set(search.space.learning_rate_grid[::stride])
    assert decay - set(search.space.weight_decay_grid[::stride])
    assert sampled["model.augment.ghost_points"] - set(search.space.augmentation["ghost_points"])
    assert all(not (variant["model.augment.mirror"] and variant["model.augment.yaw_deg"])
               for variant in variants)


@pytest.mark.parametrize(("label_rule", "collapse", "expected"), [
    ("any_lying", True, {(False, False), (True, False), (False, True)}),
    ("any_lying", False, {(False, False), (True, False)}),
    ("last", True, {(False, False)}),
])
def test_rnn_sobol_samples_only_compatible_reversal_modes(label_rule, collapse, expected):
    from evaluation.records import Candidate
    from training.pipelines import _sobol_space
    from training.pointnet_search import SobolSearch

    root = Path(__file__).resolve().parents[2]
    cfg = RunConfig(model=ModelConfig(name="rnn"))
    cfg.windowing.label_rule = label_rule
    cfg.windowing.collapse_lying = collapse
    cfg.tune.samples = 32
    search = SobolSearch(cfg.tune, _sobol_space(cfg, root), "rnn")
    initial = search.initial()
    refined = search.refine([Candidate(initial[0], 0, 1)])

    def reversals(candidates):
        return {(setting["model.augment.time_reverse"], setting["model.augment.doppler_reverse"])
                for setting in candidates}

    assert reversals(initial) == expected
    assert reversals(refined) <= expected
    if len(expected) > 1:
        assert len(reversals(refined)) > 1


def test_pointnet_sobol_keeps_localization_when_reversal_is_incompatible():
    from training.pipelines import _sobol_space
    from training.pointnet_search import SobolSearch

    root = Path(__file__).resolve().parents[2]
    cfg = RunConfig(model=ModelConfig(name="pointnet"))
    cfg.windowing.label_rule = "last"
    cfg.tune.samples = 32
    candidates = SobolSearch(cfg.tune, _sobol_space(cfg, root)).initial()
    assert all(not setting["model.augment.doppler_reverse"] for setting in candidates)
    assert any(setting["model.augment.localization_range_std_m"] > 0 for setting in candidates)
    assert any(setting["model.augment.localization_angle_std_deg"] > 0 for setting in candidates)


def test_sobol_refinement_uses_configured_rules_to_reactivate_weight_decay(tmp_path):
    from config.training import TuneConfig
    from evaluation.records import Candidate
    from training.pointnet_search import PointNetSearch, SearchSpace, default_setting

    root = Path(__file__).resolve().parents[2]
    source = (root / "config/search/pointnet.yaml").read_text()
    configured = tmp_path / "pointnet.yaml"
    configured.write_text(source.replace("log_factor: 2.0", "log_factor: 1.25")
                          .replace("weight_decay_from_off: [0.000001, 0.00001]",
                                   "weight_decay_from_off: [0.000002, 0.000004]"))
    search = PointNetSearch(TuneConfig(), SearchSpace.load(configured))
    parent = {**default_setting(), "training.weight_decay": 0.0}
    variants = search.refine([Candidate(parent, 0.0, 1)])
    active = [variant["training.weight_decay"] for variant in variants if variant["training.weight_decay"]]
    assert active and all(2e-6 <= value <= 4e-6 for value in active)
    assert set(active) <= set(search.space.weight_decay_grid)
    assert all(.0008 <= variant["training.lr"] <= .00125 for variant in variants)


def test_sobol_refinement_writes_candidates_before_evaluation(tmp_path):
    from config.training import TuneConfig
    from evaluation.records import Candidate
    from training.pointnet_search import PointNetSearch, SearchSpace
    from training.tuning import Tuner

    root = Path(__file__).resolve().parents[2]
    config = TuneConfig(samples=10, refine_top=1, refine_per_candidate=2, additional_seeds=0)
    search = PointNetSearch(config, SearchSpace.load(root / "config/search/pointnet.yaml"))
    initial = search.initial()
    manifest_path = tmp_path / "refinements-fold-01.json"

    def evaluate(jobs):
        settings = [setting for setting, _ in jobs]
        if settings != initial:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            assert manifest["parents"][0]["phase_one_trial"] == len(initial)
            assert [item["setting"] for item in manifest["parents"][0]["variants"]] == settings
        else:
            assert not manifest_path.exists()
        return [Candidate(setting, -index, 1) for index, setting in enumerate(settings)]

    Tuner(lambda _: pytest.fail("unexpected fit"), initial, search=search)._search(evaluate, manifest_path)


def test_final_fits_all_windows_saves_tuned_metadata_and_bypasses_cv(tmp_path, monkeypatch):
    import training.cross_validation as cv
    import training.splitting as splitting
    from models.model import BaseModel

    tiny_dataset(tmp_path / "baked", pointcloud=True)
    cfg = pointnet_cfg(tmp_path)
    cfg.cv.folds = 99  # irrelevant to final training
    best = BestSetting({"model.arch.width": 16, "training.lr": 0.002, "training.oversample_ratio": 1.0}, 2, 1, 1, 0.5)
    save_tuned(tmp_path / "tuned.yaml", best, "pointnet", cfg.windowing.signature())
    monkeypatch.setattr(cv.CrossValidator, "cross_validate", lambda *a: pytest.fail("final training must bypass CV"))
    monkeypatch.setattr(splitting.GroupKFoldSplitter, "split", lambda *a: pytest.fail("must not split people"))
    monkeypatch.setattr(splitting.GroupKFoldSplitter, "n_splits", lambda *a: pytest.fail("must not validate folds"))
    final = run_train_final(cfg, tmp_path)
    out = next((tmp_path / "results").iterdir())
    assert out.name.endswith("_final") and final.checkpoint == "final.pt"
    assert final.n_windows == 20 and final.n_train_after_resampling > final.n_windows
    assert set(final.train_classes) == {"lying", "not_lying"}
    assert len(set(final.train_classes.values())) == 1
    assert final.history.val_steps == [] and len(final.history.train_steps) == 2
    stored = json.loads((out / "final.json").read_text())
    assert stored["config"]["training"]["epochs"] == 2
    assert stored["config"]["model"]["arch"]["width"] == 16
    assert stored["config"]["tuned"]["epochs"] == 2
    restored, windowing = BaseModel.load(out / "final.pt")
    assert restored.width == 16 and windowing == cfg.windowing.signature()
    assert not (out / "results.json").exists()
    assert cfg.model.arch.width == 8 and cfg.training.epochs == 1
