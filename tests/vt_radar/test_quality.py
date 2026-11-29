from dataclasses import replace

import numpy as np
import pytest

from vt_radar import quality as q

CFG = ["% comment", "sensorStop", "frameCfg 0 2 16 0 200 1 0", "sensorStart"]
R, D = 64, 16


@pytest.fixture
def policy():
    return q.load_policy()


@pytest.fixture
def ctx(policy):
    return q.build_context(CFG, np.linspace(0, 6, R), D, policy.roi_range_m)


def empty_frames(n=50, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(1600 + rng.normal(0, 20, (n, R, D)), 0, 65535).astype(np.uint16)


def roi_points(n=3):
    return np.array([[0.1, 1.8, 0.2, 0.0, 20.0, 30.0, 255.0]] * n)


def run_window(policy, ctx, ref, heatmap, points):
    frames = [q.measure_frame(heatmap, points, ctx, ref, policy, i) for i in range(policy.window_len)]
    return q.score_window(frames, policy)


def test_penalties_and_scores():
    policy = replace(q.load_policy(),
                     thresholds={"visibility_min": 4.0, "roi_points_min": 32, "empty_frames_max": 0.25})
    m = {"visibility_median": 3.0, "roi_points": 16, "empty_frame_fraction": 0.375, "points_ok": True}
    p, reasons = q.window_penalties(m, policy)
    assert p == pytest.approx({"visibility": 0.0625, "point_count": 0.25, "empty_frames": 0.25}) and not reasons
    assert [round(q.score(e), 2) for e in (0.0625, 0.25, (0.0625 + 0.25) / 2)] == [93.94, 77.88, 85.53]


def test_excess_is_zero_up_to_the_maximum_and_saturates_at_twice_it():
    assert [q.excess(f, 0.5) for f in (0.0, 0.5, 0.75, 1.0)] == [0.0, 0.0, 0.25, 1.0]
    assert q.excess(1.0, 0.25) == 1.0


def test_bursts_of_points_pass_point_count_but_not_empty_frames(policy, ctx):
    hm = empty_frames(1)[0]
    burst = [roi_points(10) if i < 2 else np.zeros((0, 7)) for i in range(policy.window_len)]
    frames = [q.measure_frame(hm, pts, ctx, None, policy, i) for i, pts in enumerate(burst)]
    w = q.score_window(frames, policy)
    assert w.measurements["roi_points"] == 20 and w.penalties["point_count"] == 0
    assert w.measurements["empty_frame_fraction"] == 14 / 16 and w.penalties["empty_frames"] > 0
    assert w.pointcloud_score < 100
    assert any("no ROI points in 14 of 16 frames" in text for text in w.warnings)


def test_person_raises_visibility_and_background_does_not(policy, ctx):
    ref = q.fit_empty_reference(empty_frames(), ctx, policy)
    background = ref.background.astype(np.uint16)
    person = background.copy()
    person[30:34, 0:3] += 400  # still body near zero Doppler
    empty = q.measure_frame(background, np.zeros((0, 7)), ctx, ref, policy, 0)
    occupied = q.measure_frame(person, np.zeros((0, 7)), ctx, ref, policy, 0)
    assert empty.visibility < policy.thresholds["visibility_min"] < occupied.visibility


def test_values_below_background_do_not_wrap_around(policy, ctx):
    ref = q.fit_empty_reference(empty_frames(), ctx, policy)
    darker = (ref.background - 300).astype(np.uint16)
    assert q.measure_frame(darker, np.zeros((0, 7)), ctx, ref, policy, 0).visibility == 0


def test_full_window_gets_all_three_scores(policy, ctx):
    ref = q.fit_empty_reference(empty_frames(), ctx, policy)
    person = ref.background.astype(np.uint16)
    person[30:34, 0:3] += 400
    w = run_window(policy, ctx, ref, person, roi_points())
    assert w.status == "ready"
    assert w.heatmap_score == w.pointcloud_score == w.combined_score == 100


def test_missing_reference_leaves_heatmap_unscored_but_points_scored(policy, ctx):
    w = run_window(policy, ctx, None, empty_frames(1)[0], roi_points())
    assert w.heatmap_score is None and w.reasons["visibility"] == "reference_missing"
    assert w.combined_score is None
    assert w.pointcloud_score is not None


def test_point_starvation(policy, ctx):
    w = run_window(policy, ctx, None, empty_frames(1)[0], np.zeros((0, 7)))
    assert w.penalties["point_count"] == w.penalties["empty_frames"] == 1
    assert w.pointcloud_energy == 1
    assert "no ROI detections" in w.warnings


def test_points_outside_roi_do_not_count(policy, ctx):
    near = np.array([[0.0, 0.1, 0.0, 0.0, 30.0, 30.0, 255.0]] * 10)  # 0.1 m, inside the leakage zone
    w = run_window(policy, ctx, None, empty_frames(1)[0], near)
    assert w.measurements["roi_points"] == 0


def test_declared_but_undecoded_points_are_not_an_empty_cloud(policy, ctx):
    frames = [q.measure_frame(empty_frames(1)[0], np.zeros((0, 7)), ctx, None, policy, i,
                              declared_points=4) for i in range(policy.window_len)]
    w = q.score_window(frames, policy)
    assert w.penalties["point_count"] is None and w.reasons["point_count"] == "point_output_missing"
    assert w.penalties["empty_frames"] is None and w.pointcloud_score is None


def test_reference_from_other_config_is_refused(policy, ctx, tmp_path):
    ref = q.fit_empty_reference(empty_frames(), ctx, policy)
    ref.save(tmp_path / "ref.npz")
    assert q.EmptyReference.load(tmp_path / "ref.npz", ctx).n_frames == 50
    other = q.build_context(CFG + ["clutterRemoval -1 1"], np.linspace(0, 6, R), D, policy.roi_range_m)
    with pytest.raises(ValueError, match="config"):
        q.EmptyReference.load(tmp_path / "ref.npz", other)


def test_config_hash_ignores_comments_and_whitespace():
    assert q.config_hash(["sensorStop", "% x", "frameCfg  0 2"]) == q.config_hash(["sensorStop\n", "frameCfg 0 2"])


def test_monitor_rolls_over_gaps_and_skips_invalid_frames(policy, ctx):
    mon = q.QualityMonitor(ctx, policy)
    hm, pts = empty_frames(1)[0], roi_points()
    for n in range(1, 21):
        w = mon.push(n, hm, pts)
    assert w.status == "ready"
    w = mon.push(500, hm, pts)  # a gap does not clear the window
    assert w.status == "ready" and mon.frames[-1].frame_num == 500
    w = mon.push(501, hm[:10], pts)  # an invalid frame is skipped
    assert w.status == "ready" and mon.frames[-1].frame_num == 500
    assert "wrong_heatmap_shape" in mon.notice


def test_monitor_collects_reference_then_scores_heatmap(policy, ctx):
    mon = q.QualityMonitor(ctx, policy)
    mon.start_reference()
    for n, hm in enumerate(empty_frames(policy.reference_frames), start=1):
        mon.push(n, hm, np.zeros((0, 7)))
    assert mon.reference is not None and mon.reference_progress is None
    assert mon.frames[-1].visibility is not None
