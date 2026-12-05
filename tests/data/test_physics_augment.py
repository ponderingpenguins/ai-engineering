"""Check physical invariants, FFT indexing and the proposed noise statistics."""

import math
from pathlib import Path

import pytest
import torch

from config.loader import load_run_config
from data.augment import HeatmapAugment, PointAugment, reverse_heatmap_motion, reverse_point_motion

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("doppler_bins", [5, 16])
def test_motion_reversal_maps_signed_fft_bins_and_is_an_involution(doppler_bins):
    x = torch.arange(3 * doppler_bins).float().reshape(1, 3, 1, 1, doppler_bins)
    before = x.clone()
    out = reverse_heatmap_motion(x)
    # A positive-velocity return in bin 1 must land in the negative-velocity bin D-1.
    assert out[0, 0, 0, 0, -1] == x[0, -1, 0, 0, 1]
    assert torch.equal(out[..., 0], x.flip(1)[..., 0])
    if doppler_bins % 2 == 0:
        assert torch.equal(out[..., doppler_bins // 2], x.flip(1)[..., doppler_bins // 2])
    assert torch.equal(reverse_heatmap_motion(out), x)
    assert torch.equal(x, before)


def test_heatmap_motion_reversal_selects_whole_windows():
    x = torch.arange(3 * 16).float().reshape(1, 3, 1, 1, 16).expand(64, -1, -1, -1, -1)
    torch.manual_seed(10)
    out = HeatmapAugment(doppler_reverse=True)(x)
    reversed_x = reverse_heatmap_motion(x)
    changed = (out != x).flatten(1).any(1)
    assert changed.any() and (~changed).any()
    assert torch.equal(out[changed], reversed_x[changed])
    assert torch.equal(out[~changed], x[~changed])


def point_batch(count=32):
    x = torch.zeros(1, count + 2, 7)
    x[0, :count, 1] = 2
    x[0, :count, 3] = 0.5
    x[0, :count, 4] = 20
    x[0, :count, 5] = torch.linspace(0, 1, count)
    x[0, :count, 6] = 1
    return x


def test_point_reversal_changes_velocity_and_time_but_preserves_measurements_and_padding():
    x = point_batch()
    out = reverse_point_motion(x)
    valid = x[..., 6] > 0.5
    assert torch.equal(out[..., :3], x[..., :3])
    assert torch.equal(out[..., 4], x[..., 4])
    assert torch.equal(out[..., 3][valid], -x[..., 3][valid])
    torch.testing.assert_close(out[..., 5][valid], 1 - x[..., 5][valid])
    assert not out[~valid].any()
    torch.testing.assert_close(reverse_point_motion(out), x)


def test_localization_uncertainty_grows_with_range_and_preserves_other_attributes():
    n = 20000
    x = point_batch(n).expand(2, -1, -1).clone()
    x[1, :n, 1] = 4
    before = x.clone()
    torch.manual_seed(11)
    out, count = PointAugment(localization_range_std_m=0.02,
                              localization_angle_std_deg=1).apply_with_count(x)
    assert count.tolist() == [[n], [n]]
    torch.testing.assert_close(out[..., 3:], x[..., 3:])  # SNR is NOT re-attenuated.
    for b, radius in enumerate((2, 4)):
        radial = out[b, :n, :3].norm(dim=-1)
        assert abs(radial.std().item() - 0.02) < 0.001
        expected_cross_range = radius * math.radians(1)
        assert abs(out[b, :n, 0].std().item() - expected_cross_range) < 0.003
        assert abs(out[b, :n, 2].std().item() - expected_cross_range) < 0.003
    assert torch.equal(x, before) and not out[:, n:].any()


def test_angular_uncertainty_preserves_range_even_on_coordinate_axes():
    x = torch.zeros(1, 3, 7)
    x[0, :, :3] = torch.eye(3) * 2
    x[..., 6] = 1
    out = PointAugment(localization_angle_std_deg=2)(x)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[..., :3].norm(dim=-1), torch.full((1, 3), 2.0))


def test_bad_measured_radii_are_zero_padding_and_counted_before_dropout():
    x = point_batch(2000)
    x[0, :2000, 1] = 4.8
    torch.manual_seed(7)
    expected = PointAugment(localization_range_std_m=0.2)(x)
    count = (expected[..., 6] > 0.5).sum(1, keepdim=True)
    assert 0 < count.item() < 2000
    assert not expected[expected[..., 6] == 0].any()
    torch.manual_seed(7)
    out, actual_count = PointAugment(localization_range_std_m=0.2, point_drop=1).apply_with_count(x)
    assert torch.equal(count, actual_count) and not out.any()


@pytest.mark.parametrize("settings", [
    {"time_reverse": True, "doppler_reverse": True},
])
def test_bad_heatmap_assumptions_are_rejected(settings):
    with pytest.raises(ValueError):
        HeatmapAugment(**settings)


@pytest.mark.parametrize("field", ["localization_range_std_m", "localization_angle_std_deg"])
def test_negative_localization_noise_is_rejected(field):
    with pytest.raises(ValueError):
        PointAugment(**{field: -1})


@pytest.mark.parametrize("name", ["rnn", "pointnet"])
@pytest.mark.parametrize("override", ["windowing.label_rule=last", "windowing.collapse_lying=false"])
def test_motion_reversal_requires_order_independent_binary_window_labels(name, override):
    with pytest.raises(ValueError, match="doppler_reverse needs"):
        load_run_config(REPO, [f"model={name}", "model.augment.doppler_reverse=true", override])
