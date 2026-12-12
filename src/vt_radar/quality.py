"""Energy functions for radar recording quality: one penalty for the heatmap, two for the point cloud.

A penalty is 0 when there is no problem and grows to 1 as the problem gets worse. Heatmap values stay
in the firmware's raw units (log2 magnitude, Q9), so visibility is in units of the empty-room spread,
not dB. Every scored window is assumed to contain one person. Thresholds live in config/quality.yaml.
Background: docs/energy_research_1.md; scope: docs/energy_viewer_guide.md.
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[2]
HEATMAP_CEILING = 65535
TERMS = ("visibility", "point_count", "empty_frames")
THRESHOLDS = {"visibility_min", "roi_points_min", "empty_frames_max"}


# Policy and context


@dataclass(frozen=True)
class Policy:
    policy_id: str
    window_len: int
    roi_range_m: tuple[float, float]
    reference_frames: int
    visibility_top_k: int
    spread_floor: float
    thresholds: dict[str, float]  # visibility_min, roi_points_min, empty_frames_max


def load_policy(root: Path = REPO) -> Policy:
    """Read config/quality.yaml, plus window_len from config/data.yaml."""
    q = OmegaConf.to_container(OmegaConf.load(root / "config/quality.yaml"))
    windowing = OmegaConf.to_container(OmegaConf.load(root / "config/data.yaml"))["windowing"]
    thresholds = {k: float(v) for k, v in q["thresholds"].items()}
    if set(thresholds) != THRESHOLDS:
        raise ValueError(f"thresholds must be {sorted(THRESHOLDS)}, got {sorted(thresholds)}")
    not_positive = [k for k, v in thresholds.items() if v <= 0]
    if not_positive:
        raise ValueError(f"thresholds must be positive: {not_positive}")
    lo, hi = q["roi_range_m"]
    return Policy(
        policy_id=q["policy_id"], window_len=int(windowing["window_len"]),
        roi_range_m=(float(lo), float(hi)), reference_frames=int(q["reference_frames"]),
        visibility_top_k=int(q["visibility_top_k"]), spread_floor=float(q["spread_floor"]),
        thresholds=thresholds,
    )


def config_hash(cfg_lines: Sequence[str]) -> str:
    """Hash of the cfg commands, ignoring comments, blank lines and whitespace."""
    lines = [" ".join(line.split()) for line in cfg_lines]
    text = "\n".join(line for line in lines if line and not line.startswith("%"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class QualityContext:
    config_hash: str
    range_m: np.ndarray  # (R,) distance of each range bin
    num_doppler_bins: int
    roi_range_m: tuple[float, float]
    range_roi: np.ndarray  # (R,) bool; the heatmap ROI is these rows over all Doppler bins

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.range_m), self.num_doppler_bins


def build_context(cfg_lines: Sequence[str], range_m: np.ndarray, num_doppler_bins: int,
                  roi_range_m: tuple[float, float]) -> QualityContext:
    range_m = np.asarray(range_m, dtype=float)
    lo, hi = roi_range_m
    range_roi = (range_m >= lo) & (range_m <= hi)
    if not range_roi.any():
        raise ValueError(f"ROI {roi_range_m} m contains no range bins")
    return QualityContext(config_hash(cfg_lines), range_m, int(num_doppler_bins), (lo, hi), range_roi)


def context_from_config(cfg, policy: Policy) -> QualityContext:
    """Context from a parsed vt_radar ConfigFile."""
    sensor = cfg.sensor()
    return build_context(cfg.cfg, sensor.range_bins, len(sensor.doppler_bins), policy.roi_range_m)


# Empty-room reference


@dataclass
class EmptyReference:
    config_hash: str
    background: np.ndarray  # (R, D) per-cell median of the empty frames
    spread: np.ndarray  # (R, D) 1.4826 * MAD, at least the spread floor
    n_frames: int

    def standardise(self, heatmap: np.ndarray) -> np.ndarray:
        return (np.asarray(heatmap, dtype=np.float32) - self.background) / self.spread

    def save(self, path: str | Path) -> None:
        np.savez(path, config_hash=self.config_hash, background=self.background, spread=self.spread,
                 n_frames=self.n_frames)

    @classmethod
    def load(cls, path: str | Path, context: QualityContext) -> EmptyReference:
        """Load a saved reference; refuse it if it was made under a different radar configuration."""
        with np.load(path) as f:
            ref = cls(str(f["config_hash"]), f["background"], f["spread"], int(f["n_frames"]))
        if ref.config_hash != context.config_hash:
            raise ValueError(f"reference {path} is for config {ref.config_hash}, not {context.config_hash}")
        if ref.background.shape != context.shape:
            raise ValueError(f"reference {path} has shape {ref.background.shape}, not {context.shape}")
        return ref


def fit_empty_reference(heatmaps: Sequence[np.ndarray] | np.ndarray, context: QualityContext,
                        policy: Policy) -> EmptyReference:
    """Fit background and spread from frames known to be empty."""
    stack = np.asarray(heatmaps, dtype=np.float32)  # float before subtraction: uint16 would wrap
    if stack.ndim != 3 or stack.shape[1:] != context.shape:
        raise ValueError(f"expected (T, {context.shape[0]}, {context.shape[1]}) heatmaps, got {stack.shape}")
    if len(stack) < 2:
        raise ValueError("need at least 2 empty frames")
    background = np.median(stack, axis=0)
    spread = np.maximum(1.4826 * np.median(np.abs(stack - background), axis=0), policy.spread_floor)
    return EmptyReference(context.config_hash, background, spread, len(stack))


# Penalties


def shortfall(x: float, minimum: float) -> float:
    """0 at or above the minimum, 1 at zero, quadratic in between."""
    return max(0.0, (minimum - x) / minimum) ** 2


def excess(x: float, maximum: float) -> float:
    """0 at or below the maximum, 1 at twice the maximum or more, quadratic in between."""
    return min(1.0, max(0.0, (x - maximum) / maximum)) ** 2


def score(energy: float) -> float:
    """Display score: 100 at zero energy, about 37 at energy 1. Not a probability."""
    return 100.0 * math.exp(-energy)


# Frames


@dataclass
class FrameMetrics:
    frame_num: int
    visibility: float | None = None  # None without a reference
    ceiling_fraction: float = 0.0
    n_roi: int = 0
    points_ok: bool = True  # False when the header declares more points than were decoded


def heatmap_problem(heatmap: np.ndarray | None, context: QualityContext) -> str | None:
    """Reason the heatmap cannot be used, or None."""
    if heatmap is None:
        return "heatmap_missing"
    if np.shape(heatmap) != context.shape:
        return f"wrong_heatmap_shape {np.shape(heatmap)}"
    if not np.all(np.isfinite(heatmap)):
        return "heatmap_not_finite"
    return None


def visibility(heatmap: np.ndarray, context: QualityContext, reference: EmptyReference, top_k: int) -> float:
    """Mean of the top_k largest positive Z values in the ROI: how far the strongest cells rise above
    the empty room, in units of its normal spread."""
    z = reference.standardise(heatmap)[context.range_roi]
    z_pos = np.maximum(z, 0).ravel()
    k = min(top_k, z_pos.size)
    return float(np.partition(z_pos, -k)[-k:].mean())


def measure_frame(heatmap: np.ndarray, points: np.ndarray, context: QualityContext,
                  reference: EmptyReference | None, policy: Policy, frame_num: int,
                  declared_points: int | None = None) -> FrameMetrics:
    """Measurements of one valid frame. points is (N, >=3) with x, y, z in metres first."""
    raw = np.asarray(heatmap, dtype=np.float32)
    m = FrameMetrics(frame_num, ceiling_fraction=float(np.mean(raw >= HEATMAP_CEILING)))
    if reference is not None:
        m.visibility = visibility(raw, context, reference, policy.visibility_top_k)

    points = np.asarray(points, dtype=np.float64)
    if points.size == 0:
        points = points.reshape(0, 7)
    dist = np.linalg.norm(points[:, :3], axis=1)
    lo, hi = context.roi_range_m
    m.n_roi = int(((dist >= lo) & (dist <= hi)).sum())
    m.points_ok = declared_points is None or declared_points == len(points)
    return m


def points_from_frame(data) -> tuple[np.ndarray, int]:
    """Decoded points and the header's point count, from parseStandardFrame output."""
    cloud = data.point_cloud if data.point_cloud is not None else np.zeros((0, 7))
    return cloud[: int(data.num_detected_points)], len(cloud)


# Windows


@dataclass
class WindowQuality:
    status: str  # "warming_up" or "ready"
    frames: int
    policy_id: str
    measurements: dict[str, float | None] = field(default_factory=dict)
    penalties: dict[str, float | None] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)  # why a penalty is None
    heatmap_score: float | None = None
    pointcloud_score: float | None = None
    pointcloud_energy: float | None = None  # mean of point_count and empty_frames
    combined_score: float | None = None  # mean of heatmap and point-cloud energy; None if either is missing
    warnings: list[str] = field(default_factory=list)


def window_measurements(frames: Sequence[FrameMetrics]) -> dict[str, float | None]:
    vis = [f.visibility for f in frames]
    return {
        "visibility_median": None if any(v is None for v in vis) else float(np.median(vis)),
        "roi_points": sum(f.n_roi for f in frames),
        "empty_frame_fraction": sum(f.n_roi == 0 for f in frames) / len(frames),
        "ceiling_fraction_max": max(f.ceiling_fraction for f in frames),
        "points_ok": all(f.points_ok for f in frames),
    }


def window_penalties(m: dict, policy: Policy) -> tuple[dict[str, float | None], dict[str, str]]:
    """Penalties from window measurements, and the reason for each one that is None."""
    t = policy.thresholds
    p: dict[str, float | None] = {}
    reasons: dict[str, str] = {}
    if m["visibility_median"] is None:
        p["visibility"], reasons["visibility"] = None, "reference_missing"
    else:
        p["visibility"] = shortfall(m["visibility_median"], t["visibility_min"])
    if not m["points_ok"]:
        for name in ("point_count", "empty_frames"):
            p[name], reasons[name] = None, "point_output_missing"
    else:
        p["point_count"] = shortfall(m["roi_points"], t["roi_points_min"])
        p["empty_frames"] = excess(m["empty_frame_fraction"], t["empty_frames_max"])
    return p, reasons


def score_window(frames: Sequence[FrameMetrics], policy: Policy) -> WindowQuality:
    q = WindowQuality("warming_up", len(frames), policy.policy_id)
    if len(frames) < policy.window_len:
        return q
    q.status = "ready"
    m = q.measurements = window_measurements(frames)
    q.penalties, q.reasons = window_penalties(m, policy)
    if m["ceiling_fraction_max"] > 0:
        q.warnings.append("heatmap cells at the uint16 ceiling")
    if not m["points_ok"]:
        q.warnings.append("header declares more points than were decoded")
    if m["visibility_median"] is not None and m["visibility_median"] < policy.thresholds["visibility_min"]:
        q.warnings.append("weak change from reference")
    if m["roi_points"] == 0:
        q.warnings.append("no ROI detections")
    elif m["empty_frame_fraction"] > policy.thresholds["empty_frames_max"]:
        n_empty = round(m["empty_frame_fraction"] * len(frames))
        q.warnings.append(f"no ROI points in {n_empty} of {len(frames)} frames")

    e_heat = q.penalties["visibility"]
    point_terms = [q.penalties["point_count"], q.penalties["empty_frames"]]
    e_pts = None if None in point_terms else sum(point_terms) / len(point_terms)
    q.heatmap_score = None if e_heat is None else score(e_heat)
    q.pointcloud_energy = e_pts
    q.pointcloud_score = None if e_pts is None else score(e_pts)
    if e_heat is not None and e_pts is not None:
        q.combined_score = score((e_heat + e_pts) / 2)
    return q


# Live buffer


class QualityMonitor:
    """Rolling window over the last window_len valid live frames. Invalid frames are skipped."""

    def __init__(self, context: QualityContext, policy: Policy, reference: EmptyReference | None = None):
        self.context = context
        self.policy = policy
        self.reference = reference
        self.frames: deque[FrameMetrics] = deque(maxlen=policy.window_len)
        self.notice = ""  # last skip or reference message, for display
        self._collecting: list[np.ndarray] | None = None

    @property
    def reference_progress(self) -> int | None:
        """Frames collected so far for a new reference, or None when not collecting."""
        return None if self._collecting is None else len(self._collecting)

    def start_reference(self) -> None:
        """Collect the next reference_frames valid frames as the empty-room reference."""
        self._collecting = []

    def push(self, frame_num: int, heatmap: np.ndarray | None, points: np.ndarray,
             declared_points: int | None = None) -> WindowQuality:
        problem = heatmap_problem(heatmap, self.context)
        if problem:
            self.notice = f"invalid frame {frame_num} skipped: {problem}"
            return score_window(list(self.frames), self.policy)

        if self._collecting is not None:
            self._collecting.append(np.asarray(heatmap, dtype=np.float32))
            if len(self._collecting) >= self.policy.reference_frames:
                self.reference = fit_empty_reference(self._collecting, self.context, self.policy)
                self._collecting = None
                self.notice = "new empty-room reference"

        self.frames.append(measure_frame(heatmap, points, self.context, self.reference, self.policy,
                                         frame_num, declared_points))
        return score_window(list(self.frames), self.policy)
