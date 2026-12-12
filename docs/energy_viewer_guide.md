# Energy viewer: user guide

The energy viewer shows the quality of the radar data while you record. It calculates one penalty (0 = no problem, 1 = bad) for the heatmap and two for the point cloud, and turns them into scores (100 = no problem). For the theory, see [energy_research_1.md](energy_research_1.md).

## Start the viewer

Connect the radar over USB (on WSL, attach it first: see [dev_notes/radar_usb_wsl.md](dev_notes/radar_usb_wsl.md)), then run:

```
uv run python scripts/viewer/live_energy.py --reference data/quality/room1_reference.npz
```

To play back a recording without the radar:

```
uv run python scripts/viewer/live_energy.py --replay data/raw/floor_posture_dataset/data/room1/<session>
```

| Flag | Function |
|---|---|
| `--reference PATH` | Load the empty-room reference from `PATH`. A new reference is saved to `PATH`. |
| `--replay DIR` | Play back a recording directory. |
| `--roi-range MIN MAX` | Range of the region of interest in metres. Default: 0.3 to 4.85. |
| `--cfg-file PATH` | Radar configuration. Default: `config/radar/Config_4.cfg`. |

## Procedure

1. Start the viewer.
2. Make sure that nobody is in the room. Stay out of the radar's field of view.
3. Push `b`. The viewer collects 150 frames (approximately 30 s). The status text shows "reference: collecting 23/150".
4. When the status text shows "reference: ready", the viewer saves the reference to the `--reference` path.
5. Go into the room and wait 16 frames (approximately 3 s). The scores then appear.

| Key | Function |
|---|---|
| `b` | Collect a new empty-room reference. |

## The panels

- **Top left:** the change from the empty room (Z), over range and Doppler. Bright cells increased, dark cells decreased. The dashed lines show the ROI. Without a reference, the panel shows the raw heatmap.
- **Top right:** one bar for each penalty. "n/a" shows the reason why a penalty is missing.
- **Bottom left:** the status text, with the reference state, scores, measurements and warnings.
- **Bottom right:** the heatmap, point-cloud and combined scores for the last 60 s.

## Penalties

| Penalty | Measurement | Problem it shows |
|---|---|---|
| `visibility` | Median over the window of the mean of the 16 largest Z values in the ROI | The heatmap does not change enough from the empty room. |
| `point_count` | Number of points in the ROI, summed over the 16 frames | Too few points for PointNet. |
| `empty_frames` | Fraction of the 16 frames with no point in the ROI | The points come in bursts: most frames have none, even when `point_count` is high enough. |

`visibility` and `point_count` are `((threshold − measurement) / threshold)²` below the threshold and 0 at or above it. `empty_frames` is `((measurement − threshold) / threshold)²` above the threshold, 0 at or below it, and 1 at twice the threshold or more.

Each score is `100 · exp(−energy)`. The heatmap energy is the `visibility` penalty. The point-cloud energy is the mean of `point_count` and `empty_frames`. The combined score uses the mean of the heatmap and point-cloud energies. A score is missing when one of its penalties is missing.

## Rules

- **The scores assume that exactly one person is in the ROI.** The viewer does not detect occupancy: it scores every full 16-frame window as if one person is present. Keep the room empty only while you collect a reference. In an empty room, low scores are the expected result and mean nothing.
- **Make a new reference after each change to the room, the radar position or the configuration.** The viewer refuses a reference file that was made with a different configuration.
- **Never collect a reference while a person is in the room.** The person then becomes part of the background.
- **The window rolls over the last 16 valid frames.** Lost, corrupt or invalid frames are skipped, so after a gap the window can briefly mix frames from before and after it. After a new reference or a long gap, give it 16 frames (about 3 s) to catch up.
- **A score is not a probability.** Compare scores only under the same `policy_id`.
- **Visibility shows presence, not posture.** A good heatmap score does not mean that the model can see that a person is lying.

## Thresholds

The thresholds are in `config/quality.yaml`. They come from the Config_4 recordings, but only 13 empty windows were available (with the earlier 10 s reference). To tune them again:

```
uv run python scripts/analysis/tune_quality_policy.py
```

The script prints proposed values. It does not change the YAML file. It fits a 150-frame reference per recording, and only one old recording has enough empty frames, so it cannot propose `visibility_min` until you record more empty-room data (at least 30 s of reference plus extra empty time per session).

## Tune one energy function live

To tune one term at a time, use the tuner instead of the full viewer:

```bash
uv run python scripts/viewer/tune_energy.py --term visibility --reference data/quality/room1_reference.npz
```

`--term` is `visibility`, `point_count` or `empty_frames`. `visibility` needs an empty-room reference.

1. Record the situations you care about: a person lying in different places, at different distances, partly hidden. Each full 16-frame window becomes one dot.
2. The top plot shows the term's window measurement and the threshold as a red line. The bottom left shows the penalty of each window. The histogram shows the distribution of all windows and how many of them the threshold penalises.
3. Move the threshold with **up**/**down** (5 % per step). The penalties are recalculated straight away.
4. Press **w** to write the threshold to `config/quality.yaml`. Press **c** to clear the collected windows.

`--replay <session>` works too.

## Scope and limitations

This is a first, deliberately small version of the design in [energy_research_1.md](energy_research_1.md). The section numbers (§) below refer to that document.

### Assumptions

- **Exactly one person is in the ROI during a scored window.** Empty-room data is collected only on purpose, as the reference (`b`). Windows with nobody or with several people are not interpreted.
- **One radar configuration and one mounting per reference.** All thresholds come from Config_4 recordings. After a change to the configuration, the radar position or the room, collect a new reference.
- **Heatmap values are raw firmware units.** Visibility is a multiple of the normal empty-room spread, not dB or a physical SNR.

### What is implemented

- An empty-room reference (per-cell median and spread) that is refused if it was made under a different configuration (§8).
- One heatmap penalty, `visibility`: how far the strongest ROI cells rise above the empty room (§10).
- Two point-cloud penalties (§12): `point_count`, the ROI points in the window, and `empty_frames`, the fraction of frames with no ROI points.
- Scores, and a combined score that is missing instead of re-weighted when a penalty is missing (§15).
- A rolling window over the last 16 valid frames; lost or invalid frames are skipped.
- A warning when heatmap cells reach the `uint16` ceiling, and when the header declares points that were not decoded.

### Out of scope

| Not done | Research doc | Instead |
|---|---|---|
| Occupancy detection or labels | §10, §15, §16 | The single-person assumption above |
| More than one person | — | Not handled. Two people raise visibility like one |
| Offline batch scoring, recording inventory, saved quality logs | §6, §16 | Live viewer and replay only |
| Separate invalid/partial/valid status for heatmap and point cloud | §5 | An invalid frame restarts the window; a missing term gives "n/a" with a reason |
| Timestamp checks, device reset/wrap detection, frame-loss rate, gap-free windows | §9 | Lost frames are skipped, not detected or counted |
| Telling disabled point output apart from an empty cloud | §9 | Only "header declares more points than were decoded" |
| Point ROI in room coordinates; outside-region fraction | §3.4, §12 | Points are kept if their distance from the radar is inside the ROI range |
| Other point-cloud terms: point SNR, points above the 128-point limit | §12 | `point_count` and `empty_frames` only |
| ADC saturation and hardware monitors | §13 | A warning when heatmap cells reach the `uint16` ceiling |
| Structure measures (gradient, entropy, Gini, contrast) and changed-cell fraction | §10, §11 | `visibility` only |
| Weighted combinations and scoring profiles | §15 | Plain means: of the two point penalties, then of the heatmap and point-cloud energies |
| Background drift and temperature | §14 | Collect a new reference by hand |
| Choosing CFAR, gain or clutter settings | §17, §20 | The configuration stays fixed |
| Showing that better scores mean better lying recognition | §18 | Not tested |

### Known limitations

- **The thresholds are development values.** `visibility_min` comes from only 13 held-out empty windows, from recordings that were not split by person. Tuning with `tune_energy.py` uses unlabelled windows and your judgement.
- **`point_count` and `empty_frames` cannot tell a person from an empty room.** In the old recordings, empty-room windows had a median of 17 ROI points (threshold 4) and 44 % frames without ROI points (threshold 50 %). This is acceptable only because a person is assumed to be present.
- **`empty_frames_max` is a starting value.** At 0.5, lying windows in the 2311 recordings have a median of 25 % empty frames and a 90th percentile of 63 %. In the clutter-removal recording (`Config_4__Artem_reduceClutter`) the median is 75 %.
- **Visibility shows presence, not posture.** A person lying still can give a weaker change than a person moving, and a good score does not mean the classifier will see the posture.
