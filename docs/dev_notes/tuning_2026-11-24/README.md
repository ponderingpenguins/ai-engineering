# Tuning run 2026-11-24

RNN and PointNet tuned on Config_4 with leave-one-person-out folds. Target `lying_annotation`, 16-frame windows (3.2 s), label rule `any_lying`.

Full reports: [RNN](rnn/report.md) and [PointNet](pointnet/report.md).

| Model | Best setting | Val loss | Test accuracy | Test macro F1 | F1 lying | F1 not_lying |
|---|---|---|---|---|---|---|
| RNN | hidden 128, lr 3e-4 | 0.472 | 0.736 | **0.673** | 0.817 | 0.530 |
| PointNet | width 128 | **0.439** | 0.675 | 0.605 | 0.771 | 0.440 |

Test scores are pooled over the held-out person of each fold.

Notes:
- PointNet has the lower val loss and a better macro F1 for 3 of 4 people, but Bob's fold drops to 0.327 macro F1 (RNN: 0.512), so the RNN wins on the pooled score.
- not_lying is the weak class for both models (precision 0.37 to 0.46).

Folders:
- `rnn/`, `pointnet/`: report, loss plots, `results.json`, `tuned.yaml` and the fold checkpoints
- `rnn_final/`, `pointnet_final/`: model trained on all data with the tuned setting (`final.pt`, `final.json`)
