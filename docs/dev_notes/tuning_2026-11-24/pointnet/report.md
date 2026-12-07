# Training report

- Model: `pointnet`.
- Target: `lying_annotation`. 7 recordings used: 20231115_135843, 20231115_140642, 20231120_145729, 20231120_150635, 20231120_151558, 20231120_153152, Artem_reduceClutter.
- Input: the radar point cloud of each window, up to 128 points (x, y, z, doppler, snr, time in window), not the heatmaps.
- Training: each fold is refit on all its training people for the epoch count chosen by tuning (see Tuning), batch 32, seed 0; no validation data and no early stopping in the refit. The other settings are the tuned setting on top of the defaults below.
- Cross-validation: 4 folds, one fold per person; seed 0. Each fold tunes on its training people with an inner leave-one-person-out loop, then refits on all of them.
- Windows: 16 frames = 3.2 s (stride 8 frames = 1.6 s); label rule `any_lying`. With `any_lying` a positive window means lying occurred somewhere within it.

## Pooled results

Scored once over the held-out predictions of all folds together. This is the headline number.

| Accuracy | Macro F1 | Windows |
|---|---|---|
| 0.675 | 0.605 | 1554 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| lying | 0.833 | 0.718 | 0.771 | 1186 |
| not_lying | 0.371 | 0.538 | 0.440 | 368 |

## Tuning

Settings are compared by the mean class-balanced validation loss over the inner folds (lower is better), measured at the weights early stopping kept. Validation macro F1 is shown for information only. The test person of the outer fold is never used.

**Chosen for the final model:** `{'width': 128}` for 9 epochs. It won 3 of 4 outer folds with mean validation loss 0.439. Saved to `tuned.yaml`; a full run (`train.full_run=true`) reads it.

### Fold 1: test Igor

| Setting | Val loss | Loss per validation person | Val macro F1 | Best epochs | Epochs used | Chosen |
|---|---|---|---|---|---|---|
| **{'width': 64}** | 0.485 | Bob: 0.671, Dave: 0.231, Frank: 0.552 | 0.615 | 11, 28, 29 | 28 | yes |
| {'width': 128} | 0.514 | Bob: 0.643, Dave: 0.363, Frank: 0.537 | 0.586 | 14, 5, 18 | 14 |  |
| {'width': 128, 'lr': 0.0003} | 0.558 | Bob: 0.653, Dave: 0.448, Frank: 0.572 | 0.577 | 17, 11, 30 | 17 |  |
| {'width': 64, 'dropout': 0.6, 'weight_decay': 0.05} | 0.684 | Bob: 0.693, Dave: 0.671, Frank: 0.690 | 0.482 | 1, 4, 9 | 4 |  |

### Fold 2: test Dave

| Setting | Val loss | Loss per validation person | Val macro F1 | Best epochs | Epochs used | Chosen |
|---|---|---|---|---|---|---|
| {'width': 64} | 0.512 | Bob: 0.682, Frank: 0.520, Igor: 0.335 | 0.632 | 3, 21, 20 | 20 |  |
| **{'width': 128}** | 0.506 | Bob: 0.671, Frank: 0.492, Igor: 0.355 | 0.758 | 3, 12, 5 | 5 | yes |
| {'width': 128, 'lr': 0.0003} | 0.529 | Bob: 0.666, Frank: 0.513, Igor: 0.408 | 0.728 | 10, 27, 15 | 15 |  |
| {'width': 64, 'dropout': 0.6, 'weight_decay': 0.05} | 0.686 | Bob: 0.694, Frank: 0.696, Igor: 0.668 | 0.509 | 1, 1, 4 | 1 |  |

### Fold 3: test Frank

| Setting | Val loss | Loss per validation person | Val macro F1 | Best epochs | Epochs used | Chosen |
|---|---|---|---|---|---|---|
| {'width': 64} | 0.427 | Bob: 0.686, Dave: 0.164, Igor: 0.432 | 0.604 | 3, 29, 11 | 11 |  |
| **{'width': 128}** | 0.376 | Bob: 0.667, Dave: 0.170, Igor: 0.291 | 0.620 | 3, 30, 9 | 9 | yes |
| {'width': 128, 'lr': 0.0003} | 0.462 | Bob: 0.679, Dave: 0.394, Igor: 0.312 | 0.701 | 1, 10, 20 | 10 |  |
| {'width': 64, 'dropout': 0.6, 'weight_decay': 0.05} | 0.618 | Bob: 0.694, Dave: 0.602, Igor: 0.557 | 0.554 | 1, 13, 21 | 13 |  |

### Fold 4: test Bob

| Setting | Val loss | Loss per validation person | Val macro F1 | Best epochs | Epochs used | Chosen |
|---|---|---|---|---|---|---|
| {'width': 64} | 0.451 | Dave: 0.330, Frank: 0.647, Igor: 0.377 | 0.678 | 25, 3, 25 | 25 |  |
| **{'width': 128}** | 0.435 | Dave: 0.331, Frank: 0.626, Igor: 0.347 | 0.695 | 14, 3, 11 | 11 | yes |
| {'width': 128, 'lr': 0.0003} | 0.447 | Dave: 0.360, Frank: 0.664, Igor: 0.317 | 0.725 | 23, 4, 28 | 23 |  |
| {'width': 64, 'dropout': 0.6, 'weight_decay': 0.05} | 0.671 | Dave: 0.680, Frank: 0.658, Igor: 0.674 | 0.646 | 4, 9, 7 | 7 |  |

## Per fold

N/A means undefined, e.g. the class has no windows in that fold.

| Fold | Test | Val | Test windows | Accuracy | Macro F1 | Recall lying | Recall not_lying | Best step | Stopped |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Igor | - | 416 | 0.858 | 0.621 | 0.855 (n=401) | 0.933 (n=15) | - | max epochs |
| 2 | Dave | - | 221 | 0.950 | 0.820 | 0.961 (n=207) | 0.786 (n=14) | - | max epochs |
| 3 | Frank | - | 432 | 0.748 | 0.709 | 0.777 (n=309) | 0.675 (n=123) | - | max epochs |
| 4 | Bob | - | 485 | 0.328 | 0.327 | 0.257 (n=269) | 0.417 (n=216) | - | max epochs |

## Per person

How each held-out person does, with the number of windows behind each recall.

| Person | Windows | Recall lying (n) | Recall not_lying (n) |
|---|---|---|---|
| Bob | 485 | 0.257 (269) | 0.417 (216) |
| Dave | 221 | 0.961 (207) | 0.786 (14) |
| Frank | 432 | 0.777 (309) | 0.675 (123) |
| Igor | 416 | 0.855 (401) | 0.933 (15) |

## Loss curves

![Loss per fold](loss_per_fold.png)

![Loss across folds](loss_mean.png)

## Checkpoints

Best weights of each fold; load with `BaseModel.load`.

- Fold 1: `checkpoints/fold1_Igor.pt`
- Fold 2: `checkpoints/fold2_Dave.pt`
- Fold 3: `checkpoints/fold3_Frank.pt`
- Fold 4: `checkpoints/fold4_Bob.pt`
