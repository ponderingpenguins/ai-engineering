# Training report

- Model: `rnn`.
- Target: `lying_annotation`. 7 recordings used: 20231115_135843, 20231115_140642, 20231120_145729, 20231120_150635, 20231120_151558, 20231120_153152, Artem_reduceClutter.
- Training: each fold is refit on all its training people for the epoch count chosen by tuning (see Tuning), batch 32, seed 0; no validation data and no early stopping in the refit. The other settings are the tuned setting on top of the defaults below.
- Cross-validation: 4 folds, one fold per person; seed 0. Each fold tunes on its training people with an inner leave-one-person-out loop, then refits on all of them.
- Windows: 16 frames = 3.2 s (stride 8 frames = 1.6 s); label rule `any_lying`. With `any_lying` a positive window means lying occurred somewhere within it.

## Pooled results

Scored once over the held-out predictions of all folds together. This is the headline number.

| Accuracy | Macro F1 | Windows |
|---|---|---|
| 0.736 | 0.673 | 1554 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| lying | 0.870 | 0.770 | 0.817 | 1186 |
| not_lying | 0.458 | 0.628 | 0.530 | 368 |

## Tuning

Settings are compared by the mean class-balanced validation loss over the inner folds (lower is better), measured at the weights early stopping kept. Validation macro F1 is shown for information only. The test person of the outer fold is never used.

**Chosen for the final model:** `{'hidden': 128, 'lr': 0.0003}` for 9 epochs. It won 3 of 4 outer folds with mean validation loss 0.472. Saved to `tuned.yaml`; a full run (`train.full_run=true`) reads it.

### Fold 1: test Igor

| Setting | Val loss | Loss per validation person | Val macro F1 | Best epochs | Epochs used | Chosen |
|---|---|---|---|---|---|---|
| {'hidden': 64} | 0.546 | Bob: 0.650, Dave: 0.299, Frank: 0.689 | 0.641 | 15, 10, 5 | 10 |  |
| {'hidden': 128} | 0.552 | Bob: 0.709, Dave: 0.287, Frank: 0.659 | 0.567 | 2, 9, 4 | 4 |  |
| **{'hidden': 128, 'lr': 0.0003}** | 0.545 | Bob: 0.689, Dave: 0.294, Frank: 0.651 | 0.563 | 2, 12, 8 | 8 | yes |
| {'hidden': 64, 'dropout': 0.6, 'weight_decay': 0.05} | 0.609 | Bob: 0.679, Dave: 0.452, Frank: 0.695 | 0.553 | 9, 14, 2 | 9 |  |

### Fold 2: test Dave

| Setting | Val loss | Loss per validation person | Val macro F1 | Best epochs | Epochs used | Chosen |
|---|---|---|---|---|---|---|
| {'hidden': 64} | 0.476 | Bob: 0.589, Frank: 0.655, Igor: 0.183 | 0.727 | 15, 4, 11 | 11 |  |
| **{'hidden': 128}** | 0.473 | Bob: 0.601, Frank: 0.668, Igor: 0.151 | 0.700 | 7, 4, 18 | 7 | yes |
| {'hidden': 128, 'lr': 0.0003} | 0.514 | Bob: 0.645, Frank: 0.697, Igor: 0.201 | 0.637 | 14, 2, 16 | 14 |  |
| {'hidden': 64, 'dropout': 0.6, 'weight_decay': 0.05} | 0.565 | Bob: 0.637, Frank: 0.658, Igor: 0.401 | 0.659 | 8, 3, 8 | 8 |  |

### Fold 3: test Frank

| Setting | Val loss | Loss per validation person | Val macro F1 | Best epochs | Epochs used | Chosen |
|---|---|---|---|---|---|---|
| {'hidden': 64} | 0.436 | Bob: 0.660, Dave: 0.392, Igor: 0.256 | 0.722 | 2, 3, 8 | 3 |  |
| {'hidden': 128} | 0.434 | Bob: 0.691, Dave: 0.373, Igor: 0.236 | 0.718 | 5, 3, 7 | 5 |  |
| **{'hidden': 128, 'lr': 0.0003}** | 0.424 | Bob: 0.699, Dave: 0.360, Igor: 0.214 | 0.535 | 1, 9, 18 | 9 | yes |
| {'hidden': 64, 'dropout': 0.6, 'weight_decay': 0.05} | 0.454 | Bob: 0.696, Dave: 0.421, Igor: 0.245 | 0.724 | 2, 7, 9 | 7 |  |

### Fold 4: test Bob

| Setting | Val loss | Loss per validation person | Val macro F1 | Best epochs | Epochs used | Chosen |
|---|---|---|---|---|---|---|
| {'hidden': 64} | 0.510 | Dave: 0.405, Frank: 0.714, Igor: 0.412 | 0.628 | 19, 2, 7 | 7 |  |
| {'hidden': 128} | 0.474 | Dave: 0.321, Frank: 0.711, Igor: 0.391 | 0.702 | 8, 5, 6 | 6 |  |
| **{'hidden': 128, 'lr': 0.0003}** | 0.447 | Dave: 0.374, Frank: 0.702, Igor: 0.265 | 0.612 | 19, 1, 16 | 16 | yes |
| {'hidden': 64, 'dropout': 0.6, 'weight_decay': 0.05} | 0.540 | Dave: 0.454, Frank: 0.725, Igor: 0.442 | 0.643 | 10, 2, 9 | 9 |  |

## Per fold

N/A means undefined, e.g. the class has no windows in that fold.

| Fold | Test | Val | Test windows | Accuracy | Macro F1 | Recall lying | Recall not_lying | Best step | Stopped |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Igor | - | 416 | 0.849 | 0.596 | 0.850 (n=401) | 0.800 (n=15) | - | max epochs |
| 2 | Dave | - | 221 | 0.955 | 0.796 | 0.981 (n=207) | 0.571 (n=14) | - | max epochs |
| 3 | Frank | - | 432 | 0.748 | 0.619 | 0.929 (n=309) | 0.293 (n=123) | - | max epochs |
| 4 | Bob | - | 485 | 0.530 | 0.512 | 0.305 (n=269) | 0.810 (n=216) | - | max epochs |

## Per person

How each held-out person does, with the number of windows behind each recall.

| Person | Windows | Recall lying (n) | Recall not_lying (n) |
|---|---|---|---|
| Bob | 485 | 0.305 (269) | 0.810 (216) |
| Dave | 221 | 0.981 (207) | 0.571 (14) |
| Frank | 432 | 0.929 (309) | 0.293 (123) |
| Igor | 416 | 0.850 (401) | 0.800 (15) |

## Loss curves

![Loss per fold](loss_per_fold.png)

![Loss across folds](loss_mean.png)

## Checkpoints

Best weights of each fold; load with `BaseModel.load`.

- Fold 1: `checkpoints/fold1_Igor.pt`
- Fold 2: `checkpoints/fold2_Dave.pt`
- Fold 3: `checkpoints/fold3_Frank.pt`
- Fold 4: `checkpoints/fold4_Bob.pt`
