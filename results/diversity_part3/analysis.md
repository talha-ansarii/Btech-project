# Diversity Part 3: 25% label budget (Kaggle T4 x2, 2026-12-21)

RGB-D, NYUv2 40 classes, 199 labelled images, 4000 iterations, seeds 0-2, final-checkpoint mIoU on the 654 test images.
Same notebook and commit (55aa5e2) as Parts 1 and 2. "Paired p" pairs runs that share a training seed (paired t-test, n = 3).

## 25% (199 images)

| method | mIoU (mean ± std) | per seed (0, 1, 2) | Δ vs random | Welch p | paired p | mean acc |
|---|---|---|---|---|---|---|
| random | 27.75 ± 0.27 | 27.71, 27.51, 28.04 | | | | 38.30 |
| kmeans | 29.52 ± 0.28 | 29.68, 29.19, 29.68 | +1.76 | **0.001** | **0.004** | 40.50 |
| cover-rgbd (ours) | 29.48 ± 0.61 | 29.88, 29.77, 28.78 | +1.72 | **0.02** | 0.07 | 40.76 |

cover-rgbd minus kmeans per seed: +0.20, +0.58, −0.90 (mean −0.04, paired p 0.94). The two are tied.

## Gain over random across budgets

| budget | random | kmeans | cover-rgbd | cover-rgbd − random | relative | cover-rgbd − kmeans |
|---|---|---|---|---|---|---|
| 5% (40) | 15.02 | 16.65 | 17.89 | +2.87 | +19% | +1.24 |
| 10% (80) | 20.49 | 20.90 | 22.77 | +2.28 | +11% | +1.87 |
| 25% (199) | 27.75 | 29.52 | 29.48 | +1.72 | +6% | −0.04 |
| 100% (795, 1 seed) | 41.07 | | | | | |

## Pooled over all three budgets (9 seed pairs)

| cover-rgbd minus | mean | paired t p | Wilcoxon p | pairs ahead |
|---|---|---|---|---|
| random | +2.29 | 0.0001 | 0.004 | 9 of 9 |
| kmeans | +1.02 | 0.03 | 0.03 | 8 of 9 |

## Findings

1. **Selection still helps at 25%.** Both diversity methods beat random by about +1.7 mIoU, with tight seed spreads
   (random 0.27, kmeans 0.28). So label-free diversity selection is not only a very-low-budget effect.
2. **The gain shrinks as the budget grows**, as expected: +2.9, +2.3, +1.7 mIoU over random at 5, 10 and 25%
   (+19%, +11%, +6% relative). With more labels, a random set already covers most of the training distribution.
3. **cover-rgbd's edge over plain kmeans disappears at 25%** (−0.04, tied). Its advantage is a low-budget effect
   (5% and 10%). This fits the coverage idea: with 199 of 795 images, both methods cover the scene types and rare
   classes well. The rare-class pixel shares agree: at 25% they converge (cover-rgbd 12.56%, kmeans 12.57%,
   random 12.12%), while at 5% cover-rgbd led clearly (13.61% vs 12.06% kmeans).
4. **Paper framing:** "region-coverage selection with depth helps most when labels are scarcest (5-10%); at 25%
   any diversity selection gives a steady +1.7 over random". Pooled over all budgets cover-rgbd still beats kmeans
   (+1.0, p 0.03, 8 of 9 pairs), but this pooled number is carried by the 5% and 10% budgets.
5. Mean class accuracy is where cover-rgbd edges ahead at 25% (40.76 vs 40.50 kmeans vs 38.30 random), but the gap
   to kmeans is within noise.

Note: kmeans 5% numbers are the Colab runs (priority 1); random 5% and 10% are the Part 2 rerun. cover-rgbd s2 at 25%
took 24 min rather than 35, most likely because it ran alone on its GPU at the end; this does not affect the result.
