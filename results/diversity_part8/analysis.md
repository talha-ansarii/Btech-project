# Diversity Part 8: does depth help selection? (Kaggle T4 x2, 2026-12-27)

> **Update 2026-12-29:** k-means at 5%, seeds 0-2, was rerun on Kaggle and replaces the Colab scores used below (5-seed mean 16.28, was 16.48). Current numbers: `../followup/analysis.md`.

RGB-D, NYUv2 40 classes, 4000 iterations, final mIoU on the 654 test images, commit fbf1149. 7 of 7 runs finished.
cover-rgb is cover-rgbd with the surface-normal (depth) features removed from the selection step. The segmentation model
gets RGB-D input in both cases, so this tests depth for **choosing** images, not for segmenting them.
cover-rgb 5% seeds 0-2 are from Part 2; the other 7 runs are new.

| method | 5% mIoU | per seed (0-4) | 10% mIoU | per seed (0-4) |
|---|---|---|---|---|
| random | 15.60 ± 1.44 | 15.89, 14.88, 14.30, 17.96, 14.98 | 21.32 ± 1.45 | 21.69, 20.58, 19.20, 22.84, 22.28 |
| kmeans | 16.48 ± 0.54 | 17.04, 16.98, 15.92, 15.96, 16.50 | 21.01 ± 0.96 | 22.42, 20.35, 19.92, 21.13, 21.23 |
| cover-rgb (no depth) | 16.67 ± 0.86 | 17.25, 17.04, 15.85, 17.55, 15.66 | 21.49 ± 1.01 | 19.80, 21.64, 22.51, 21.83, 21.67 |
| cover-rgbd (with depth) | 17.43 ± 0.89 | 18.18, 17.01, 18.48, 17.18, 16.30 | 22.18 ± 0.92 | 23.33, 22.83, 22.14, 21.39, 21.19 |
| probcover-dino | 17.50 ± 0.17 | 17.60, 17.57, 17.22, 17.45, 17.66 | 22.27 ± 0.76 | 21.97, 23.04, 21.10, 22.75, 22.48 |

Mean difference, with the paired t-test p. "Both" first averages each seed over the two budgets (n = 5); it is the
comparison we fixed before the run.

| comparison | 5% | 10% | both |
|---|---|---|---|
| **cover-rgbd − cover-rgb** | +0.76 (p 0.22) | +0.69 (p 0.43) | **+0.72 (p 0.19, 95% CI −0.5 to +2.0)** |
| cover-rgb − random | +1.07 (p 0.07) | +0.17 (p 0.86) | +0.62 (p 0.36) |
| cover-rgb − kmeans | +0.19 (p 0.66) | +0.48 (p 0.61) | +0.33 (p 0.51) |
| cover-rgb − probcover-dino | −0.83 (p 0.09) | −0.78 (p 0.26) | −0.80 (p 0.04) |

No correction for multiple comparisons.

## Findings

1. **No clear gain from depth in selection.** The mean favours depth by 0.7 mIoU at both budgets, but the seeds disagree:
   cover-rgbd is ahead on 3 of 5 seeds at 5% and on 2 of 5 at 10%. Much of the 10% mean comes from seed 0 (+3.5).
2. **It is inconclusive, not evidence of no effect.** The interval reaches +2.0. If the true gain were 0.7 with this seed
   spread, about 18 seeds per method would be needed to detect it with 80% power.
3. Without depth, region coverage is not distinguishable from random or kmeans over 5 seeds.

## What this means for the paper

Do not claim that depth improves selection, or that cover-rgbd is the best method. What the data supports is a controlled
comparison of label-free selection methods for RGB-D segmentation: selection gains at 5-10% are small next to the seed
spread, ProbCover on DINO features is the strongest and steadiest at 5%, and results on 3 seeds were misleading.
