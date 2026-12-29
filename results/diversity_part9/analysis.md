# Diversity Part 9: the 25% budget with 5 seeds, and ProbCover-DINO (Kaggle T4 x2, 2026-12-28)

> **Update 2026-12-29:** k-means at 5%, seeds 0-2, was rerun on Kaggle and replaces the Colab scores used below (5-seed mean 16.28, was 16.48). Current numbers: `../followup/analysis.md`.

RGB-D, NYUv2 40 classes, 199 labelled images, 4000 iterations, final mIoU on the 654 test images, commit edae9e6.
11 of 11 runs finished. Seeds 0-2 of random, kmeans and cover-rgbd are from Part 3.

| method | 25% mIoU | per seed (0-4) | minus random | p | 95% CI |
|---|---|---|---|---|---|
| random | 27.86 ± 0.35 | 27.71, 27.51, 28.04, 28.38, 27.65 | | | |
| kmeans | 29.25 ± 0.49 | 29.68, 29.19, 29.68, 28.49, 29.21 | +1.39 | 0.013 | +0.5 to +2.3 |
| cover-rgbd (ours) | 29.41 ± 0.52 | 29.88, 29.77, 28.78, 28.92, 29.72 | +1.56 | 0.015 | +0.5 to +2.6 |
| probcover-dino | 28.03 ± 0.58 | 27.14, 28.72, 28.32, 28.06, 27.93 | +0.18 | 0.60 | −0.7 to +1.0 |

Paired t-tests by seed. The kmeans and cover-rgbd gains stay below 0.05 after a Holm correction for the three
comparisons with random (0.040 each). The comparisons below are uncorrected.

| comparison | 25% | p |
|---|---|---|
| cover-rgbd − kmeans | +0.16 | 0.58 |
| cover-rgbd − probcover-dino | +1.38 | 0.027 |
| probcover-dino − kmeans | −1.22 | 0.034 |

## Across all three budgets (5 seeds)

| gain over random | 5% | 10% | 25% | mean of the three | p |
|---|---|---|---|---|---|
| kmeans | +0.88 | −0.31 | +1.39 | +0.65 | 0.24 |
| cover-rgbd | +1.83 | +0.86 | +1.56 | +1.41 | 0.07 |
| probcover-dino | +1.90 | +0.95 | +0.18 | +1.01 | 0.08 |

The mean of the three budgets was looked at after seeing the results, so treat it as descriptive.
cover-rgbd minus kmeans is +0.76 (p 0.02) and minus probcover-dino +0.41 (p 0.32).

## Findings

1. **At 25%, kmeans and cover-rgbd clearly beat random** (+1.4 and +1.6). The Part 3 result holds with 5 seeds.
2. **ProbCover-DINO loses its advantage at 25%**: joint best at 5% and 10%, but at random level at 25%. The best method
   depends on the budget, so "use ProbCover on DINO" is not good general advice.
3. **cover-rgbd is the most consistent**: within 0.1 mIoU of the best method at 5% and 10%, and the highest mean at 25%,
   where it ties with kmeans. That is not proof that it is best overall: its three-budget lead over random (p 0.07) and
   over probcover-dino (p 0.32) is not significant, and it was developed on this same test set.
