# Diversity Part 4: seeds 3-4 and ProbCover (Kaggle T4 x2, 2026-12-22)

> **Update 2026-12-29:** k-means at 5%, seeds 0-2, was rerun on Kaggle and replaces the Colab scores used below (5-seed mean 16.28, was 16.48). Current numbers: `../followup/analysis.md`.

> **Superseded (2026-12-27):** the pooled p values below treat the 5% and 10% runs of a seed as independent. Averaged per
> seed they are 0.18 (vs random) and 0.06 (vs kmeans), not significant. See ../diversity_part7/analysis.md.

RGB-D, NYUv2 40 classes, 4000 iterations, final-checkpoint mIoU on the 654 test images, commit 4c1bb23.
Seeds 0-2 come from Parts 1-2 (random = the Part 2 rerun, kmeans 5% = the Colab priority-1 runs).
"Paired" pairs runs with the same seed (paired t-test).

## 5 seeds (0-4)

| budget | method | mIoU (mean ± std) | per seed (0-4) | mean of seeds 0-2 |
|---|---|---|---|---|
| 5% | random | 15.60 ± 1.44 | 15.89, 14.88, 14.30, 17.96, 14.98 | 15.02 |
| 5% | kmeans | 16.48 ± 0.54 | 17.04, 16.98, 15.92, 15.96, 16.50 | 16.65 |
| 5% | cover-rgbd | **17.43 ± 0.89** | 18.18, 17.01, 18.48, 17.18, 16.30 | 17.89 |
| 10% | random | 21.32 ± 1.45 | 21.69, 20.58, 19.20, 22.84, 22.28 | 20.49 |
| 10% | kmeans | 21.01 ± 0.96 | 22.42, 20.35, 19.92, 21.13, 21.23 | 20.90 |
| 10% | cover-rgbd | **22.18 ± 0.92** | 23.33, 22.83, 22.14, 21.39, 21.19 | 22.77 |

| comparison | 5%: Δ (paired p, Welch p) | 10%: Δ (paired p, Welch p) |
|---|---|---|
| cover-rgbd − random | +1.83 (0.09, **0.048**) | +0.86 (0.39, 0.30) |
| cover-rgbd − kmeans | +0.95 (0.13, 0.08) | +1.17 (0.08, 0.09) |
| kmeans − random | +0.88 (0.30, 0.26) | −0.31 (0.56, 0.70) |

Pooled over 5% and 10% (10 seed pairs): cover-rgbd beats random by +1.34 (paired p 0.049, Wilcoxon 0.037, 7 of 10)
and kmeans by +1.06 (paired p 0.012, Wilcoxon 0.020, 8 of 10). Adding the 25% runs (13 pairs): +1.43 vs random
(p 0.009, 10 of 13), +0.80 vs kmeans (p 0.02, 10 of 13).

## Findings

1. **The effect is smaller than the 3-seed numbers suggested.** Seeds 3-4 bring every gap down: cover-rgbd's lead over
   random goes from +2.9 to +1.8 at 5% and from +2.3 to +0.9 at 10%. The 3-seed result was helped by random's seeds 0-2
   being low; random seeds 3 and 4 at 10% (22.84, 22.28) are the highest random runs so far.
2. **cover-rgbd is still the best mean at both budgets**, and the only method significantly above random at 5% (Welch).
   At 10% it is not significant against random on its own budget.
3. **Pooled over budgets, cover-rgbd beats both random and kmeans** (p 0.049 and 0.012). This is now the main
   statistical claim, and it should be written as "consistent but modest gains (+1 to +2 mIoU)".
4. **Selection lowers variance.** Random's seed spread is 1.44-1.45; cover-rgbd's is 0.89-0.92. A smaller, steadier
   gain is still a useful selling point: with a fixed budget, coverage avoids the bad draws (random 5% s2 = 14.30).
5. **kmeans alone is not reliably better than random** with 5 seeds (+0.9 at 5%, −0.3 at 10%).

## ProbCover (NeurIPS 2022) on ImageNet features: collapsed, not a valid baseline

| budget | probcover (seeds 0-2) | random (seeds 0-2) | cover-rgbd − probcover (paired p) |
|---|---|---|---|
| 5% | 14.59 ± 1.39 (14.35, 13.34, 16.08) | 15.02 | +3.30 (0.018) |
| 10% | 20.57 ± 0.52 (20.90, 19.97, 20.83) | 20.49 | +2.20 (0.041) |

The purity rule picked delta = 0.123, and every ball held only its own image (mean ball size 1.0), so the greedy
cover was a random tie-break: these runs were random selection and must not be reported as ProbCover.

**Cause (found 2026-12-22 after PART 5 also collapsed on DINO features, delta 0.240):** a bug in our radius search,
not ProbCover itself. `probcover_delta` searched a grid of pairwise-distance quantiles from 0 to 0.5 in 200 steps.
With 795 images, the first step above the minimum (quantile 0.0025) already puts about 4 neighbours in every ball,
so purity failed there and delta stayed at the minimum distance. It is now an exact bisection (purity can only fall
as delta grows). On synthetic data this moves the K = 40 case from ball size 1.0 to 1.7, and clean cases are unchanged.
PART 5 (rerun) trains ProbCover with the fixed search on ImageNet features (K = 40) and on DINO ViT-S/16 features
(K = 10 NYUv2 scene classes), and still skips any split whose mean ball size is below 1.05.
