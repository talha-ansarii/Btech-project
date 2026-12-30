# Diversity Part 7: ProbCover-DINO seeds 3-4, and the 5-seed comparison (Kaggle T4 x2, 2026-12-27)

> **Update 2026-12-29:** k-means at 5%, seeds 0-2, was rerun on Kaggle and replaces the Colab scores used below (5-seed mean 16.28, was 16.48). Current numbers: `../followup/analysis.md`.

RGB-D, NYUv2 40 classes, 4000 iterations, final mIoU on the 654 test images, commit daca47a.
All four methods below now have the same 5 seeds (0-4). kmeans 5% seeds 0-2 are the earlier Colab runs.

| method | 5% mIoU | per seed (0-4) | 10% mIoU | per seed (0-4) |
|---|---|---|---|---|
| random | 15.60 ± 1.44 | 15.89, 14.88, 14.30, 17.96, 14.98 | 21.32 ± 1.45 | 21.69, 20.58, 19.20, 22.84, 22.28 |
| kmeans | 16.48 ± 0.54 | 17.04, 16.98, 15.92, 15.96, 16.50 | 21.01 ± 0.96 | 22.42, 20.35, 19.92, 21.13, 21.23 |
| cover-rgbd (ours) | 17.43 ± 0.89 | 18.18, 17.01, 18.48, 17.18, 16.30 | 22.18 ± 0.92 | 23.33, 22.83, 22.14, 21.39, 21.19 |
| probcover-dino | 17.50 ± 0.17 | 17.60, 17.57, 17.22, 17.45, 17.66 | 22.27 ± 0.76 | 21.97, 23.04, 21.10, 22.75, 22.48 |

Mean difference, with the paired t-test p. "Both" first averages each seed over the two budgets (n = 5).

| comparison | 5% | 10% | both |
|---|---|---|---|
| cover-rgbd − probcover-dino | −0.07 (p 0.89) | −0.09 (p 0.88) | −0.08 (p 0.88, 95% CI −1.4 to +1.3) |
| probcover-dino − random | +1.90 (p 0.04) | +0.95 (p 0.14) | +1.42 (p 0.053) |
| probcover-dino − kmeans | +1.02 (p 0.006) | +1.26 (p 0.07) | +1.14 (p 0.02) |
| cover-rgbd − random | +1.83 (p 0.09) | +0.86 (p 0.39) | +1.34 (p 0.18) |
| cover-rgbd − kmeans | +0.95 (p 0.13) | +1.17 (p 0.08) | +1.06 (p 0.06) |

No correction for multiple comparisons.

**Correction to Parts 1-4.** Earlier pooled p values (cover-rgbd vs random 0.049, vs kmeans 0.012) counted the 5% and 10%
runs of one seed as independent. They are not: they share the training seed, and random's 5% set is inside its 10% set.
Averaging per seed gives p 0.18 and 0.06, so neither pooled lead is significant. Use the table above.

## Findings

1. **cover-rgbd does not beat ProbCover-DINO.** The means are 0.1 apart and cover-rgbd is ahead on 2 of 5 seeds at each
   budget. The lead on seeds 0-2 (Part 5) did not hold. The interval is wide, so this is "no detectable difference",
   not proof that they are equal.
2. **ProbCover-DINO has the stronger evidence**: a much smaller seed spread at 5% (0.17 vs 0.89), and a lead over kmeans
   that is significant at 5%. cover-rgbd's leads over random and kmeans point the same way but are not significant.
3. **More rare-class pixels did not give higher mIoU.** cover-rgbd labels more of them (13.39% vs 11.01% at 5%, 12.88% vs
   10.60% at 10%) with the same mIoU, so rare-class pixels should not be given as the reason it works.
4. The comparison mixes two changes, since the methods differ in features (ImageNet + depth vs DINO) and in algorithm.

## What this means for the paper

"cover-rgbd is the best method" is not supported. What is left to test is whether **depth helps selection**: cover-rgbd vs
cover-rgb is +1.18 at 5% on seeds 0-2 only (p 0.27), the seeds that flattered cover-rgbd, and cover-rgb was never trained at
10%. PART 8 fills that in: cover-rgb at 5% seeds 3-4 and at 10% seeds 0-4 (7 runs, about 3 h).
