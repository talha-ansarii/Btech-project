# Follow-up runs (2026-12-29)

13 runs on Kaggle (T4 x2), planned in `../diversity_plan.md` before any of their scores were seen. Scores: `results.csv`.
Script: `kaggle/followup_train.py`. The seed controls both the selection and the training. All tests are two-sided paired t-tests by seed.

## 1. k-means at 5%, seeds 0-2, rerun on Kaggle (ResNet-34)

The first scores came from Colab. The new ones replace them, as decided before the rerun.

| | s0 | s1 | s2 | mean over seeds 0-4 |
|---|---|---|---|---|
| Colab (replaced) | 17.04 | 16.98 | 15.92 | 16.48 ± 0.54 |
| Kaggle | 16.31 | 16.08 | 16.57 | **16.28 ± 0.26** |

Seeds 3-4 were already on Kaggle (15.96, 16.50). A repeat of the same seed moved the score by 0.65 to 0.90 mIoU.

| Number that changes | before | now |
|---|---|---|
| k-means − random, 5% | +0.88 | +0.68 (p 0.41) |
| k-means − random, 5+10% average | +0.29 (p 0.64) | +0.19 (p 0.75) |
| k-means − random, 5+10+25% average | +0.65 (p 0.24) | +0.59 (p 0.28) |
| k-means − random, 5+10% average, seeds 0-2 only | +1.02 (p 0.006) | **+0.85 (p 0.12)** |
| probcover-dino − k-means, 5% | +1.02 (p 0.006) | +1.22 (p 0.001) |
| change of that lead from 5% to 25% | −2.24 (p 0.003) | −2.43 (p 0.002, 95% CI −3.44 to −1.43) |
| cover-rgbd − k-means, 5+10+25% average | | +0.83 (p 0.018, exploratory, uncorrected) |

So k-means no longer looks significant on seeds 0-2. The "3 seeds mislead" example now rests on cover-rgbd alone
(+2.57, p 0.036 on seeds 0-2; +1.34, p 0.18 on seeds 0-4).

## 2. cover-rgbd on the transformer network (NYUv2, 5 seeds)

cover-rgbd was added after the scores of the other three methods were known.

| Method | 5% | gain | p | Holm p | 25% | gain | p | Holm p |
|---|---|---|---|---|---|---|---|---|
| random | 20.92 ± 1.32 | | | | 36.40 ± 0.63 | | | |
| kmeans | 21.25 ± 0.57 | +0.33 | 0.52 | 1.00 | 36.92 ± 0.61 | +0.52 | 0.34 | 1.00 |
| probcover-dino | 23.65 ± 0.50 | +2.73 | 0.002 | **0.012** | 36.60 ± 0.51 | +0.20 | 0.61 | 1.00 |
| cover-rgbd | 22.80 ± 0.92 | +1.88 | 0.088 | 0.44 | 36.74 ± 0.20 | +0.34 | 0.24 | 0.95 |

Holm covers all 6 comparisons with random.

* cover-rgbd is not significantly better than random at either budget. Its gain at 25% on ResNet-34 (+1.56) does not hold here.
* cover-rgbd − probcover-dino: −0.86 at 5% (p 0.17), +0.14 at 25% (p 0.57).
* cover-rgbd − kmeans, averaged over both budgets: +0.68 (p 0.035, exploratory, uncorrected).
* Only probcover-dino at 5% beats random after correction. The main comparison of this experiment does not use cover-rgbd or the ResNet reruns, so it is unchanged (−2.72, p 0.003).
