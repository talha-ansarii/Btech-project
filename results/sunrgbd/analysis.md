# SUN RGB-D: does the NYUv2 ranking hold on a second dataset? (Kaggle T4 x2, 2026-12-28)

RGB-D, 37 classes, all 1,449 NYUv2 images removed (4,490 training and 4,396 test images), 4000 iterations, 640x480,
tested once at the end of each run. 40 of 40 runs finished (`part1.csv`, `part2.csv`), seeds 0-4. Every setting was fixed
and the main comparison was named before any score was analysed. cover-rgbd was added after the NYUv2 25% results and
before any SUN RGB-D test score was seen.

| method | 1% mIoU (45 images) | 5% mIoU (224 images) | mean gain over random | p | 95% CI |
|---|---|---|---|---|---|
| random | 9.87 ± 0.56 | 16.57 ± 0.65 | | | |
| kmeans | 10.49 ± 0.80 | 17.81 ± 0.86 | +0.93 | 0.025 | +0.2 to +1.7 |
| cover-rgbd (ours) | 10.29 ± 1.00 | 17.05 ± 0.91 | +0.45 | 0.41 | −0.9 to +1.8 |
| probcover-dino | 8.78 ± 0.16 | 15.61 ± 0.68 | −1.02 | 0.017 | −1.7 to −0.3 |

Paired t-tests by seed, with each seed averaged over the two budgets (n = 5).

* **Main comparison, fixed in advance:** probcover-dino − random = −1.02 (p 0.017). It is below random on all 5 seeds.
* **The other two comparisons with random, Holm-corrected:** kmeans p 0.051, cover-rgbd p 0.41. If the main comparison is
  counted in the same family of three, probcover-dino's p is 0.050 and kmeans' is 0.051.

| gain over random | 1% | p | 5% | p |
|---|---|---|---|---|
| kmeans | +0.62 | 0.06 | +1.24 | 0.03 |
| cover-rgbd | +0.42 | 0.55 | +0.48 | 0.30 |
| probcover-dino | −1.09 | 0.007 | −0.95 | 0.11 |

Between methods (averaged budgets, uncorrected): cover-rgbd − probcover-dino +1.48 (p 0.027), cover-rgbd − kmeans −0.48
(p 0.47), probcover-dino − kmeans −1.95 (p 0.002).

## Findings

1. **The NYUv2 ranking does not carry over.** probcover-dino was joint best on NYUv2 at 5% and 10% and is worse than random here.
2. **kmeans has the highest mean at both budgets**, and its gain is borderline after correction. On NYUv2 it beat random at
   25% but was 0.3 below it at 10%, so it is not a sure win.
3. **cover-rgbd does not clearly beat random here.** Its mean is higher, but it is ahead on only 3 of 5 seeds.
4. A possible reason for finding 1: probcover-dino's 1% subsets contain 27.4 of the 37 classes, against 31.2 for random
   (`split_stats.md`). This was not tested as a cause.
