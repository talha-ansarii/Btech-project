# Diversity Part 5: ProbCover with the fixed radius search (Kaggle T4 x2, 2026-12-22)

RGB-D, NYUv2 40 classes, 4000 iterations, seeds 0-2, final mIoU on the 654 test images, commit 691fde7.
ProbCover (Yehuda et al., NeurIPS 2022): delta = largest radius with 95% ball purity under k-means pseudo-labels,
then greedy max coverage of delta-balls. Two feature spaces:
* `probcover`: ImageNet ResNet-34 global features (same as kmeans/typiclust), K = 40. delta about 0.21, mean ball size 1.2-1.3.
* `probcover-dino`: self-supervised DINO ViT-S/16 CLS features (as in the ProbCover paper), K = 10 NYUv2 scene classes.
  delta about 0.61, mean ball size 1.8-1.9.
These replace the void Part 4 ProbCover runs (radius-search bug). Other methods: seeds 0-2 from Parts 1-2, for a paired comparison.

## Results (seeds 0-2)

| method | 5% mIoU | per seed | 10% mIoU | per seed |
|---|---|---|---|---|
| random | 15.02 ± 0.80 | 15.89, 14.88, 14.30 | 20.49 ± 1.25 | 21.69, 20.58, 19.20 |
| probcover (ImageNet) | 14.38 ± 1.03 | 13.87, 13.70, 15.57 | 20.43 ± 0.62 | 21.14, 20.15, 19.99 |
| typiclust | 15.63 ± 0.43 | 15.30, 15.47, 16.12 | 21.09 ± 1.38 | 22.65, 20.59, 20.04 |
| kmeans | 16.65 ± 0.63 | 17.04, 16.98, 15.92 | 20.90 ± 1.34 | 22.42, 20.35, 19.92 |
| **probcover-dino** | 17.46 ± 0.21 | 17.60, 17.57, 17.22 | 22.04 ± 0.97 | 21.97, 23.04, 21.10 |
| **cover-rgbd (ours)** | **17.89 ± 0.78** | 18.18, 17.01, 18.48 | **22.77 ± 0.60** | 23.33, 22.83, 22.14 |

| comparison (paired by seed) | 5% | 10% |
|---|---|---|
| probcover-dino − random | +2.44 (p 0.02) | +1.55 (p 0.14) |
| probcover-dino − kmeans | +0.82 (p 0.08) | +1.14 (p 0.34) |
| cover-rgbd − probcover-dino | +0.43 (p 0.51) | +0.73 (p 0.27) |
| probcover (ImageNet) − random | −0.64 (p 0.58) | −0.06 (p 0.90) |

Pooled over both budgets (6 pairs): cover-rgbd − probcover-dino = +0.58 (paired p 0.14, Wilcoxon 0.16, ahead in 4 of 6).
probcover-dino − random = +1.99 (p 0.004).

## Findings

1. **ProbCover on DINO features is a strong baseline**, the strongest besides ours. It beats random by +2.4 / +1.6 and
   has the smallest seed spread at 5% (0.21).
2. **cover-rgbd is ahead of it but not significantly** (+0.4 at 5%, +0.7 at 10%, 4 of 6 pairs). With 3 seeds we cannot
   claim cover-rgbd beats ProbCover. The honest claim is "matches or slightly exceeds the strongest published cold-start
   coverage method, without self-supervised features".
3. **The feature space matters more than the algorithm.** The same ProbCover is at random level on supervised ImageNet
   features (14.38 / 20.43) and +3.1 / +1.6 better on DINO features. On ImageNet features its purity rule gives tiny
   balls (size 1.2-1.3), so the greedy step has little to work with.
4. **Rare-class pixels do not explain ProbCover-DINO's gain**: its rare-class pixel share is below random (11.31% vs
   12.11% at 5%, 10.23% vs 12.43% at 10%). It wins by scene-level diversity (class entropy 0.804 at 5%, the highest of
   all methods), while cover-rgbd wins with more rare-class pixels (13.39%). The two may be complementary.

## Suggested next step

cover-rgbd uses ImageNet ResNet-34 region features. Because DINO features helped ProbCover this much, the obvious
test is **cover-rgbd on DINO patch tokens (+ geometry)**: 6 runs (5% and 10%, seeds 0-2), about 2 h. If it beats
probcover-dino clearly, that is the paper's main result; if not, the paper should present cover-rgbd and ProbCover-DINO
as on par and lean on the depth ablation and the analysis.
