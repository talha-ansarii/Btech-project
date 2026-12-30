# Diversity Part 6: region coverage on DINO features (cover-dinod) (Kaggle T4 x2, 2026-12-22)

RGB-D, NYUv2 40 classes, 4000 iterations, seeds 0-2, final mIoU on the 654 test images, commit 5324a0c.
cover-dinod = cover-rgbd with the colour regions taken from DINO ViT-S/16 patch tokens (pooled to the same 6x8 grid)
in place of ImageNet ResNet-34; the depth-geometry regions and the sqrt region-coverage greedy are unchanged.

| method | 5% mIoU | per seed | 10% mIoU | per seed |
|---|---|---|---|---|
| random | 15.02 ± 0.80 | 15.89, 14.88, 14.30 | 20.49 ± 1.25 | 21.69, 20.58, 19.20 |
| cover-dinod | 15.74 ± 0.72 | 14.94, 16.34, 15.95 | 22.00 ± 0.75 | 21.14, 22.46, 22.40 |
| probcover-dino | 17.46 ± 0.21 | 17.60, 17.57, 17.22 | 22.04 ± 0.97 | 21.97, 23.04, 21.10 |
| **cover-rgbd (ours)** | **17.89 ± 0.78** | 18.18, 17.01, 18.48 | **22.77 ± 0.60** | 23.33, 22.83, 22.14 |

| cover-dinod minus (paired) | 5% | 10% |
|---|---|---|
| random | +0.72 (p 0.48) | +1.51 (p 0.30) |
| cover-rgbd | −2.15 (p 0.11) | −0.77 (p 0.41) |
| probcover-dino | −1.72 (p 0.07) | −0.04 (p 0.96) |

## Findings

1. **DINO features do not help region coverage; they hurt it at 5%.** cover-dinod is 2.2 below cover-rgbd at 5%
   (worse on all 3 seeds) and 0.8 below at 10%. So the ImageNet ResNet-34 regions stay the right choice for cover-rgbd.
2. Why: DINO's patch tokens describe objects and parts well, but cover-dinod puts fewer labelled pixels on rare classes
   (12.29% vs 13.39% for cover-rgbd at 5%). Also, the ResNet-34 regions come from the same network that initialises the
   segmentation encoder, so coverage in that space matches what the model learns from. That second point is a
   hypothesis; it was not tested.
3. The DINO gain is specific to ProbCover. DINO helps an image-level, ball-based method (ProbCover: +3.1 at 5%) but
   not region-level coverage. The pattern "the right feature space depends on the selection rule" is a reportable finding.
4. **cover-rgbd vs probcover-dino is open.** On seeds 0-2 cover-rgbd leads by +0.4 / +0.7 (not significant), but those are
   its good seeds: over 5 seeds it averages 17.43 / 22.18, level with probcover-dino's 3-seed 17.46 / 22.04. PART 7 adds
   seeds 3-4 for probcover-dino, so both have the same 5 seeds, and the ranking could go either way.
5. **Strength of the other claims (5 seeds, Part 4):** over random, +1.8 at 5% (Welch p 0.048, paired p 0.09) and +0.9 at
   10% (not significant); pooled, p 0.049. Over kmeans, significant only when pooled (p 0.012), and tied at 25%.
   TypiClust has only 3 seeds. These are modest gains, not a clear win at every budget.

## Possible follow-up (not run)

ProbCover-DINO and cover-rgbd seem to win in different ways (scene diversity vs rare-class pixels), so a combination
(for example, region coverage with the DINO ProbCover pick as a tie-break, or a mixed objective) might beat both. This is
untested and would be a new method; seeds 3-4 for probcover-dino (4 runs) would firm up the main comparison first.
