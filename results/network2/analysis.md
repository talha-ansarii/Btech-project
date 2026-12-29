# Second network on NYUv2 (Kaggle T4 x2, 2026-12-29)

> **Update 2026-12-29:** k-means at 5%, seeds 0-2, was rerun on Kaggle and replaces the Colab scores used below (5-seed mean 16.28, was 16.48). Current numbers: `../followup/analysis.md`. That file also adds cover-rgbd on this network, which raises the Holm family from 4 to 6 tests (probcover-dino at 5%: Holm p 0.012).

TransformerFusionNet (two PVTv2-B1 encoders, SegFormer decoder, AdamW; `train.py --arch pvt_v2_b1`), 4000 iterations,
tested once at the end of each run, commit 3aa03c1. 30 of 30 runs finished (`results.csv`), seeds 0-4. Settings and the
main comparison were fixed before any score was seen (`../diversity_plan.md`).

| method | 5% mIoU | gain over random | 25% mIoU | gain over random |
|---|---|---|---|---|
| random | 20.92 ± 1.32 | | 36.40 ± 0.63 | |
| kmeans | 21.25 ± 0.57 | +0.33 (p 0.52) | 36.92 ± 0.61 | +0.52 (p 0.34) |
| probcover-dino | 23.65 ± 0.50 | +2.73 (p 0.002, Holm 0.008) | 36.60 ± 0.51 | +0.20 (p 0.61) |

Paired t-tests by seed, n = 5. After Holm over the four comparisons with random, only probcover-dino at 5% is below 0.05.

**Main comparison, fixed in advance:** the change in probcover-dino's lead over kmeans from 5% to 25%.

| network | lead at 5% | lead at 25% | change | p | 95% CI |
|---|---|---|---|---|---|
| ResNet-34 (earlier runs) | +1.02 | −1.22 | −2.24 | 0.003 | −3.2 to −1.3 |
| PVTv2-B1 (this test) | +2.40 | −0.32 | −2.72 | 0.003 | −3.9 to −1.6 |

## Findings

1. **The budget effect holds on a very different network.** probcover-dino is clearly ahead at 5% and level with the
   others at 25%, on both networks.
2. **probcover-dino's 5% gain over random is now clear on NYUv2** (+2.73, ahead on all 5 seeds). On SUN RGB-D it was below
   random, so the gain is specific to the dataset, not a general rule.
3. **kmeans' 25% gain does not hold.** It was +1.39 (p 0.013) on ResNet-34 and is +0.52 (p 0.34) here.

Limits: both networks train on the same selected images, so this tests the network, not a new draw of images. kmeans at 5%,
seeds 0-2, was selected on Colab for ResNet-34 and on Kaggle here, so those subsets may differ slightly. cover-rgbd was not run.
SUN RGB-D was tested with ResNet-34 only.
