# How ProbCover's radius behaves (2026-12-30)

Script: `kaggle/probcover_radius.py` (CPU only, no training). Every row: `results.jsonl`. Done after the scores were known, so this
explains results and does not test them. Labels are used only to describe the subsets. For each seed, the subsets match those of
`select_subsets.py` (checked in the script).

ProbCover takes the largest radius at which 95% of the balls hold one k-means pseudo-class.

| Features | rule's radius | median nearest-neighbour distance | images alone in their ball | mean ball size |
|---|---|---|---|---|
| NYUv2, DINO (K = 10) | 0.615 | 0.661 | 65% | 1.85 |
| SUN RGB-D, DINO (K = 19) | 0.524 | 0.624 | 73% | 1.73 |
| NYUv2, ImageNet ResNet-34 (K = 40) | 0.206 | 0.232 | 82% | 1.25 |

| Subset (mean of 5 seeds) | pool covered | picks that cover only themselves | ball size of the picks | classes |
|---|---|---|---|---|
| NYUv2 5% (40) | 20% | 0 | 4.3 | 39.2 of 40 |
| NYUv2 10% (80) | 30% | 0 | 3.3 | 40.0 |
| NYUv2 25% (199) | 47% | 104 | 2.1 | 40.0 |
| SUN RGB-D 1% (45) | 8% | 0 | 9.1 | 27.4 of 37 |
| SUN RGB-D 5% (224) | 18% | 0 | 4.2 | 35.0 |

* **NYUv2 25%:** about half of the picks are arbitrary choices among images that add only themselves. This fits ProbCover's lost lead there.
* **SUN RGB-D:** every pick sits in a small group of similar images, and the 1% subsets cover little of the pool and few classes.
* The rule depends on K: mean ball size on SUN RGB-D is 4.3 / 2.1 / 1.7 / 1.6 for K = 5 / 10 / 19 / 37, and on NYUv2 2.4 / 1.9 / 1.6 / 1.4 for K = 5 / 10 / 20 / 40.
* On SUN RGB-D, radius 0.8 would cover 58% of the pool with 45 images, with 33.2 classes. The effect is not steady (30.8 classes at 0.9),
  and no model was trained on these subsets, so nothing is known about their mIoU.
