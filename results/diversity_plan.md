# Diversity-led selection: method, runs, and what each run proves

Pivot (2026-11-13): the label-free score C did not predict where depth helps (check_c: Spearman about 0),
and C + diversity (cdiv) did not beat random. Plain k-means on ImageNet features was the only method that beat
random at 5% (16.65 ± 0.63 vs 15.09 ± 0.99). The paper is now about **label-free, diversity-led selection for
RGB-D segmentation**, with the C result kept as a short negative finding.

## Methods (all cold start: no labels, no trained model)

| name | what it picks | role in the paper |
|---|---|---|
| random | random images (existing splits) | baseline |
| kmeans | k-means on ImageNet RGB features, image nearest each centre | existing; diversity baseline |
| typiclust | same clusters, most typical (densest) image in each (Hacohen et al., ICML 2022) | published cold-start baseline |
| kmeans-rgbd | k-means on RGB + depth-geometry features (ResNet-34 on colour and on surface normals) | ours, simple version |
| cover-rgbd | greedy coverage of region prototypes (6x8 region vectors, RGB + geometry), sqrt diminishing returns | ours, main candidate |
| cover-rgb | cover-rgbd without the geometry features | ablation: does depth help selection? |
| kmeans-ctb | kmeans, C as a tie-break among the 3 images nearest each centre | ablation: does C add anything? |
| probcover | ProbCover (Yehuda et al., NeurIPS 2022): delta-ball max coverage on ImageNet RGB features, delta = largest radius with 95% ball purity under 40 k-means pseudo-labels | closest published coverage baseline |

Why region coverage: segmentation is scored per class, so a labelled set should contain many kinds of
objects and surfaces, including rare ones. Image-level k-means follows where images are dense; counting
regions with a square root makes the 10th "wall" region worth far less than the first "whiteboard" region.
`analyze_splits.py` checks this with the ground-truth labels (analysis only): classes present, rare classes
present, class entropy of each chosen set.

## Runs (RGB-D, 4000 iters, seeds 0-2, Kaggle notebook `kaggle/diversity_kaggle.ipynb`)

| part | runs | contents | about | status |
|---|---|---|---|---|
| 1 | 15 | cover-rgbd 5% and 10%, kmeans-rgbd 5% and 10%, kmeans 10% | 5 h | done 2026-11-14, see diversity_part1/ |
| 2 | 18 | random rerun 5% and 10%, typiclust 5% and 10%, cover-rgb 5%, kmeans-ctb 5% | 5.6 h | done 2026-11-14, see diversity_part2/ |
| 3 | 9 | 25% budget (199 images): random, kmeans, cover-rgbd | 3.5 h | done 2026-12-21, see diversity_part3/ |
| 4 | 18 | seeds 3-4 for random, kmeans, cover-rgbd at 5% and 10% (12), ProbCover at 5% and 10%, seeds 0-2 (6) | 6 h | done 2026-12-22, see diversity_part4/ (ProbCover collapsed to random) |
| 5 | 12 | ProbCover with the fixed radius search, ImageNet feats (K = 40) and DINO feats (K = 10), 5% and 10%, seeds 0-2 | 4 h | done 2026-12-22, see diversity_part5/ |
| 6 | 6 | cover-dinod (DINO ViT-S/16 regions + depth geometry), 5% and 10%, seeds 0-2 | 2 h | done 2026-12-22, see diversity_part6/ (worse than cover-rgbd) |
| 7 | 4 | seeds 3-4 for probcover-dino at 5% and 10% | 1.5 h | done 2026-12-27, see diversity_part7/ (level with cover-rgbd) |
| 8 | 7 | depth ablation: cover-rgb at 5% (seeds 3-4) and 10% (seeds 0-4) | 3 h | ready, not started |

Two runs train at a time on the T4 x2, and each takes 36 to 40 minutes that way (not 26: the two runs share the CPUs).
Parts 1 to 3 total about 15 GPU hours of Kaggle's 30 h weekly quota.
The random 25% splits are nested in the existing 5% and 10% ones (make_splits.py, same permutation).

## What proves the claim

1. **Main claim** ("our method beats random and plain k-means at 5% and 10%"): cover-rgbd (or kmeans-rgbd)
   above random by more than the seed spread at both budgets, and at least level with kmeans.
   Needs part 1 only.
2. **Beats the published cold-start baseline**: ours ≥ typiclust at both budgets (part 2).
3. **Depth matters for selection**: cover-rgbd > cover-rgb, and kmeans-rgbd > kmeans (parts 1 + 2).
4. **C is not the answer** (negative finding): kmeans-ctb ≈ kmeans, cdiv ≈ random, plus the check_c correlation.
5. **Why it works**: the analyze_splits table shows the winning method covers more (rare) classes than random/kmeans.

## Decision after part 1

* Outcome: cover-rgbd beats random at both budgets (+2.8 at 5%, +2.0 at 10%, p < 0.05), but its lead over kmeans
  (+1.2, +1.9) is not significant with 3 seeds. So after parts 2 and 3, add seeds 3-4 for random, kmeans and
  cover-rgbd at 5% and 10% (12 runs, about 4 h).
* If neither beats plain kmeans: kmeans becomes the method and the paper leans on the analysis
  (class coverage, the 10% result, and the C finding). Part 2 is still worth running for the typiclust baseline.

## Decision after part 3 (2026-12-21)

* At 25%: random 27.75, kmeans 29.52, cover-rgbd 29.48. Both diversity methods beat random (+1.7, p < 0.05), and
  cover-rgbd ties kmeans. The gain over random shrinks with budget (+2.9, +2.3, +1.7), and cover-rgbd's lead over
  kmeans exists only at 5% and 10%. Seeds 3-4 should therefore focus on 5% and 10% (random, kmeans, cover-rgbd).

## Decision after part 4 (2026-12-22)

* 5 seeds: cover-rgbd 17.43 (5%) / 22.18 (10%) vs random 15.60 / 21.32 and kmeans 16.48 / 21.01. Gains shrank
  (+1.8 / +0.9 vs random). Pooled over 5+10%, cover-rgbd beats random (p 0.049) and kmeans (p 0.012).
* ProbCover on ImageNet features degenerated (balls of size 1); PART 5 reruns it on DINO features with K = 10.

## Decision after part 5 (2026-12-22)

* ProbCover-DINO 17.46 (5%) / 22.04 (10%) is close behind cover-rgbd 17.89 / 22.77 (+0.4 / +0.7, n.s.). ProbCover on
  ImageNet features is at random level (14.38 / 20.43). Next candidate: cover-rgbd on DINO patch features.

## After part 7 (2026-12-27)

* 5 seeds: cover-rgbd 17.43 / 22.18, probcover-dino 17.50 / 22.27. No detectable difference, so "best method" is dropped.
* The pooled p values quoted after part 4 treated the two budgets as independent. Averaged per seed, cover-rgbd's lead is
  not significant over random (p 0.18) or kmeans (p 0.06). See diversity_part7/analysis.md.

## After parts 8 and 9 (2026-12-28)

* Part 8: depth's benefit to selection is inconclusive (+0.72, p 0.19). Part 9: at 25%, kmeans and cover-rgbd beat random
  (p 0.013, 0.015) and probcover-dino does not (+0.18). The paper is a comparison study; next is SUN RGB-D without NYUv2.

## After SUN RGB-D (2026-12-28)

* Mean gain over random at 1% and 5%, 5 seeds: kmeans +0.93 (p 0.025, 0.051 after Holm), cover-rgbd +0.45 (p 0.41),
  probcover-dino −1.02 (p 0.017, the main comparison). The NYUv2 ranking does not carry over. See sunrgbd/analysis.md.

## Second network on NYUv2 (written 2026-12-28, before any test score)

* Question: does the ranking depend on the ResNet network? Same selected images, new network: two PVTv2-B1 transformer
  encoders, the same fusion block, SegFormer's all-MLP decoder, AdamW (6e-5, 10x outside the encoders, weight decay 0.01).
  These are SegFormer's published settings, not tuned here. B1 was chosen over B2 for speed (0.6 against 0.8 s per step).
* random, kmeans and probcover-dino at 5% and 25%, seeds 0-4 = 30 runs, 4,000 iterations, tested once at the end.
* Main comparison: how much probcover-dino's lead over kmeans changes from 5% to 25%, per seed (paired t-test, n = 5).
  On the ResNet network it goes from +1.02 to -1.22. Then kmeans and probcover-dino against random at each budget (Holm, 4 tests).
* cover-rgbd (10 runs) can follow when the GPU quota resets.
* Result (2026-12-29): the change is -2.72 (p 0.003) on the transformer and -2.24 on ResNet, so the budget effect holds.
  probcover-dino beats random at 5% (+2.73, p 0.002); kmeans' gain at 25% does not hold (+0.52, p 0.34). See network2/analysis.md.

## Follow-up runs (written 2026-12-29, before the runs; `kaggle/followup_train.py`)

* cover-rgbd on the transformer network, 5% and 25%, seeds 0-4 (10 runs). Tests: cover-rgbd against random at each budget, in
  the same Holm family as kmeans and probcover-dino (6 tests). The main comparison of the second network does not change.
* kmeans at 5%, seeds 0-2, on ResNet-34 (3 runs). The new scores replace the Colab ones whatever they show, and every number
  that uses them is recomputed.

* Result (2026-12-29, results/followup/analysis.md): k-means at 5% is now 16.28 (was 16.48), and it is no longer significant on seeds 0-2.
  cover-rgbd on the transformer scores 22.80 (5%) and 36.74 (25%), not significantly above random (Holm p 0.44 and 0.95).
