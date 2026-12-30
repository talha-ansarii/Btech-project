"""Write the fixed random labelled subsets used by every experiment.

For each seed we shuffle the 795 training images once and take the first 5% (40 images)
the first 10% (80 images) and the first 25% (199 images). So each larger set contains the smaller ones, which is what
an active-learning round looks like (you keep what you already labelled and add more).

Files: splits/random_frac0.05_seed0.json  ->  {"indices": [...], "fraction": 0.05, "seed": 0}
These files are committed, so everyone trains on exactly the same images.
Seeds 3-4 were added with main(seeds=(3, 4), ...): 5% and 10% on 2026-12-21, 25% on 2026-12-28.
SUN RGB-D (splits_sunrgbd/): main(range(5), (0.01, 0.05), 4490, "splits_sunrgbd").
"""
import json
import os

import numpy as np

N_TRAIN = 795
HERE = os.path.dirname(os.path.abspath(__file__))


def main(seeds=(0, 1, 2), fractions=(0.05, 0.10, 0.25), n_train=N_TRAIN, folder="splits"):
    os.makedirs(os.path.join(HERE, folder), exist_ok=True)
    for seed in seeds:
        perm = np.random.default_rng(seed).permutation(n_train)
        for frac in fractions:
            k = int(round(frac * n_train))
            sel = sorted(int(i) for i in perm[:k])
            path = os.path.join(HERE, folder, f"random_frac{frac:.2f}_seed{seed}.json")
            with open(path, "w") as fh:
                json.dump({"method": "random", "fraction": frac, "seed": seed, "n": k, "indices": sel}, fh)
            print(path, k)


if __name__ == "__main__":
    main()
