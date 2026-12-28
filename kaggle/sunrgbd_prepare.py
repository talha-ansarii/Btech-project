"""Kaggle script (no GPU, Internet on): download SUN RGB-D, leave out the NYUv2 images, resize, choose the images to
label with k-means and ProbCover-DINO, and save it all as this notebook's private output for the training runs.
Every setting here was fixed before any SUN RGB-D test score was seen."""
import glob, json, os, subprocess, time

T0 = time.time()
def sh(cmd):
    print(f'[{(time.time() - T0) / 60:.0f} min] $ {cmd}', flush=True)
    subprocess.run(cmd, shell=True, check=True, executable='/bin/bash')

CODE, META, RAW, DATA = '/tmp/code', '/tmp/meta', '/tmp/SUNRGBD.zip', '/tmp/sunrgbd'
OUT = '/kaggle/working'
CACHE, SPLITS = f'{OUT}/cache', f'{OUT}/splits_sunrgbd'
sh(f'git clone -q -b claude/project-thread-4f6n3z https://github.com/talha-ansarii/btech-project.git {CODE}')
sh(f'cd {CODE} && git log --oneline -1 && pip -q install -r requirements.txt')
sh(f'git clone -q --depth 1 https://github.com/ankurhanda/sunrgbd-meta-data {META}')
sh(f'df -h /tmp {OUT}; nproc; free -g | head -2')
sh(f'wget -nv --tries=5 --timeout=60 -c -O {RAW} http://rgbd.cs.princeton.edu/data/SUNRGBD.zip && ls -l {RAW}')
sh(f'python {CODE}/prepare_sunrgbd.py --zip {RAW} --meta {META} --out {DATA} --check 300')
os.remove(RAW)
# one uncompressed zip: far quicker to attach and unpack than 26,000 small files
sh(f'cd /tmp && zip -q -0 -r {OUT}/sunrgbd_prepared.zip sunrgbd && ls -l {OUT}')

sh(f'python {CODE}/complementarity.py --data {DATA} --split train --out {CACHE}/labelfree_train.npz')
sh(f'python {CODE}/features_dino.py --data {DATA} --out {CACHE}/feats_dino.npz')
for frac in ('0.01', '0.05'):
    sh(f'python {CODE}/select_subsets.py --cache {CACHE} --out-dir {SPLITS} --frac {frac} --methods kmeans --seeds 0 1 2 3 4')
    # K = 19: the scene classes of SUN RGB-D's own scene benchmark, the same rule as K = 10 on NYUv2
    sh(f'python {CODE}/select_subsets.py --cache {CACHE} --out-dir {SPLITS} --frac {frac} --methods probcover '
       f'--tag=-dino --probcover-feats {CACHE}/feats_dino.npz --probcover-k 19 --seeds 0 1 2 3 4')
sh(f'cp {CODE}/splits_sunrgbd/random_frac*.json {SPLITS}/')
print(len(os.listdir(SPLITS)), 'split files (expect 30)')
sh(f'python {CODE}/analyze_splits.py --data {DATA} --splits {SPLITS} --md {OUT}/split_stats.md')
print('===== SPLITS FROM HERE =====')
for f in sorted(glob.glob(f'{SPLITS}/*.json')):
    if '/random_' not in f:
        print('SPLIT', os.path.basename(f), json.dumps(json.load(open(f)), separators=(',', ':')))
print(f'===== DONE in {(time.time() - T0) / 60:.0f} min =====')
