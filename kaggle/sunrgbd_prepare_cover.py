"""Kaggle script (no GPU, Internet on, input: the output of sunrgbd-prepare): choose the SUN RGB-D images for
cover-rgbd, with the same settings as on NYUv2 (6x8 regions, 256 prototypes). Fixed before any SUN test score was seen."""
import glob, json, os, subprocess, time

T0 = time.time()
def sh(cmd):
    print(f'[{(time.time() - T0) / 60:.0f} min] $ {cmd}', flush=True)
    subprocess.run('set -o pipefail; ' + cmd, shell=True, check=True, executable='/bin/bash')

CODE, DATA, OUT = '/tmp/code', '/tmp/sunrgbd', '/kaggle/working'
SPLITS = f'{OUT}/splits_cover'
sh(f'git clone -q -b claude/project-thread-4f6n3z https://github.com/talha-ansarii/btech-project.git {CODE}')
sh(f'cd {CODE} && git log --oneline -1 && pip -q install -r requirements.txt')
sh('cd /tmp && unzip -q ' + glob.glob('/kaggle/input/**/sunrgbd_prepared.zip', recursive=True)[0])
CACHE = os.path.dirname(glob.glob('/kaggle/input/**/labelfree_train.npz', recursive=True)[0])
sh(f'python {CODE}/features_rgbd.py --data {DATA} --out /tmp/feats_rgbd.npz')
for frac in ('0.01', '0.05'):
    sh(f'python {CODE}/select_subsets.py --cache {CACHE} --rgbd-feats /tmp/feats_rgbd.npz --out-dir {SPLITS} '
       f'--frac {frac} --methods cover-rgbd --seeds 0 1 2 3 4')
sh(f'python {CODE}/analyze_splits.py --data {DATA} --splits {SPLITS}')
for f in sorted(glob.glob(f'{SPLITS}/*.json')):
    print('SPLIT', os.path.basename(f), json.dumps(json.load(open(f)), separators=(',', ':')))
print(f'===== DONE in {(time.time() - T0) / 60:.0f} min =====')
