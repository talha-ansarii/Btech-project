"""Kaggle script (GPU T4 x2, Internet on, input: the output of sunrgbd-prepare): the SUN RGB-D comparison.
random, k-means and ProbCover-DINO at 5% (224 images, PART 1) and 1% (45 images, PART 2), seeds 0-4, 15 runs per part.
Same network and 4,000 iterations as on NYUv2. The test set is used once, at the end of each run."""
import csv, glob, os, subprocess, time
import torch

PART = 1
BUDGET = {1: '0.05', 2: '0.01'}[PART]
queue = [(m, BUDGET, s) for s in range(5) for m in ('random', 'kmeans', 'probcover-dino')]
T0 = time.time()
def sh(cmd):
    print(f'[{(time.time() - T0) / 60:.0f} min] $ {cmd}', flush=True)
    subprocess.run('set -o pipefail; ' + cmd, shell=True, check=True, executable='/bin/bash')

N_GPU = torch.cuda.device_count()
print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(N_GPU)], flush=True)
assert N_GPU == 2, 'choose GPU T4 x2'
torch.ones(1).cuda().sum().item()
CODE, WORK, DATA = '/tmp/code', '/kaggle/working', '/tmp/sunrgbd'
RUNS = f'{WORK}/runs'
sh(f'git clone -q -b claude/project-thread-4f6n3z https://github.com/talha-ansarii/btech-project.git {CODE}')
sh(f'cd {CODE} && git log --oneline -1 && pip -q install -r requirements.txt')
hits = glob.glob('/kaggle/input/**/sunrgbd_prepared.zip', recursive=True)
if hits:
    sh(f'cd /tmp && unzip -q {hits[0]}')
else:   # Kaggle may have unpacked the zip already
    DATA = os.path.dirname(glob.glob('/kaggle/input/**/meta.json', recursive=True)[0])
SPLITS = os.path.dirname(glob.glob('/kaggle/input/**/random_frac0.05_seed0.json', recursive=True)[0])
n = [len(os.listdir(f'{DATA}/{s}/rgb')) for s in ('train', 'test')]
print('DATA', DATA, n, 'SPLITS', SPLITS, len(os.listdir(SPLITS)), flush=True)
assert n == [4490, 4396] and len(os.listdir(SPLITS)) == 30

procs = []
for g in range(2):
    mine = queue[g::2]
    cmds = ' ; '.join(f'python {CODE}/run_selection.py --data {DATA} --out {RUNS}/gpu{g} --splits-dir {SPLITS} '
                      f'--jobs {m}:{f} --seeds {s} -- --eval-every 100000' for m, f, s in mine)
    log = open(f'{WORK}/train_gpu{g}.log', 'w')
    procs.append(subprocess.Popen(cmds, shell=True, stdout=log, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))))
    print(f'GPU {g}: {len(mine)} runs:', ', '.join(f'{m}{f} s{s}' for m, f, s in mine), flush=True)

def results():
    rows, header = [], None
    for f in sorted(glob.glob(f'{RUNS}/gpu*/results.csv')):
        with open(f) as fh:
            r = list(csv.reader(fh)); header = r[0]; rows += r[1:]
    return header, rows

shown = 0
while any(p.poll() is None for p in procs):
    time.sleep(60)
    header, rows = results()
    if len(rows) > shown:   # print results as they finish, so a stopped session loses nothing
        shown = len(rows)
        print(f'[{(time.time() - T0) / 60:.0f} min] {shown}/{len(queue)} runs finished', flush=True)
        print('\n'.join(','.join(r) for r in rows), flush=True)
header, rows = results()
print('===== PASTE FROM HERE =====')
print(f'SUN RGB-D PART {PART}, {len(rows)} of {len(queue)} runs finished')
print('\n'.join(','.join(r) for r in [header or ['no results']] + rows))
print('===== PASTE TO HERE =====', flush=True)
if len(rows) < len(queue):
    sh(f'tail -n 30 {WORK}/train_gpu*.log')
sh(f'find {RUNS} -name best.pt -delete')
