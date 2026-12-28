"""Kaggle script (GPU T4 x2, Internet on, inputs: the outputs of sunrgbd-prepare and sunrgbd-prepare-cover): the SUN RGB-D comparison.
PART 1: random, k-means and ProbCover-DINO at 5% (224 images), 15 runs.
PART 2: the same three and cover-rgbd at 1% (45 images), and cover-rgbd at 5%, 25 runs. Seeds 0-4 everywhere.
Same network and 4,000 iterations as on NYUv2. The test set is used once, at the end of each run."""
import csv, glob, os, subprocess, time
import torch

PART = 2
BASE = ('random', 'kmeans', 'probcover-dino')
JOBS = {1: [(m, '0.05') for m in BASE], 2: [(m, '0.01') for m in BASE + ('cover-rgbd',)] + [('cover-rgbd', '0.05')]}
queue = [(m, f, s) for s in range(5) for m, f in JOBS[PART]]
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
SPLITS = '/tmp/splits'   # merge the split files of both preparation notebooks
os.makedirs(SPLITS)
for f in glob.glob('/kaggle/input/**/*_frac0.0*_seed*.json', recursive=True):
    sh(f'cp {f} {SPLITS}/')
n = [len(os.listdir(f'{DATA}/{s}/rgb')) for s in ('train', 'test')]
print('DATA', DATA, n, 'SPLITS', SPLITS, len(os.listdir(SPLITS)), flush=True)
assert n == [4490, 4396] and all(os.path.exists(f'{SPLITS}/{m}_frac{f}_seed{s}.json') for m, f, s in queue)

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
