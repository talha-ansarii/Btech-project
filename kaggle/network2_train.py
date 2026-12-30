"""Kaggle script (GPU T4 x2, Internet on, inputs: the rgbx-data dataset and the output of rgbx-diversity-part9).
Second network on NYUv2: does the ranking of the selection methods depend on the ResNet network?
TransformerFusionNet (two PVTv2-B1 encoders, SegFormer decoder, AdamW), the SAME selected images as the ResNet runs,
random / kmeans / probcover-dino at 5% and 25%, seeds 0-4 = 30 runs. 4,000 iterations, tested once at the end of each run.
Runs are ordered by seed, so if the GPU quota ends early the finished seeds are still complete comparisons."""
import csv, glob, os, queue, subprocess, threading, time
import torch

METHODS, FRACS, SEEDS = ('random', 'kmeans', 'probcover-dino'), ('0.05', '0.25'), range(5)
jobs = [(m, f, s) for s in SEEDS for f in FRACS for m in METHODS]
T0 = time.time()
minutes = lambda: (time.time() - T0) / 60
def sh(cmd):
    print(f'[{minutes():.0f} min] $ {cmd}', flush=True)
    subprocess.run(cmd, shell=True, check=True)

assert torch.cuda.device_count() == 2, 'choose GPU T4 x2'
CODE, RUNS = '/tmp/code', '/kaggle/working/runs'
sh(f'git clone -q -b claude/project-thread-4f6n3z https://github.com/talha-ansarii/btech-project.git {CODE}')
sh(f'cd {CODE} && git log --oneline -1 && pip -q install -r requirements.txt')
def find(name):
    return glob.glob(f'/kaggle/input/**/{name}', recursive=True) + glob.glob(f'/tmp/unz/**/{name}', recursive=True)
if not find('meta.json'):   # Kaggle may keep the uploaded zip as a zip
    for z in find('nyuv2_prepared.zip'):
        sh(f'unzip -q "{z}" -d /tmp/unz')
DATA = os.path.dirname(find('meta.json')[0])
SPLITS = os.path.dirname(find('probcover-dino_frac0.25_seed0.json')[0])
n = [len(os.listdir(f'{DATA}/{s}/rgb')) for s in ('train', 'test')]
print('DATA', DATA, n, 'SPLITS', SPLITS, flush=True)
assert n == [795, 654] and all(os.path.exists(f'{SPLITS}/{m}_frac{f}_seed{s}.json') for m, f, s in jobs)

todo = queue.Queue()
for j in jobs:
    todo.put(j)
def worker(g):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
    while minutes() < 660:            # a run takes about 38 min and the session limit is 12 h
        try:
            m, f, s = todo.get_nowait()
        except queue.Empty:
            return
        with open(f'/kaggle/working/train_gpu{g}.log', 'a') as log:
            subprocess.run(f'python {CODE}/run_selection.py --data {DATA} --out {RUNS}/gpu{g} --splits-dir {SPLITS} '
                           f'--jobs {m}:{f} --seeds {s} -- --arch pvt_v2_b1 --eval-every 100000',
                           shell=True, stdout=log, stderr=subprocess.STDOUT, env=env)
        subprocess.run(f'find {RUNS} -name "*.pt" -delete', shell=True)
threads = [threading.Thread(target=worker, args=(g,)) for g in range(2)]
for t in threads:
    t.start()

def results():
    rows, header = [], None
    for f in sorted(glob.glob(f'{RUNS}/gpu*/results.csv')):
        with open(f) as fh:
            r = list(csv.reader(fh)); header = r[0]; rows += r[1:]
    return header, rows
shown = 0
while any(t.is_alive() for t in threads):
    time.sleep(60)
    header, rows = results()
    if len(rows) > shown:   # print results as they finish, so a stopped session loses nothing
        shown = len(rows)
        print(f'[{minutes():.0f} min] {shown}/{len(jobs)} runs finished', flush=True)
        print('\n'.join(','.join(r) for r in rows), flush=True)
header, rows = results()
print('===== PASTE FROM HERE =====')
print(f'NETWORK 2 {len(rows)} of {len(jobs)} runs finished')
print('\n'.join(','.join(r) for r in [header or ['no results']] + rows))
print('===== PASTE TO HERE =====', flush=True)
if len(rows) < len(jobs):
    sh('tail -n 30 /kaggle/working/train_gpu*.log')
