"""Kaggle script (GPU T4 x2, Internet on, input: the rgbx-data dataset; the selected images are in splits/).
Follow-up runs on NYUv2, 13 in total, 4,000 iterations each:
  1. cover-rgbd on the transformer network (as in network2_train.py) at 5% and 25%, seeds 0-4 (10 runs)
  2. kmeans at 5%, seeds 0-2, on the ResNet-34 network with the settings of Parts 1-9 (3 runs). These replace the
     three runs made on Colab, so that every main-table run comes from the same hardware."""
import csv, glob, os, queue, subprocess, threading, time
import torch

TRANSFORMER, RESNET = '--arch pvt_v2_b1 --eval-every 100000', '--arch resnet34'
jobs = [('cover-rgbd', f, s, TRANSFORMER) for s in range(5) for f in ('0.05', '0.25')]
jobs += [('kmeans', '0.05', s, RESNET) for s in range(3)]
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
SPLITS = f'{CODE}/splits'    # the same files as in the output of rgbx-diversity-part9
n = [len(os.listdir(f'{DATA}/{s}/rgb')) for s in ('train', 'test')]
print('DATA', DATA, n, 'SPLITS', SPLITS, flush=True)
assert n == [795, 654] and all(os.path.exists(f'{SPLITS}/{m}_frac{f}_seed{s}.json') for m, f, s, _ in jobs)

todo = queue.Queue()
for j in jobs:
    todo.put(j)
def worker(g):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
    while minutes() < 660:            # a run takes about 40 min and the session limit is 12 h
        try:
            m, f, s, extra = todo.get_nowait()
        except queue.Empty:
            return
        with open(f'/kaggle/working/train_gpu{g}.log', 'a') as log:
            subprocess.run(f'python {CODE}/run_selection.py --data {DATA} --out {RUNS}/gpu{g} --splits-dir {SPLITS} '
                           f'--jobs {m}:{f} --seeds {s} -- {extra}',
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
print(f'FOLLOW-UP {len(rows)} of {len(jobs)} runs finished')
print('\n'.join(','.join(r) for r in [header or ['no results']] + rows))
print('===== PASTE TO HERE =====', flush=True)
if len(rows) < len(jobs):
    sh('tail -n 30 /kaggle/working/train_gpu*.log')
