"""Kaggle script (no GPU, no training): how ProbCover's radius behaves on our data. Inputs: rgbx-data and the output of
sunrgbd-prepare. Labels are used only to describe the chosen images, never to choose them."""
import glob, json, os, subprocess, sys, time

import numpy as np

T0 = time.time()
def sh(cmd):
    print(f'[{(time.time() - T0) / 60:.0f} min] $ {cmd}', flush=True)
    subprocess.run('set -o pipefail; ' + cmd, shell=True, check=True, executable='/bin/bash')

CODE = '/tmp/code'
sh(f'git clone -q -b claude/project-thread-4f6n3z https://github.com/talha-ansarii/btech-project.git {CODE}')
sh(f'cd {CODE} && pip -q install -r requirements.txt')
NYU = os.path.dirname(glob.glob('/kaggle/input/**/nyuv2/meta.json', recursive=True)[0])
sh('cd /tmp && unzip -q ' + glob.glob('/kaggle/input/**/sunrgbd_prepared.zip', recursive=True)[0])
SUN, SUNC = '/tmp/sunrgbd', os.path.dirname(glob.glob('/kaggle/input/**/feats_dino.npz', recursive=True)[0])
sys.path.insert(0, CODE)
from analyze_splits import class_histograms
from select_subsets import kmeans_labels, probcover, probcover_delta

def greedy(ball, k, seed):
    """Same greedy as select_subsets.probcover for a given set of balls; also counts picks that cover only themselves."""
    rng = np.random.default_rng(seed)
    n = len(ball); covered, free, chosen, alone = np.zeros(n, bool), np.ones(n, bool), [], 0
    left = ball.sum(1)                                      # uncovered images in each ball, kept up to date
    for _ in range(k):
        deg = np.where(free, left, -1)
        m = deg.max()
        if m <= 0:
            rest = np.flatnonzero(free); more = rng.choice(rest, k - len(chosen), replace=False).tolist()
            return chosen + more, covered.mean(), alone + len(more)
        alone += m <= 1
        i = int(rng.choice(np.flatnonzero(deg == m)))
        chosen.append(i); free[i] = False
        new = np.flatnonzero(ball[i] & ~covered); covered[new] = True; left = left - ball[:, new].sum(1)
    return chosen, covered.mean(), alone

r = lambda v, d=3: round(float(v), d)
def study(name, x, H, K, budgets, ks):
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    d = np.sqrt(np.maximum(2.0 - 2.0 * x @ x.T, 0.0)); np.fill_diagonal(d, 0.0)
    n = len(x); present = lambda idx: int((H[idx].sum(0) > 0).sum())
    near = np.sort(d + 9 * np.eye(n), 1)[:, 0]
    print('RADIUS', json.dumps(dict(data=name, kind='nearest', n=n, q10=r(np.quantile(near, .1)), median=r(np.median(near)), q90=r(np.quantile(near, .9)))), flush=True)
    labels = {(k, s): kmeans_labels(x, k, s)[0] for k in ks for s in range(5)}
    def row(kind, delta, s, **kw):
        ball = d <= delta; size = ball.sum(1); lab = labels[K, s]
        out = dict(data=name, kind=kind, seed=s, delta=r(delta, 4), ball=r(size.mean()), max_ball=int(size.max()), single=r((size == 1).mean()),
                   purity=r(1 - (ball & (lab[None] != lab[:, None])).any(1).mean()), **kw)
        for b in budgets:
            idx, cov, alone = greedy(ball, b, s)
            out[f'b{b}'] = dict(covered=r(cov), alone=int(alone), classes=present(idx), chosen_ball=r(size[idx].mean(), 2))
        print('RADIUS', json.dumps(out), flush=True)
        return ball
    for s in range(5):
        dl = probcover_delta(d, labels[K, s]); ball = row('rule', dl, s)
        for b in budgets:
            assert sorted(probcover(x, b, s, n_classes=K)) == sorted(greedy(ball, b, s)[0])
        for a in (.99, .9, .8, .5):
            row('alpha', probcover_delta(d, labels[K, s], a), s, alpha=a)
        for k in ks:
            dk = probcover_delta(d, labels[k, s])
            print('RADIUS', json.dumps(dict(data=name, kind='K', seed=s, K=k, delta=r(dk, 4), ball=r((d <= dk).sum(1).mean()))), flush=True)
    for dl in np.arange(.2, 1.21, .1):
        for s in range(5):
            row('grid', dl, s)
    for b in budgets:
        for s in range(5):
            idx = np.random.default_rng(1000 + s).choice(n, b, replace=False)
            print('RADIUS', json.dumps(dict(data=name, kind='random', seed=s, budget=b, classes=present(idx))), flush=True)

def hist(p):
    m = json.load(open(f'{p}/meta.json')); return class_histograms(p, m['num_classes'], m.get('ignore_index', 255))
H = hist(SUN); print(H.shape, flush=True)
study('sunrgbd-dino', np.load(f'{SUNC}/feats_dino.npz')['feat'], H, 19, (45, 224), (5, 10, 19, 37))
sh(f'python {CODE}/features_dino.py --data {NYU} --out /tmp/nyu/feats_dino.npz')
sh(f'python {CODE}/complementarity.py --data {NYU} --split train --out /tmp/nyu/labelfree_train.npz')
H = hist(NYU); print(H.shape, flush=True)
study('nyuv2-dino', np.load('/tmp/nyu/feats_dino.npz')['feat'], H, 10, (40, 80, 199), (5, 10, 20, 40))
study('nyuv2-imagenet', np.load('/tmp/nyu/labelfree_train.npz')['feat_imagenet'], H, 40, (40, 80, 199), (5, 10, 20, 40))
print(f'===== DONE in {(time.time() - T0) / 60:.0f} min =====')
