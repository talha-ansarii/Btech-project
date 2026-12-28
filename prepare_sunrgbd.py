"""Turn SUN RGB-D (Song et al., CVPR 2015) into the same simple image folders as prepare_nyuv2.py.

All 1,449 NYU Depth V2 images are left out, so this is a separate test from our NYUv2 experiments:
5,285 - 795 = 4,490 training and 5,050 - 654 = 4,396 test images, 37 classes.

Input : SUNRGBD.zip  (official, http://rgbd.cs.princeton.edu/data/SUNRGBD.zip)
        a clone of github.com/ankurhanda/sunrgbd-meta-data: the official train/test image lists and the 37-class
        label maps extracted from the SUN RGB-D toolbox (labels 1-5050 = test list, 5051-10335 = train list)
Output: <out>/{train,test}/{rgb,depth,label}/0000.png ... and <out>/meta.json, read by dataset.py unchanged

Formats (640x480, same as NYUv2)
  rgb   : 8-bit RGB png, bilinear resize
  depth : 16-bit png in millimetres. From depth_bfx (the filled depth), decoded as in the SUN RGB-D toolbox
          (rotate right by 3 bits) and capped at 8 m as the toolbox does; nearest resize
  label : 8-bit png, 0..36, 255 = unlabelled (0 in the source); nearest resize

--check N compares N label maps with the polygon annotation (seg.mat) stored next to each image in SUNRGBD.zip,
which proves that the label numbering and the image lists line up.

  python prepare_sunrgbd.py --zip SUNRGBD.zip --meta sunrgbd-meta-data --out data/sunrgbd --check 200
"""
import argparse
import io
import json
import os
import re
import tarfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

IGNORE, SIZE, MAX_MM = 255, (640, 480), 8000
NAMES = ("wall floor cabinet bed chair sofa table door window bookshelf picture counter blinds desk shelves curtain "
         "dresser pillow mirror floor_mat clothes ceiling books fridge tv paper towel shower_curtain box whiteboard "
         "person night_stand toilet sink lamp bathtub bag").split()
N_TEST, N_TRAIN = 5050, 5285
_zip = None


def read_list(meta, name):
    with open(os.path.join(meta, name)) as fh:
        return [re.sub("/+", "/", line.strip()) for line in fh if line.strip()]


def decode_depth(raw):
    """SUN RGB-D toolbox: bitor(bitshift(d, -3), bitshift(d, 13)) on uint16, giving millimetres."""
    raw = raw.astype(np.uint16)
    return np.minimum((raw >> 3) | (raw << 13), MAX_MM).astype(np.uint16)


def init(path):
    global _zip
    import zipfile
    _zip = zipfile.ZipFile(path)


def convert(job):
    """One image. Returns (depth sum, sum of squares, valid pixel count) for the depth statistics."""
    i, rgb_name, depth_name, label_path, out = job
    rgb = Image.open(io.BytesIO(_zip.read(rgb_name))).convert("RGB")
    depth = Image.fromarray(decode_depth(np.array(Image.open(io.BytesIO(_zip.read(depth_name))))))
    label = np.array(Image.open(label_path))
    if not rgb.size == depth.size == label.shape[::-1]:
        raise RuntimeError(f"size mismatch {rgb_name}: rgb {rgb.size} depth {depth.size} label {label.shape[::-1]}")
    if label.max() > len(NAMES):
        raise RuntimeError(f"unexpected label {label.max()} in {label_path}")
    label = Image.fromarray(np.where(label == 0, IGNORE, label - 1).astype(np.uint8))
    name = f"{i:04d}.png"
    depth = depth.resize(SIZE, Image.NEAREST)
    rgb.resize(SIZE, Image.BILINEAR).save(os.path.join(out, "rgb", name), compress_level=1)
    depth.save(os.path.join(out, "depth", name), compress_level=1)
    label.resize(SIZE, Image.NEAREST).save(os.path.join(out, "label", name))
    d = np.asarray(depth, dtype=np.float64) / 1000.0
    return d.sum(), (d ** 2).sum(), d.size


def agreement(job):
    """Share of the pixels that seg.mat calls wall/floor/bed/chair/table which the 37-class map calls the same."""
    import scipy.io as sio
    seg_name, label_path = job
    m = sio.loadmat(io.BytesIO(_zip.read(seg_name)))
    seg, names = m["seglabel"], [str(np.squeeze(n)) for n in np.ravel(m["names"])]
    label = np.array(Image.open(label_path))
    if seg.shape != label.shape:
        return 0, 0
    hit = total = 0
    for k, n in enumerate(names, 1):
        if n in ("wall", "floor", "bed", "chair", "table"):
            px = label[seg == k]
            hit += int((px == NAMES.index(n) + 1).sum()); total += px.size
    return hit, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", type=int, default=200, help="how many label maps to compare with seg.mat")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="only the first N images per split (testing)")
    args = ap.parse_args()
    import zipfile

    lists = {"test": read_list(args.meta, "sunrgbd_testing_images.txt"),
             "train": read_list(args.meta, "sunrgbd_training_images.txt")}
    assert (len(lists["test"]), len(lists["train"])) == (N_TEST, N_TRAIN)
    lab_dir = os.path.join(args.out, "_labels37")
    os.makedirs(lab_dir, exist_ok=True)
    with tarfile.open(os.path.join(args.meta, "sunrgbd_train_test_labels.tar.gz")) as t:
        t.extractall(lab_dir, filter="data")

    names = zipfile.ZipFile(args.zip).namelist()
    first_png = {}
    for n in names:
        if "/depth_bfx/" in n and n.endswith(".png"):
            first_png.setdefault(n.split("/depth_bfx/")[0], n)
    present = set(names)
    jobs, checks, meta_ids, nyu = {}, [], {}, 0
    for split, offset in (("train", N_TEST), ("test", 0)):
        out = os.path.join(args.out, split)
        for sub in ("rgb", "depth", "label"):
            os.makedirs(os.path.join(out, sub), exist_ok=True)
        jobs[split], meta_ids[split] = [], []
        for k, rgb in enumerate(lists[split]):
            if "/NYUdata/" in rgb:
                nyu += 1
                continue
            folder = rgb.split("/image/")[0]
            if args.limit and (len(jobs[split]) >= args.limit or rgb not in present):
                continue
            label = os.path.join(lab_dir, f"img-{offset + k + 1:06d}.png")
            jobs[split].append((len(jobs[split]), rgb, first_png[folder], label, out))
            meta_ids[split].append(rgb)
            checks.append((folder + "/seg.mat", label))
    assert nyu == 1449, nyu
    print({s: len(j) for s, j in jobs.items()}, "images after leaving out", nyu, "NYUv2 images", flush=True)

    stats = np.zeros(3)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.zip,)) as ex:
        if args.check:
            pick = np.random.default_rng(0).choice(len(checks), min(args.check, len(checks)), replace=False)
            good = np.array(list(ex.map(agreement, [checks[i] for i in pick])), dtype=np.int64).sum(0)
            bad = np.array(list(ex.map(agreement, [(checks[i][0], checks[(i + 1) % len(checks)][1]) for i in pick])),
                           dtype=np.int64).sum(0)
            share, shifted = good[0] / max(good[1], 1), bad[0] / max(bad[1], 1)
            print(f"label check on {len(pick)} images: {share * 100:.1f}% of wall/floor/bed/chair/table pixels agree with "
                  f"seg.mat ({shifted * 100:.1f}% when the labels are shifted by one image)", flush=True)
            assert share > 0.9 > shifted, "the label numbering does not match the image lists"
        for split in ("train", "test"):
            for n, r in enumerate(ex.map(convert, jobs[split], chunksize=16)):
                if split == "train":
                    stats += r
                if n % 1000 == 0:
                    print(f"{split}: {n}/{len(jobs[split])}", flush=True)
    mean = stats[0] / stats[2]
    meta = {"dataset": "SUN RGB-D without NYUv2", "num_classes": len(NAMES), "ignore_index": IGNORE, "class_names": NAMES,
            "depth_mean_m": float(mean), "depth_std_m": float(np.sqrt(stats[1] / stats[2] - mean ** 2)),
            "train_images": meta_ids["train"], "test_images": meta_ids["test"]}
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    import shutil
    shutil.rmtree(lab_dir)
    print(f"done: depth mean {mean:.2f} m, std {meta['depth_std_m']:.2f} m, written to {args.out}")


if __name__ == "__main__":
    main()
