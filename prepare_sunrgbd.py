"""Turn SUN RGB-D (Song et al., CVPR 2015) into the same simple image folders as prepare_nyuv2.py.

All 1,449 NYU Depth V2 images are left out, so this is a separate test from our NYUv2 experiments:
5,285 - 795 = 4,490 training and 5,050 - 654 = 4,396 test images, 37 classes.

Input : the copies made by Ankur Handa (Imperial College), extracted into --src; the official SUNRGBD.zip was offline
        (error 500) on 2026-12-28:
          <src>/rgb_train, rgb_test      https://www.doc.ic.ac.uk/~ahanda/SUNRGBD-{train,test}_images.tgz
          <src>/depth_train, depth_test  https://www.doc.ic.ac.uk/~ahanda/sunrgb_{train,test}_depth.tgz
        and a clone of github.com/ankurhanda/sunrgbd-meta-data: the official train/test image lists and the 37-class
        label maps extracted from the SUN RGB-D toolbox (labels 1-5050 = test list, 5051-10335 = train list)
Output: <out>/{train,test}/{rgb,depth,label}/0000.png ... and <out>/meta.json, read by dataset.py unchanged

Formats (640x480, same as NYUv2)
  rgb   : 8-bit RGB png, bilinear resize
  depth : 16-bit png in millimetres, capped at 8 m as in the SUN RGB-D toolbox; nearest resize. The source stores
          millimetres x 8 (the toolbox's 3-bit shift), not the "metres x 10,000" its README states: on the NYUv2
          frames, source / our NYUv2 millimetres = 7.97
  label : 8-bit png, 0..36, 255 = unlabelled (0 in the source); nearest resize

Checked on 2026-12-28 for all sensors: every image, depth map and label map has the same size; label edges coincide with
image and depth edges (and do not when shifted by one image); on 122 NYUv2 frames the labels agree with our own NYUv2
copy on 99.9% of pixels.

  python prepare_sunrgbd.py --src raw --meta sunrgbd-meta-data --out data/sunrgbd
"""
import argparse
import glob
import json
import os
import re
import shutil
import tarfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

IGNORE, SIZE, MAX_MM = 255, (640, 480), 8000
NAMES = ("wall floor cabinet bed chair sofa table door window bookshelf picture counter blinds desk shelves curtain "
         "dresser pillow mirror floor_mat clothes ceiling books fridge tv paper towel shower_curtain box whiteboard "
         "person night_stand toilet sink lamp bathtub bag").split()
N_TEST, N_TRAIN = 5050, 5285


def read_list(meta, name):
    with open(os.path.join(meta, name)) as fh:
        return [re.sub("/+", "/", line.strip()) for line in fh if line.strip()]


def low_bits(path):
    """Share of pixels whose lowest 3 bits are 2..7. The toolbox rotates bits, so in its files these bits hold only the
    overflow beyond 8.19 m (0 or 1). Anything else means the values were interpolated and are plain mm x 8."""
    return float(((np.array(Image.open(path)) & 7) > 1).mean())


def convert(job):
    """One image. Returns (depth sum, sum of squares, pixel count) for the depth statistics."""
    i, rgb_path, depth_path, label_path, out, rotated = job
    rgb = Image.open(rgb_path).convert("RGB")
    raw = np.array(Image.open(depth_path)).astype(np.uint16)
    mm = (raw >> 3) | (raw << 13) if rotated else np.round(raw / 8.0)
    depth = Image.fromarray(np.minimum(mm, MAX_MM).astype(np.uint16))
    label = np.array(Image.open(label_path))
    if not rgb.size == depth.size == label.shape[::-1]:
        raise RuntimeError(f"size mismatch {rgb_path}: rgb {rgb.size} depth {depth.size} label {label.shape[::-1]}")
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


def numbered(folder):
    """{image number: path} for img-000001.jpg / 1.png style files, at any depth under folder."""
    files = [p for p in glob.glob(os.path.join(folder, "**", "*"), recursive=True) if p.endswith((".jpg", ".png"))]
    return {int(re.search(r"(\d+)\.\w+$", p)[1]): p for p in files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="only the first N images per split (testing)")
    args = ap.parse_args()

    lists = {"test": read_list(args.meta, "sunrgbd_testing_images.txt"),
             "train": read_list(args.meta, "sunrgbd_training_images.txt")}
    assert (len(lists["test"]), len(lists["train"])) == (N_TEST, N_TRAIN)
    lab_dir = os.path.join(args.out, "_labels37")
    os.makedirs(lab_dir, exist_ok=True)
    with tarfile.open(os.path.join(args.meta, "sunrgbd_train_test_labels.tar.gz")) as t:
        t.extractall(lab_dir, filter="data")

    jobs, meta_ids, nyu = {}, {}, 0
    for split, offset in (("train", N_TEST), ("test", 0)):
        out = os.path.join(args.out, split)
        for sub in ("rgb", "depth", "label"):
            os.makedirs(os.path.join(out, sub), exist_ok=True)
        rgb = numbered(os.path.join(args.src, f"rgb_{split}"))
        depth = numbered(os.path.join(args.src, f"depth_{split}"))
        assert set(rgb) == set(depth) == set(range(1, len(lists[split]) + 1)), split
        jobs[split], meta_ids[split] = [], []
        for k, name in enumerate(lists[split], 1):
            if "/NYUdata/" in name:
                nyu += 1
            elif not args.limit or len(jobs[split]) < args.limit:
                label = os.path.join(lab_dir, f"img-{offset + k:06d}.png")
                jobs[split].append([len(jobs[split]), rgb[k], depth[k], label, out])
                meta_ids[split].append(name)
    assert nyu == 1449, nyu
    print({s: len(j) for s, j in jobs.items()}, "images after leaving out", nyu, "NYUv2 images", flush=True)

    stats = np.zeros(3)
    with ProcessPoolExecutor(args.workers) as ex:
        sample = [j[2] for s in jobs for j in jobs[s][::20]]
        share = float(np.mean(list(ex.map(low_bits, sample))))
        rotated = share < 0.01
        print(f"depth coding: low bits 2..7 in {share * 100:.2f}% of pixels ({len(sample)} images), so decode as",
              "rotated bits (toolbox)" if rotated else "mm x 8", flush=True)
        for split in ("train", "test"):
            for n, r in enumerate(ex.map(convert, [j + [rotated] for j in jobs[split]], chunksize=16)):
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
    shutil.rmtree(lab_dir)
    print(f"done: depth mean {mean:.2f} m, std {meta['depth_std_m']:.2f} m, written to {args.out}")


if __name__ == "__main__":
    main()
