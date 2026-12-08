#!/usr/bin/env python3
"""
Teach the robot what YOU look like.

    python train_identity.py

What happens, in plain terms
  1. Every crop of you (and of other people) is run through the embedder:
     picture -> 1280 numbers.
  2. Each crop is also turned into several "made-up" variations
     (augment.py: farther away, blurrier, darker...), so 200 photos behave like
     a couple of thousand.
  3. A logistic regression is trained: it learns one weight per number so that
     weighted_sum(numbers) is high for you and low for others.
  4. A threshold is picked on photos the training never saw (held back in
     blocks of consecutive shots, so near-identical neighbours can't leak in).
  5. Everything is saved in models/identity.npz - plain numbers, no framework.
"""

import argparse
import time

import cv2
import numpy as np

import config as C
from augment import augment
from identity import Embedder
from progress import progress


def load_crops(folder):
    files = sorted(list(folder.glob("*.jpg")))
    return files, [cv2.imread(str(f)) for f in files]


def block_split(n, block=10, every=5):
    """Hold back every 5th block of 10 consecutive shots for validation."""
    val = np.zeros(n, bool)
    for i in range(n):
        if (i // block) % every == every - 1:
            val[i] = True
    return val


def source_split(files, frac=0.25, seed=0):
    """Split crops by the photo they came from (crops of the same photo stay together)."""
    stems = sorted({f.name.split("__")[0] for f in files})
    rng = np.random.default_rng(seed)
    val_stems = set(rng.choice(stems, size=max(int(len(stems) * frac), 1), replace=False))
    return np.array([f.name.split("__")[0] in val_stems for f in files])


def embed_all(emb, crops, batch=32, label="describing pictures"):
    out = []
    starts = range(0, len(crops), batch)
    for i in progress(starts, label, total=len(starts)):
        out.append(emb.embed(crops[i:i + batch]))
    return np.concatenate(out) if out else np.zeros((0, 1280), np.float32)


def make_set(crops, k_aug, rng, keep_original=True):
    imgs = list(crops) if keep_original else []
    for c in crops:
        for _ in range(k_aug):
            imgs.append(augment(c, rng))
    return imgs


def auc(pos, neg):
    """Probability that a random 'me' scores above a random 'other' (1 = perfect)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit_logreg(X, y, l2=1.0, steps=500, lr=0.05, seed=0):
    """Plain numpy logistic regression with Adam and balanced class weights."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w = rng.normal(0, 0.01, d)
    b = 0.0
    wp = 0.5 / max(y.mean(), 1e-6)
    wn = 0.5 / max(1 - y.mean(), 1e-6)
    sw = np.where(y > 0.5, wp, wn)
    sw = sw / sw.mean()
    m = np.zeros(d + 1)
    v = np.zeros(d + 1)
    for t in range(1, steps + 1):
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = (p - y) * sw
        gw = X.T @ g / n + l2 * w / n
        gb = g.mean()
        grad = np.concatenate([gw, [gb]])
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        step = lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        w -= step[:-1]
        b -= step[-1]
    return w, float(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", type=int, default=8, help="made-up variations per photo of you")
    ap.add_argument("--aug-neg", type=int, default=4, help="... per photo of others")
    ap.add_argument("--l2", type=float, default=30.0)
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    me_files, me = load_crops(C.CROPS / "me")
    ot_files, ot = load_crops(C.CROPS / "others")
    if len(me) < 20:
        raise SystemExit("Too few crops of you (run prepare_dataset.py first, need >= ~120).")
    print(f"crops: me={len(me)}  others={len(ot)}")

    t0 = time.time()
    emb = Embedder()

    # ------------------------------------------------ split
    me_val = block_split(len(me))
    ot_val = source_split(ot_files) if len(ot) >= 8 else np.zeros(len(ot), bool)
    me_tr = [c for c, v in zip(me, me_val) if not v]
    me_va = [c for c, v in zip(me, me_val) if v]
    ot_tr = [c for c, v in zip(ot, ot_val) if not v]
    ot_va = [c for c, v in zip(ot, ot_val) if v]
    print(f"train: me={len(me_tr)} others={len(ot_tr)}   validation: me={len(me_va)} others={len(ot_va)}")

    # ------------------------------------------------ embeddings
    Xp = embed_all(emb, make_set(me_tr, args.aug, rng), label="you (training)")
    Xn = embed_all(emb, make_set(ot_tr, args.aug_neg, rng), label="others (training)") if ot_tr \
        else np.zeros((0, Xp.shape[1]), np.float32)
    # validation: untouched crops AND a hard version (far / blurry / dark)
    Vp = embed_all(emb, me_va + [augment(c, rng) for c in me_va for _ in range(2)], label="you (checking)")
    Vn = embed_all(emb, ot_va + [augment(c, rng) for c in ot_va for _ in range(2)], label="others (checking)") \
        if ot_va else np.zeros((0, Xp.shape[1]), np.float32)
    print(f"embedded {len(Xp) + len(Xn) + len(Vp) + len(Vn)} pictures in {time.time() - t0:.0f} s")

    # ------------------------------------------------ one-class fallback numbers
    centroid = Xp.mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    cos_p = Xp @ centroid
    oc_thr = float(np.percentile(cos_p, 5))
    oc_scale = float(np.log(19.0) / max(cos_p.mean() - oc_thr, 1e-3))

    # ------------------------------------------------ classifier
    mode = "logreg" if len(Xn) >= 30 else "oneclass"
    mean = np.concatenate([Xp, Xn]).mean(axis=0)
    std = np.concatenate([Xp, Xn]).std(axis=0) + 1e-3
    w = np.zeros(Xp.shape[1])
    b = 0.0
    if mode == "logreg":
        X = (np.concatenate([Xp, Xn]) - mean) / std
        y = np.concatenate([np.ones(len(Xp)), np.zeros(len(Xn))])
        w, b = fit_logreg(X, y, l2=args.l2, seed=args.seed)
    else:
        print("\n  ! fewer than 30 training crops of OTHER people: using the weaker one-class mode\n"
              "    (similarity to your photos only).  Add photos to dataset/others/ for much\n"
              "    better 'is it me?' decisions.\n")

    def p_of(E):
        if len(E) == 0:
            return np.zeros(0)
        if mode == "logreg":
            z = ((E - mean) / std) @ w + b
        else:
            z = ((E @ centroid) - oc_thr) * oc_scale
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    # ------------------------------------------------ evaluation + threshold
    pv, nv = p_of(Vp), p_of(Vn)
    thr = float(np.quantile(pv, 1.0 - args.target_recall)) if len(pv) else 0.5
    thr = float(np.clip(thr, 0.35, 0.90))
    print("\nResults on photos the training never saw:")
    print(f"  chosen accept threshold      {thr:.2f}")
    if len(pv):
        print(f"  you recognised (recall)      {np.mean(pv >= thr):.1%}   of {len(pv)}")
    if len(nv):
        print(f"  strangers wrongly accepted   {np.mean(nv >= thr):.1%}   of {len(nv)}")
        print(f"  separation (AUC)             {auc(pv, nv):.3f}   (1.0 = perfect, 0.5 = guessing)")
    else:
        print("  (no validation photos of other people, so no false-accept figure)")

    C.MODELS.mkdir(exist_ok=True)
    np.savez(C.IDENTITY_MODEL, mode=mode, mean=mean.astype(np.float32), std=std.astype(np.float32),
             w=w.astype(np.float32), b=b, centroid=centroid.astype(np.float32),
             oc_thr=oc_thr, oc_scale=oc_scale, thr=thr)
    print(f"\nsaved {C.IDENTITY_MODEL}   (took {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
