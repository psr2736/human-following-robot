#!/usr/bin/env python3
"""
Learn your face for the lock-on face check (face.py).

    python train_face.py

Your face comes from:
    dataset/faces_me/     close-ups of your face (selfies are fine), any number
    dataset/me/           your body photos: those where exactly one face is
                          visible and big enough are used too
Other people's faces come from:
    dataset/faces_others/ close-ups of other people (lab-mates' face photos go here)
    dataset/others/       any photo of other people with visible faces

Nothing is trained in the usual sense: the face network is already trained on
600,000 people. This stores the 512 numbers of each of your faces and picks
the similarity threshold that keeps other people out. Writes models/face_ref.npz.

Speed: each photo is looked at once. Its result is cached in
models/face_cache.npz, so a re-run after adding photos only processes the
new ones. Progress bars show how far each folder has got.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

import config as C
from face import FaceID
from progress import progress

EXTS = ("*.jpg", "*.jpeg", "*.png")
MAX_SIDE = 1024          # photos are shrunk to this before looking for faces (faces stay >= ~70 px)
CACHE = C.FACE_REF.with_name("face_cache.npz")


def images(folder):
    folder = Path(folder)
    return sorted(p for e in EXTS for p in folder.glob(e)) if folder.exists() else []


def load(p, max_side=MAX_SIDE):
    img = cv2.imread(str(p))
    if img is None:
        return None
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def load_cache():
    if not CACHE.exists():
        return {}
    try:
        d = np.load(CACHE, allow_pickle=False)
        out, k = {}, 0
        for key, n in zip(d["keys"], d["counts"]):
            n = int(n)
            out[str(key)] = d["feats"][k:k + n]
            k += n
        return out
    except Exception:                       # unreadable cache: just start again
        return {}


def save_cache(cache):
    keys = list(cache)
    feats = [cache[k] for k in keys]
    np.savez(CACHE, keys=np.array(keys, dtype=str), counts=np.array([len(f) for f in feats], np.int32),
             feats=np.concatenate(feats) if any(len(f) for f in feats) else np.zeros((0, 512), np.float32))


def collect(fid, files, mode, label, cache, used):
    """mode 'largest': the biggest face per photo; 'single': only photos with
    exactly one face; 'all': every face. Photos seen before come from the cache."""
    feats, names, skipped = [], [], 0
    for p in progress(files, label):
        st = p.stat()
        key = f"{mode}|{p.resolve()}|{st.st_size}|{int(st.st_mtime)}|{MAX_SIDE}|{C.FACE_MIN_PX}"
        f = cache.get(key)
        if f is None:
            f = np.zeros((0, 512), np.float32)
            img = load(p)
            if img is not None:
                faces = fid.find(img, pad_retry=(mode != "single"))     # close-ups may fill the frame
                if mode == "single":
                    use = faces if len(faces) == 1 else []
                elif mode == "largest":
                    use = faces[:1]
                else:
                    use = faces
                if use:
                    f = fid.describe(img, use)
            cache[key] = f
        used.add(key)
        if len(f) == 0:
            skipped += 1
            continue
        feats.append(f)
        names += [p.name] * len(f)
    feats = np.concatenate(feats) if feats else np.zeros((0, 512), np.float32)
    return feats, names, skipped


def main():
    fid = FaceID(need_ref=False)
    cache, used, complete = load_cache(), set(), False
    print(f"{len(cache)} photos remembered from earlier runs; only new photos are processed.")
    try:
        me_close, n_close, sk1 = collect(fid, images(C.FACES_ME), "largest", "your faces", cache, used)
        me_body, n_body, sk2 = collect(fid, images(C.DATASET / "me"), "single", "your body photos", cache, used)
        ot_close, n_oc, sk3 = collect(fid, images(C.FACES_OTHERS), "all", "other faces", cache, used)
        ot_body, n_ob, sk4 = collect(fid, images(C.DATASET / "others"), "all", "other people's photos",
                                     cache, used)
        complete = True
    finally:        # keep the work done so far, even after Ctrl+C; drop deleted photos only after a full run
        save_cache({k: cache[k] for k in used} if complete else cache)
    me = np.concatenate([me_close, me_body])
    me_names = n_close + n_body
    others = np.concatenate([ot_close, ot_body])
    ot_names = n_oc + n_ob
    print(f"your face:   {len(me_close)} from faces_me/ (no face: {sk1}), "
          f"{len(me_body)} from me/ (no single clear face: {sk2})")
    print(f"other faces: {len(ot_close)} from faces_others/ (no face: {sk3}), {len(ot_body)} from others/")

    if len(me) < 8:
        sys.exit("\nToo few photos of your face (need 8 or more, 20+ is better).\n"
                 "Put close-ups of your face in dataset/faces_me/ and run this again.")

    # how much each of your faces looks like the REST of your faces (leave one out)
    s_me = me @ me.T
    np.fill_diagonal(s_me, -1.0)
    k = min(3, len(me) - 1)
    me_scores = np.sort(s_me, axis=1)[:, -k:].mean(axis=1)
    ot_scores = fid.similarity(others, me) if len(others) else np.zeros(0)

    # threshold: above every other person seen, with a margin; never below the floor
    thr = C.FACE_SIM_FLOOR
    if len(ot_scores):
        thr = max(thr, float(ot_scores.max()) + 0.05)
    thr = min(thr, 0.75)                    # beyond this, even your own faces fail

    acc_me = float((me_scores >= thr).mean())
    acc_ot = float((ot_scores >= thr).mean()) if len(ot_scores) else float("nan")
    print("\nResults (each of your faces against your other faces):")
    print(f"  accept threshold            {thr:.2f}")
    print(f"  your faces recognised       {100 * acc_me:5.1f}%   of {len(me)}")
    if len(ot_scores):
        print(f"  other faces wrongly accepted {100 * acc_ot:4.1f}%   of {len(others)}")
        print(f"  similarity: you {np.median(me_scores):.2f} (median), others {np.median(ot_scores):.2f} "
              f"(median), {ot_scores.max():.2f} (highest)")
    else:
        print("  ! no other people's faces: the threshold is the default floor. Put lab-mates'\n"
              "    face photos in dataset/faces_others/ to check it keeps them out.")
    if len(ot_scores) and ot_scores.max() > 0.5:
        worst = np.argsort(ot_scores)[::-1][:3]
        print("  ! these 'other' faces look a lot like you - check they are not photos of you:")
        for i in worst:
            if ot_scores[i] > 0.5:
                print(f"      {ot_names[i]}  ({ot_scores[i]:.2f})")
    low = np.argsort(me_scores)[:3]
    if me_scores[low[0]] < thr:
        print("  your least typical faces (blurred, turned away, or somebody else?):")
        for i in low:
            print(f"      {me_names[i]}  ({me_scores[i]:.2f})")

    C.FACE_REF.parent.mkdir(parents=True, exist_ok=True)
    np.savez(C.FACE_REF, feats=me, thr=np.float32(thr), n_me=len(me), n_others=len(others))
    print(f"\nsaved {C.FACE_REF}")
    print("Test it:  python tools/test_face.py            (camera)\n"
          "          python tools/test_face.py --source folder:dataset/faces_others")


if __name__ == "__main__":
    main()
