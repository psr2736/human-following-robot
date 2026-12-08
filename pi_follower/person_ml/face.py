"""
Face check: "is this face mine?" - an optional extra for locking on.

The body model (identity.py) recognises you from behind, which is what the
robot sees while following. Faces are only usable when you turn round and
look at the camera from about 1 m: further away a face is too few pixels
wide, and from a camera 20 cm off the floor you would be seen from far
below. So the robot uses this only at lock-on (see ../behaviour.py).

Three steps per face:

  find      YuNet (OpenCV's face detector) gives a box and five points:
            both eyes, nose tip, both mouth corners.
  align     the five points are moved onto fixed positions in a 112x112
            picture (rotate + scale + shift), so every face is upright
            and the same size.
  describe  a MobileFaceNet trained on 600,000 people (InsightFace
            "w600k_mbf") turns the aligned face into 512 numbers. Two
            pictures of the same face give similar numbers; cosine
            similarity measures how similar (1 = identical).

train_face.py stores your faces' numbers in models/face_ref.npz with a
threshold chosen from your photos and other people's.
"""

import cv2
import numpy as np

import config as C

# Where the five points go in the 112x112 aligned face (the standard ArcFace layout):
# right eye, left eye (as seen in the picture: left to right), nose, mouth corners.
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


def _ort_session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class FaceID:
    """Find, align and describe faces; compare them with yours (if trained)."""

    def __init__(self, threads=2, need_ref=True, score_thr=0.7):
        for p in (C.FACE_DET_MODEL, C.FACE_REC_MODEL):
            if not p.exists():
                raise FileNotFoundError(f"face model missing: {p}")
        self.det = cv2.FaceDetectorYN.create(str(C.FACE_DET_MODEL), "", (320, 320),
                                             score_thr, 0.3, 50)
        self.rec = _ort_session(C.FACE_REC_MODEL, threads)
        self.inp = self.rec.get_inputs()[0].name
        self.ref = None
        self.thr = None
        if C.FACE_REF.exists():
            d = np.load(C.FACE_REF)
            self.ref = d["feats"].astype(np.float32)
            self.thr = float(d["thr"])
        elif need_ref:
            raise FileNotFoundError(f"{C.FACE_REF} not found: run train_face.py first")

    # ------------------------------------------------------------- find
    def find(self, img_bgr, min_px=C.FACE_MIN_PX, pad_retry=False):
        """Faces in the picture, biggest first. Each row: x, y, w, h, the five
        points (x, y) x 5, score - in img_bgr's pixels.
        pad_retry: for close-up photos. A face that fills the whole picture is
        often missed, so if none is found, try again with a grey border round it."""
        faces = self._detect(img_bgr, min_px)
        if faces or not pad_retry:
            return faces
        h, w = img_bgr.shape[:2]
        ph, pw = h // 2, w // 2
        padded = cv2.copyMakeBorder(img_bgr, ph, ph, pw, pw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        faces = self._detect(padded, min_px)
        for f in faces:                      # back to the original picture's pixels
            f[0:14:2] -= pw
            f[1:14:2] -= ph
        return faces

    def _detect(self, img_bgr, min_px):
        h, w = img_bgr.shape[:2]
        if h < 20 or w < 20:
            return []
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(img_bgr)
        if faces is None:
            return []
        faces = [f.copy() for f in faces if f[2] >= min_px]
        return sorted(faces, key=lambda f: -f[2] * f[3])

    # ------------------------------------------------------------- align + describe
    @staticmethod
    def align(img_bgr, face):
        src = np.asarray(face[4:14], np.float32).reshape(5, 2)
        M, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST, method=cv2.LMEDS)
        if M is None:
            return None
        return cv2.warpAffine(img_bgr, M, (112, 112), borderValue=(0, 0, 0))

    def describe(self, img_bgr, faces):
        """512 numbers per face (length 1), shape (n, 512)."""
        out = []
        for f in faces:                                  # the model takes one face at a time
            a = self.align(img_bgr, f)
            if a is None:
                out.append(np.zeros(512, np.float32))
                continue
            blob = cv2.dnn.blobFromImage(a, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
            v = self.rec.run(None, {self.inp: blob})[0][0].astype(np.float32)
            out.append(v / (np.linalg.norm(v) + 1e-9))
        return np.array(out, np.float32).reshape(-1, 512)

    # ------------------------------------------------------------- compare
    def similarity(self, feats, ref=None):
        """How much each face looks like you: the mean cosine similarity to
        your 3 closest reference faces (one lucky match is not enough)."""
        ref = self.ref if ref is None else ref
        if ref is None or len(ref) == 0 or len(feats) == 0:
            return np.zeros(len(feats), np.float32)
        s = feats @ ref.T
        k = min(3, s.shape[1])
        return np.sort(s, axis=1)[:, -k:].mean(axis=1)

    def check(self, img_bgr, box=None, others=(), min_px=C.FACE_MIN_PX):
        """The face belonging to one person (box = x1, y1, x2, y2 in img_bgr's
        pixels; None = the biggest face in the whole picture). others: the
        other people's boxes, so a neighbour's face inside a wide box is not
        taken for this person's. Returns (similarity, (x, y, w, h)) or None."""
        H, W = img_bgr.shape[:2]
        if box is None:
            faces = self.find(img_bgr, min_px)
            if not faces:
                return None
            f = faces[0]
            return float(self.similarity(self.describe(img_bgr, [f]))[0]), tuple(f[:4])
        x1, y1, x2, y2 = box
        bw, bh, bcx = x2 - x1, y2 - y1, 0.5 * (x1 + x2)
        ox, oy = int(max(x1, 0)), int(max(y1 - 0.1 * bh, 0))
        ex, ey = int(min(x2, W)), int(min(y1 + 0.7 * bh, H))      # the face is in the top part
        sub = img_bgr[oy:ey, ox:ex]
        best, best_off = None, None
        for f in self.find(sub, min_px):
            fcx, fcy = f[0] + ox + f[2] / 2, f[1] + oy + f[3] / 2
            if not (x1 + 0.2 * bw <= fcx <= x2 - 0.2 * bw and fcy <= y1 + 0.6 * bh):
                continue                                          # not where this person's head is
            off = abs(fcx - bcx) / bw
            if any(o[0] <= fcx <= o[2] and o[1] <= fcy <= o[3]
                   and abs(fcx - 0.5 * (o[0] + o[2])) / max(o[2] - o[0], 1) < off for o in others):
                continue                                          # sits more centrally in someone else's box
            if best is None or off < best_off:
                best, best_off = f, off
        if best is None:
            return None
        sim = float(self.similarity(self.describe(sub, [best]))[0])
        return sim, (best[0] + ox, best[1] + oy, best[2], best[3])

    def is_me(self, sim):
        return self.thr is not None and sim >= self.thr
