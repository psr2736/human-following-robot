"""
"Is this person ME?"

Two small pieces:

  Embedder          a pretrained image network (YOLOv8n-cls, trained on
                    ImageNet) with its last layer removed.  It turns a picture
                    of a person into a list of 1280 numbers describing what
                    they look like (clothes, colours, build, shapes).
                    Pictures of the same person give nearby lists.

  IdentityModel     a tiny classifier trained on YOUR 200 photos (plus some
                    photos of other people) that turns that list of numbers
                    into a score between 0 and 1: how likely it is you.

"""

import numpy as np
import cv2

import config as C


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class Embedder:
    def __init__(self, path=None, threads=C.ORT_THREADS):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(path or C.EMBED_MODEL_ONNX), opts,
                                         providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    @staticmethod
    def preprocess(crop_bgr):
        img = cv2.resize(crop_bgr, (C.EMBED_W, C.EMBED_H), interpolation=cv2.INTER_AREA)
        x = img[:, :, ::-1].astype(np.float32) / 255.0
        return x.transpose(2, 0, 1)

    def embed(self, crops):
        """list of BGR crops -> (N, D) array, each row length 1."""
        if len(crops) == 0:
            return np.zeros((0, 1280), np.float32)
        x = np.stack([self.preprocess(c) for c in crops]).astype(np.float32)
        e = self.sess.run(None, {self.inp: x})[0]
        e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-8)
        return e.astype(np.float32)


class IdentityModel:
    def __init__(self, path=None):
        d = np.load(str(path or C.IDENTITY_MODEL), allow_pickle=False)
        self.mode = str(d["mode"])
        self.mean, self.std = d["mean"], d["std"]
        self.w, self.b = d["w"], float(d["b"])
        self.centroid = d["centroid"]
        self.oc_thr, self.oc_scale = float(d["oc_thr"]), float(d["oc_scale"])
        self.thr = float(d["thr"])                     # chosen accept threshold

    def p_embedding(self, emb):
        """emb: (N, D) -> (N,) score in [0, 1]."""
        if self.mode == "logreg":
            z = (emb - self.mean) / self.std
            return _sigmoid(z @ self.w + self.b)
        cos = emb @ self.centroid                      # one-class fallback
        return _sigmoid((cos - self.oc_thr) * self.oc_scale)

    def score(self, emb, crops=None):
        """Final 'it is me' score for each person (crops: unused, kept for callers)."""
        return self.p_embedding(emb)
