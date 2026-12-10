"""Acordo INTRA-intérprete (mesma pessoa, reinterpretação cega de 15%): concordância e kappa de Cohen.
Limitação declarada: não substitui acordo INTER-intérpretes."""
from __future__ import annotations

import numpy as np


def cohen_kappa(a, b):
    a = np.asarray(a).astype(int); b = np.asarray(b).astype(int)
    po = (a == b).mean()
    cats = np.union1d(a, b)
    pe = sum((a == k).mean() * (b == k).mean() for k in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def agreement_report(a, b, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed); a = np.asarray(a); b = np.asarray(b); n = len(a)
    ks = [cohen_kappa(a[i], b[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    return {"n": n, "concordancia": float((a == b).mean()), "kappa": cohen_kappa(a, b),
            "kappa_ic95": (float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5)))}
