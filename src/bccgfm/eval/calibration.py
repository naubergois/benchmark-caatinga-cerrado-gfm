"""Calibração: Expected Calibration Error (Guo et al., 2017) e tabela de confiabilidade, por bioma/estrato."""
from __future__ import annotations

import numpy as np
import pandas as pd


def reliability_table(p, y, n_bins=15, w=None):
    p = np.asarray(p, float).ravel(); y = np.asarray(y, float).ravel()
    w = np.ones_like(p) if w is None else np.asarray(w, float).ravel()
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rows.append(dict(bin=b, conf=np.average(p[m], weights=w[m]), acc=np.average(y[m], weights=w[m]), peso=w[m].sum()))
    return pd.DataFrame(rows)


def ece(p, y, n_bins=15, w=None):
    t = reliability_table(p, y, n_bins, w)
    return float((t.peso / t.peso.sum() * (t.conf - t.acc).abs()).sum()) if len(t) else np.nan


def ece_by_group(p, y, groups, **kw):
    g = np.asarray(groups)
    return {k: ece(np.asarray(p)[g == k], np.asarray(y)[g == k], **kw) for k in np.unique(g)}
