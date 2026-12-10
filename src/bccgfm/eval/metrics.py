"""F1/IoU por pixel e por classe de tamanho de cicatriz; omissão e comissão com IC por bootstrap."""
from __future__ import annotations

import numpy as np

# Classes de tamanho (ha) do protocolo
SIZE_CLASSES_HA = [(0, 25, "<25"), (25, 250, "25-250"), (250, 1000, "250-1000"), (1000, np.inf, ">1000")]


def confusion(y_true, y_pred, w=None):
    y_true = np.asarray(y_true).astype(bool).ravel(); y_pred = np.asarray(y_pred).astype(bool).ravel()
    w = np.ones_like(y_true, float) if w is None else np.asarray(w, float).ravel()
    tp = w[y_true & y_pred].sum(); fp = w[~y_true & y_pred].sum(); fn = w[y_true & ~y_pred].sum(); tn = w[~y_true & ~y_pred].sum()
    return dict(tp=tp, fp=fp, fn=fn, tn=tn)


def f1_iou(y_true, y_pred, w=None):
    c = confusion(y_true, y_pred, w)
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else np.nan
    om = fn / (tp + fn) if (tp + fn) else np.nan       # erro de omissão = 1 - recall (produtor)
    co = fp / (tp + fp) if (tp + fp) else np.nan       # erro de comissão = 1 - precisão (usuário)
    return dict(f1=f1, iou=iou, omission=om, commission=co, **c)


def bootstrap_ci(y_true, y_pred, groups=None, n=1000, alpha=0.05, seed=0, w=None):
    """IC por bootstrap; reamostra por grupo (ex.: incêndio/bloco) quando `groups` é dado."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    w = np.ones(len(y_true)) if w is None else np.asarray(w, float)
    g = np.arange(len(y_true)) if groups is None else np.asarray(groups)
    ug = np.unique(g); idx_by = {k: np.where(g == k)[0] for k in ug}
    stats = []
    for _ in range(n):
        pick = np.concatenate([idx_by[k] for k in rng.choice(ug, len(ug), replace=True)])
        stats.append(f1_iou(y_true[pick], y_pred[pick], w[pick]))
    out = {}
    for k in ("f1", "iou", "omission", "commission"):
        v = np.array([s[k] for s in stats], float)
        out[k] = (np.nanpercentile(v, 100 * alpha / 2), np.nanpercentile(v, 100 * (1 - alpha / 2)))
    return out


def size_class(area_ha):
    for lo, hi, name in SIZE_CLASSES_HA:
        if lo <= area_ha < hi:
            return name
    return "na"


def per_size_class(y_true, y_pred, scar_area_ha, w=None):
    """Métricas por classe de tamanho da cicatriz de REFERÊNCIA (para FN/TP) ou predita (para FP sem referência)."""
    a = np.asarray(scar_area_ha, float)
    cls = np.array([size_class(v) if np.isfinite(v) else "nao_queimado" for v in a])
    res = {}
    for _, _, name in SIZE_CLASSES_HA:
        m = (cls == name) | (cls == "nao_queimado")
        res[name] = f1_iou(np.asarray(y_true)[m], np.asarray(y_pred)[m], None if w is None else np.asarray(w)[m])
    return res
