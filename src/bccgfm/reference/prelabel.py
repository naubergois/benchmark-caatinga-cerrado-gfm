"""Pré-rotulagem automática por unidade: dNBR (probabilidade logística) + gancho GFM zero-shot.

Nada aqui é verdade: os pré-rótulos alimentam (i) a estratificação, (ii) a fila de revisão ativa e
(iii) os rótulos prata fora da amostra ouro. Na amostra ouro o intérprete NÃO vê pré-rótulos (cegamento).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

ZERO_SHOT_HOOKS: dict[str, Callable] = {}


def register_zero_shot(name: str):
    """Decorador: registra f(chip_post_6bandas_reflectancia[C,H,W]) -> prob_queimado[H,W]."""
    def deco(fn):
        ZERO_SHOT_HOOKS[name] = fn
        return fn
    return deco


def nbr(nir, swir2):
    nir = np.asarray(nir, "float32"); swir2 = np.asarray(swir2, "float32")
    return (nir - swir2) / (nir + swir2 + 1e-6)


def dnbr_prob(dnbr, center: float = 0.15, scale: float = 0.04):
    """Converte dNBR em pseudo-probabilidade (logística). center/scale a calibrar só com dados de TREINO."""
    return 1.0 / (1.0 + np.exp(-(np.asarray(dnbr, float) - center) / scale))


def unit_mean(arr2d, rows, cols, half: int = 1):
    """Média de uma janela (2*half+1)^2 em torno de (row, col) para cada unidade."""
    out = np.full(len(rows), np.nan)
    H, W = arr2d.shape
    for i, (r, c) in enumerate(zip(rows, cols)):
        r0, r1, c0, c1 = max(0, r - half), min(H, r + half + 1), max(0, c - half), min(W, c + half + 1)
        out[i] = np.nanmean(arr2d[r0:r1, c0:c1])
    return out
