"""Quicklooks e rasters 8 bits para o intérprete (cor natural, falsa-cor SWIR, dNBR) a partir dos chips S2.

Escalas FIXAS (iguais em pré e pós, para comparar): cor natural B04/B03/B02 em 0-0,25 com gama 1/1,6;
falsa-cor SWIR B12/B8A/B04 em 0-0,60 / 0-0,60 / 0-0,35. dNBR em -0,2..0,6 (paleta RdYlGn invertida).
Nada de produto avaliado aparece aqui (cegamento): só imagem, plot e focos FIRMS (apoio previsto no protocolo).
"""
from __future__ import annotations

import numpy as np
import rasterio

from .unit_chips import BANDS

SCL_CLOUD = {3, 8, 9, 10}


def read_chip(path):
    with rasterio.open(path) as s:
        arr = s.read(); tags = s.tags(); prof = s.profile
    off = int(tags.get("boa_offset", 0))
    return arr, off, tags, prof


def refl(arr, off, band):
    a = arr[BANDS.index(band)].astype("float32")
    r = (a - off) / 10000.0
    r[arr[BANDS.index(band)] == 0] = np.nan
    return r


def rgb(arr, off, kind="tc"):
    if kind == "tc":
        bands, hi, gamma = ["B04", "B03", "B02"], [0.25, 0.25, 0.25], 1 / 1.6
    else:
        bands, hi, gamma = ["B12", "B8A", "B04"], [0.60, 0.60, 0.35], 1.0
    out = np.stack([np.clip(refl(arr, off, b) / h, 0, 1) for b, h in zip(bands, hi)], -1)
    out = np.nan_to_num(out, nan=0) ** gamma
    return (out * 255).astype("uint8")


def nbr(arr, off):
    n, s = refl(arr, off, "B8A"), refl(arr, off, "B12")
    return (n - s) / (n + s + 1e-6)


def cloud_mask(arr):
    return np.isin(arr[BANDS.index("SCL")], list(SCL_CLOUD))
