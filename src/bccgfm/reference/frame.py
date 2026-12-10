"""Constrói o quadro amostral (população de plots 30x30 m) de um sítio a partir dos rasters do piloto.

Cada unidade guarda as EVIDÊNCIAS automáticas usadas só para estratificar e pré-rotular:
dNBR médio do plot, voto MCD64A1, voto MapBiomas (NaN se indisponível), voto FireCCI (NaN se não baixado),
distância ao foco FIRMS mais próximo (VIIRS+MODIS, intervalo pré->pós).
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.spatial import cKDTree

from ..paths import INTERIM
from .prelabel import dnbr_prob
from .strata import STRATA, stratum_codes

PLOT = 3  # 3x3 pixels de 10 m


def _read(p: Path):
    with rasterio.open(p) as s:
        return s.read(1), s.transform


def site_frame(site: dict, firms_radius_m: float = 1000.0) -> pd.DataFrame:
    sid = site["site_id"]; sdir = INTERIM / "pilot" / sid; epsg = site["epsg"]
    dnbr, T = _read(sdir / "dnbr_diagnostico.tif")
    H, W = dnbr.shape
    mcd_p = sdir / "mcd64a1_burned_pre_post.tif"
    mcd = _read(mcd_p)[0].astype(float) if mcd_p.exists() else np.full((H, W), np.nan)
    mb_p = sdir / "mapbiomas_monthly.tif"
    mb = _read(mb_p)[0].astype(float) if mb_p.exists() else np.full((H, W), np.nan)
    cci = np.full((H, W), np.nan)  # FireCCI51/FireCCIS311: aquisição pendente (ver data/README.md)
    # plots não sobrepostos: centros em (1,1), (1,4), ...
    rr, cc = np.meshgrid(np.arange(1, H - 1, PLOT), np.arange(1, W - 1, PLOT), indexing="ij")
    rr, cc = rr.ravel(), cc.ravel()
    k = np.ones((PLOT, PLOT)) / PLOT**2
    def plot_mean(a):
        a = np.nan_to_num(a.astype(float), nan=np.nan)
        out = np.zeros(len(rr))
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                out += a[rr + dr, cc + dc] / 9.0
        return out
    xs, ys = rasterio.transform.xy(T, rr, cc)
    xs, ys = np.asarray(xs), np.asarray(ys)
    pts = []
    for name in ("viirs_snpp", "modis"):
        f = sdir / f"firms_{name}_pre_post.geojson"
        if f.exists():
            g = gpd.read_file(f).to_crs(epsg); pts.append(np.c_[g.geometry.x, g.geometry.y])
    if pts:
        P = np.vstack(pts); dist = cKDTree(P).query(np.c_[xs, ys])[0]
    else:
        dist = np.full(len(xs), np.inf)
    lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(xs, ys)
    d = pd.DataFrame({"site_id": sid, "state": site["state"], "biome": site["biome"], "row": rr, "col": cc,
                      "x": xs, "y": ys, "epsg": epsg, "lon": lon, "lat": lat,
                      "dnbr": plot_mean(dnbr), "mcd64a1": np.round(plot_mean(mcd)),
                      "mapbiomas": plot_mean(mb), "firecci": plot_mean(cci), "firms_dist_m": dist})
    d["mapbiomas"] = np.round(d["mapbiomas"])
    d["firms_near"] = d.firms_dist_m <= firms_radius_m
    code = stratum_codes([d.mcd64a1.to_numpy(), d.mapbiomas.to_numpy(), d.firecci.to_numpy()],
                         d.firms_near.to_numpy(), d.dnbr.to_numpy())
    d["evidencia"] = [STRATA[i] for i in code]
    d["stratum"] = d.biome + "|" + d.evidencia
    d["p_dnbr"] = dnbr_prob(d.dnbr)
    return d
