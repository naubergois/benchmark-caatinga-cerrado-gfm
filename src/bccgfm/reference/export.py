"""Exportação para QGIS (GeoPackage) e Collect Earth (CSV com id, YCoordinate, XCoordinate)."""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

BLIND_COLS = ["unit_id", "lon", "lat", "site_id", "date_pre", "date_post"]
INTERP_COLS = ["ref_queimado", "confianca_1a3", "data_aprox_fogo", "cobertura", "obs", "intérprete", "data_interp"]


def to_gpkg(df: pd.DataFrame, path: Path, layer: str, crs=4326):
    # GPKG não diferencia maiúsculas: N_h e n_h colidiriam
    df = df.rename(columns={"N_h": "N_pop_h", "n_h": "n_amostra_h"})
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs=crs)
    g.to_file(path, layer=layer, driver="GPKG")
    return path


def interpreter_sheet(df: pd.DataFrame, id_col: str = "unit_id") -> pd.DataFrame:
    """Planilha CEGA: só id, coordenadas e datas S2. Sem estrato, peso ou pré-rótulo."""
    cols = [c for c in BLIND_COLS if c in df]
    s = df[cols].copy()
    if id_col != "unit_id":
        s.insert(0, id_col, df[id_col]); s = s.drop(columns=["unit_id"], errors="ignore")
    for c in INTERP_COLS:
        s[c] = ""
    return s


def collect_earth_csv(df: pd.DataFrame, path: Path, id_col: str = "unit_id"):
    ce = pd.DataFrame({"id": df[id_col], "YCoordinate": df.lat, "XCoordinate": df.lon})
    for c in ("date_pre", "date_post", "site_id"):
        if c in df:
            ce[c] = df[c]
    ce.to_csv(path, index=False)
    return path
