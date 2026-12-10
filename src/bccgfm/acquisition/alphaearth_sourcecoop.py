"""Leitura de AlphaEarth (anual) do espelho público da Source Cooperative para o grid de um sítio."""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT

from .alphaearth import get_index


def https_vrt(s3_path: str) -> str:
    p = s3_path.replace("s3://us-west-2.opendata.source.coop/", "https://data.source.coop/")
    return p[:-5] + ".vrt" if p.endswith(".tiff") else p


def tiles_for(year: int, epsg: int, bounds_utm) -> pd.DataFrame:
    idx = pd.read_parquet(get_index(), columns=["crs", "path", "year", "utm_west", "utm_south", "utm_east", "utm_north"])
    x0, y0, x1, y1 = bounds_utm
    return idx[(idx.year == year) & (idx.crs == f"EPSG:{epsg}") & (idx.utm_west < x1) & (idx.utm_east > x0)
               & (idx.utm_south < y1) & (idx.utm_north > y0)]


def read_site(year: int, epsg: int, bounds_utm, res: int = 10) -> np.ndarray:
    """Devolve int8 (64, H, W) no grid do sítio; -128 = sem dado. Mosaica tiles se necessário."""
    x0, y0, x1, y1 = bounds_utm
    w, h = int((x1 - x0) / res), int((y1 - y0) / res)
    dst_t = from_bounds(x0, y0, x1, y1, w, h)
    out = np.full((64, h, w), -128, dtype="int8")
    tiles = tiles_for(year, epsg, bounds_utm)
    if tiles.empty:
        raise RuntimeError(f"Sem tiles AlphaEarth {year} EPSG:{epsg} para o sítio")
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES"):
        for p in tiles.path:
            with rasterio.open("/vsicurl/" + https_vrt(p)) as src:
                with WarpedVRT(src, crs=f"EPSG:{epsg}", transform=dst_t, width=w, height=h,
                               resampling=Resampling.nearest, nodata=-128) as vrt:
                    a = vrt.read()
            m = a[0] != -128
            out[:, m] = a[:, m]
    return out
