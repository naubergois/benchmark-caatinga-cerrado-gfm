"""MCD64A1 v061 (MODIS, 500 m, mensal) — PRODUTO AVALIADO.

Fonte sem login: coleção `modis-64A1-061` no Microsoft Planetary Computer (COGs de Burn_Date).
Alternativas: NASA Earthdata/LP DAAC (exige login Earthdata) ou GEE `MODIS/061/MCD64A1` (exige conta GEE).
Burn_Date: 0 = não queimado, -1/-2 = não mapeado/água, 1..366 = dia juliano da queima.
"""
from __future__ import annotations

from .sentinel2 import open_catalog


def search(bbox_wgs84, datetime: str):
    cat = open_catalog("pc")
    return list(cat.search(collections=["modis-64A1-061"], bbox=list(bbox_wgs84), datetime=datetime).items())


def load_burn_date(items, bounds_utm, epsg: int, res: int = 10):
    """Reprojeta Burn_Date (vizinho mais próximo) para o grid de 10 m do sítio; um passo por mês."""
    from odc.stac import load
    from odc.geo.geobox import GeoBox
    from odc.geo import CRS
    gbox = GeoBox.from_bbox(bounds_utm, crs=CRS(f"EPSG:{epsg}"), resolution=res)
    ds = load(items, bands=["Burn_Date"], geobox=gbox, resampling="nearest", groupby="time")
    return ds["Burn_Date"]
