"""Sentinel-2 L2A via STAC gratuito (Microsoft Planetary Computer; fallback AWS Earth Search).

Sem nuvem paga: leitura direta de COGs públicos com assinatura SAS anônima do Planetary Computer.
"""
from __future__ import annotations

import numpy as np
import pystac_client
import xarray as xr

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
ES_STAC = "https://earth-search.aws.element84.com/v1"

# Bandas L2A usadas no benchmark (todas reamostradas para 10 m).
S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
# Subconjunto HLS-like esperado pelo Prithvi-EO-2.0: Blue, Green, Red, NIR narrow, SWIR1, SWIR2
PRITHVI_BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]
# Mapeamento de nomes para o Earth Search (nomes longos)
ES_NAMES = {"B02": "blue", "B03": "green", "B04": "red", "B05": "rededge1", "B06": "rededge2",
            "B07": "rededge3", "B08": "nir", "B8A": "nir08", "B11": "swir16", "B12": "swir22", "SCL": "scl"}


def open_catalog(provider: str = "pc"):
    if provider == "pc":
        import planetary_computer as pc
        return pystac_client.Client.open(PC_STAC, modifier=pc.sign_inplace)
    return pystac_client.Client.open(ES_STAC)


def search(bbox_wgs84, datetime: str, max_cloud: float = 30, provider: str = "pc"):
    cat = open_catalog(provider)
    s = cat.search(collections=["sentinel-2-l2a"], bbox=list(bbox_wgs84), datetime=datetime,
                   query={"eo:cloud_cover": {"lt": max_cloud}})
    return sorted(s.items(), key=lambda it: it.properties.get("eo:cloud_cover", 100))


def best_date_items(items):
    """Agrupa por data de aquisição e devolve os itens da data com menor nuvem média (mosaico de tiles)."""
    by_date: dict[str, list] = {}
    for it in items:
        by_date.setdefault(it.datetime.date().isoformat(), []).append(it)
    if not by_date:
        return None, []
    date = min(by_date, key=lambda d: np.mean([i.properties.get("eo:cloud_cover", 100) for i in by_date[d]]))
    return date, by_date[date]


def load_cube(items, bounds_utm, epsg: int, bands=None, res: int = 10, provider: str = "pc") -> xr.Dataset:
    """Carrega as bandas no grid UTM exato do sítio (odc-stac)."""
    from odc.stac import load
    bands = list(bands or (S2_BANDS + ["SCL"]))
    if provider != "pc":
        bands = [ES_NAMES[b] for b in bands]
    x0, y0, x1, y1 = bounds_utm
    from odc.geo.geobox import GeoBox
    from odc.geo import CRS
    gbox = GeoBox.from_bbox((x0, y0, x1, y1), crs=CRS(f"EPSG:{epsg}"), resolution=res)
    ds = load(items, bands=bands, geobox=gbox, groupby="solar_day", resampling={"SCL": "nearest", "*": "bilinear"},
              dtype="uint16", nodata=0)
    return ds.isel(time=0) if "time" in ds.dims else ds


def nbr(ds: xr.Dataset) -> xr.DataArray:
    """NBR com o offset de +1000 do processing baseline >= 04.00 (L2A de 2022+) removido."""
    nir = ds["B8A"].astype("float32"); sw = ds["B12"].astype("float32")
    off = 1000.0
    nir = (nir - off) / 10000.0; sw = (sw - off) / 10000.0
    return (nir - sw) / (nir + sw + 1e-6)
