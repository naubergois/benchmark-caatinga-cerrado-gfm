"""AlphaEarth Foundations — embeddings anuais de 64 dimensões a 10 m (GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL).

Rotas:
1) GEE (oficial): ver `alphaearth_gee.js` / `export_gee()`; exige conta GEE.
2) Espelho público sem autenticação na Source Cooperative (Taylor Geospatial, CC-BY 4.0,
   "não suportado oficialmente pelo Google"): COGs por ano/zona UTM + VRTs que corrigem a
   orientação "bottom-up". Atribuição obrigatória: "The AlphaEarth Foundations Satellite
   Embedding dataset is produced by Google and Google DeepMind."
Valores int8; -128 = máscara. Dequantização (README do dataset): v = sign(q) * (|q|/127.5)^2.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..paths import RAW

INDEX_URL = "https://data.source.coop/tge-labs/aef/v1/annual/aef_index.parquet"
GEE_COLLECTION = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"


def get_index(out: Path | None = None) -> Path:
    import requests
    out = out or (RAW / "alphaearth" / "aef_index.parquet"); out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        with requests.get(INDEX_URL, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(out, "wb") as f:
                for c in r.iter_content(1 << 20):
                    f.write(c)
    return out


def dequantize(q: np.ndarray) -> np.ndarray:
    q = q.astype("float32")
    v = np.sign(q) * (np.abs(q) / 127.5) ** 2
    v[q == -128] = np.nan
    return v


def export_gee(year: int, region_wgs84, out_tif: str, scale: int = 10):
    import ee
    import requests
    ee.Initialize()
    img = (ee.ImageCollection(GEE_COLLECTION).filterDate(f"{year}-01-01", f"{year+1}-01-01")
           .filterBounds(ee.Geometry.Rectangle(list(region_wgs84))).mosaic())
    url = img.getDownloadURL({"region": ee.Geometry.Rectangle(list(region_wgs84)), "scale": scale, "format": "GEO_TIFF"})
    r = requests.get(url, timeout=600); r.raise_for_status()
    Path(out_tif).write_bytes(r.content)
    return out_tif
