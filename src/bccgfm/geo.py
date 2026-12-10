"""Utilitários geográficos: zona UTM, caixas alinhadas à grade de 10 m, biomas e UFs (IBGE)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import geopandas as gpd
from pyproj import Transformer
from shapely.geometry import box

from .paths import AUX

IBGE_BIOMAS_URL = "https://geoftp.ibge.gov.br/informacoes_ambientais/estudos_ambientais/biomas/vetores/Biomas_250mil.zip"
IBGE_UF_URL = "https://geoftp.ibge.gov.br/organizacao_do_territorio/malhas_territoriais/malhas_municipais/municipio_2024/Brasil/BR_UF_2024.zip"


def utm_epsg(lon: float, lat: float) -> int:
    zone = int(math.floor((lon + 180) / 6) + 1)
    return (32600 if lat >= 0 else 32700) + zone


@dataclass
class Site:
    site_id: str
    state: str
    biome: str
    lon: float
    lat: float
    size_m: int = 10240  # 10,24 km = 1024 px de 10 m = 4x4 chips de 256

    @property
    def epsg(self) -> int:
        return utm_epsg(self.lon, self.lat)

    def bounds_utm(self, res: int = 10) -> tuple[float, float, float, float]:
        t = Transformer.from_crs(4326, self.epsg, always_xy=True)
        x, y = t.transform(self.lon, self.lat)
        half = self.size_m / 2
        snap = lambda v: round(v / res) * res
        return (snap(x - half), snap(y - half), snap(x - half) + self.size_m, snap(y - half) + self.size_m)

    def bounds_wgs84(self) -> tuple[float, float, float, float]:
        t = Transformer.from_crs(self.epsg, 4326, always_xy=True)
        x0, y0, x1, y1 = self.bounds_utm()
        xs, ys = zip(*[t.transform(x, y) for x, y in [(x0, y0), (x0, y1), (x1, y0), (x1, y1)]])
        return (min(xs), min(ys), max(xs), max(ys))


def load_ibge_layers():
    """Carrega UFs e biomas do IBGE (baixados por scripts/download_aux.sh)."""
    uf = gpd.read_file(AUX / "uf" / "BR_UF_2024.shp").to_crs(4326)
    bi = gpd.read_file(AUX / "biomas" / "lm_bioma_250.shp").to_crs(4326)
    return uf, bi


def biome_of(geom_wgs84, biomas: gpd.GeoDataFrame) -> str:
    """Bioma de maior área de interseção com a geometria."""
    g = gpd.GeoDataFrame(geometry=[geom_wgs84], crs=4326).to_crs(5880)
    b = biomas.to_crs(5880)
    inter = gpd.overlay(g, b, how="intersection")
    if inter.empty:
        return "desconhecido"
    inter["a"] = inter.area
    return str(inter.sort_values("a").iloc[-1]["Bioma"])


def wgs84_box(bounds):
    return box(*bounds)
