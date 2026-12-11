"""Domínio de estudo da Fase 2: UF (MA, PI, CE) x bioma (Cerrado, Caatinga), IBGE 1:250.000.

O domínio é a DEFINIÇÃO da população amostral: os polígonos UF∩bioma, simplificados com tolerância de
0,005° (~550 m) para caber numa requisição do Earth Engine, ficam versionados em
data/sites/dominio_estudo.geojson. A Amazônia maranhense fica FORA (o benchmark é Cerrado/Caatinga).
"""
from __future__ import annotations

import json

import geopandas as gpd

from ..paths import AUX, SITES

UFS = {"MA": 21, "PI": 22, "CE": 23}
BIOMES = {"Cerrado": 1, "Caatinga": 2}
YEARS = list(range(2019, 2026))
BBOX = (-48.8, -11.2, -37.2, -1.0)  # envelope do domínio (lon0, lat0, lon1, lat1)
DOMAIN_FILE = SITES / "dominio_estudo.geojson"
SIMPLIFY_DEG = 0.005


def build_domain(simplify: float = SIMPLIFY_DEG) -> gpd.GeoDataFrame:
    uf = gpd.read_file(AUX / "uf" / "BR_UF_2024.shp")
    bi = gpd.read_file(AUX / "biomas" / "lm_bioma_250.shp")
    uf = uf[uf.SIGLA_UF.isin(list(UFS))][["SIGLA_UF", "geometry"]].to_crs(4326)
    bi = bi[bi.Bioma.isin(list(BIOMES))][["Bioma", "geometry"]].to_crs(4326)
    x = gpd.overlay(uf, bi, how="intersection", keep_geom_type=True)
    x = x.dissolve(by=["SIGLA_UF", "Bioma"]).reset_index()
    x["geometry"] = x.geometry.simplify(simplify, preserve_topology=True).buffer(0)
    x["uf_code"] = x.SIGLA_UF.map(UFS); x["biome_code"] = x.Bioma.map(BIOMES)
    x["area_km2"] = x.to_crs(5880).area / 1e6
    x = x.rename(columns={"SIGLA_UF": "state", "Bioma": "biome"})
    return x[["state", "biome", "uf_code", "biome_code", "area_km2", "geometry"]]


def load_domain() -> gpd.GeoDataFrame:
    if not DOMAIN_FILE.exists():
        build_domain().to_file(DOMAIN_FILE, driver="GeoJSON")
    return gpd.read_file(DOMAIN_FILE)


def tiles(step: float = 1.0):
    """Grade de tiles de step graus que intersectam o domínio (para reduções no EE em pedaços)."""
    from shapely.geometry import box
    d = load_domain(); u = d.union_all()
    out = []
    lon0, lat0, lon1, lat1 = BBOX
    lat = lat0
    while lat < lat1:
        lon = lon0
        while lon < lon1:
            b = box(lon, lat, lon + step, lat + step)
            if b.intersects(u):
                out.append({"tile_id": f"t{lon:+07.2f}{lat:+06.2f}".replace(".", "p"), "bounds": (lon, lat, lon + step, lat + step)})
            lon += step
        lat += step
    return out


def ee_domain_image():
    """Imagem EE com bandas uf_code e biome_code (máscara = domínio)."""
    import ee
    d = load_domain()
    fc = ee.FeatureCollection(json.loads(d.to_json()))
    uf = fc.reduceToImage(["uf_code"], ee.Reducer.first()).rename("uf")
    bio = fc.reduceToImage(["biome_code"], ee.Reducer.first()).rename("biome")
    return uf.addBands(bio).toInt8()
