"""Seleciona 1 sítio piloto de ~10x10 km por estado (MA, PI, CE), set-out/2024.

Critério do PILOTO (não do benchmark): célula de 0,1° com mais focos VIIRS S-NPP em set-out/2024
dentro do estado e do bioma-alvo, só para garantir cicatrizes visíveis no teste de pipeline.
O benchmark final usará amostragem probabilística estratificada INCLUINDO células sem foco
(ver PROTOCOLO.md §4); os focos aqui servem apenas para escolher onde testar o download.
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.geo import Site, load_ibge_layers, biome_of, wgs84_box  # noqa: E402
from bccgfm.paths import RAW, SITES  # noqa: E402

TARGET = {"MA": "Cerrado", "PI": "Caatinga", "CE": "Caatinga"}

uf, bi = load_ibge_layers()
df = pd.read_csv(RAW / "firms" / "viirs-snpp_2024_Brazil.csv", parse_dates=["acq_date"])
df = df[(df.acq_date >= "2024-09-01") & (df.acq_date <= "2024-10-31") & (df.confidence != "l")]
pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs=4326)
pts = gpd.sjoin(pts, uf[uf.SIGLA_UF.isin(TARGET)][["SIGLA_UF", "geometry"]], predicate="within").drop(columns="index_right")
pts = gpd.sjoin(pts, bi[["Bioma", "geometry"]], predicate="within").drop(columns="index_right")

feats = []
for st, biome in TARGET.items():
    p = pts[(pts.SIGLA_UF == st) & (pts.Bioma == biome)].copy()
    p["cx"] = np.floor(p.longitude / 0.1) * 0.1 + 0.05
    p["cy"] = np.floor(p.latitude / 0.1) * 0.1 + 0.05
    top = p.groupby(["cx", "cy"]).size().sort_values(ascending=False)
    chosen = None
    for (cx, cy), n in top.items():
        s = Site(f"pilot_{st.lower()}_2024", st, biome, round(cx, 4), round(cy, 4))
        g = wgs84_box(s.bounds_wgs84())
        # exige o quadrado inteiro dentro do estado e do bioma-alvo
        if uf[uf.SIGLA_UF == st].geometry.iloc[0].contains(g) and biome_of(g, bi) == biome and \
           bi[bi.Bioma == biome].geometry.iloc[0].contains(g):
            chosen = (s, int(n)); break
    s, n = chosen
    print(st, biome, s.lon, s.lat, "focos VIIRS set-out/2024 na célula:", n, "EPSG", s.epsg)
    feats.append({"type": "Feature", "geometry": wgs84_box(s.bounds_wgs84()).__geo_interface__,
                  "properties": {"site_id": s.site_id, "state": st, "biome": biome, "lon": s.lon, "lat": s.lat,
                                 "epsg": s.epsg, "size_m": s.size_m, "bounds_utm": s.bounds_utm(),
                                 "viirs_sep_oct_2024": n, "criterio": "piloto: celula 0.1 grau com mais focos VIIRS"}})

out = SITES / "pilot_sites.geojson"
out.write_text(json.dumps({"type": "FeatureCollection", "features": feats}, indent=1, ensure_ascii=False))
print("->", out)
