"""Atributos de cada unidade sorteada (ouro + pool prata) na escala da UNIDADE (30 m), via EE (só pontos):
MapBiomas Fogo mensal/anual, MCD64A1 (dia da queima na estação), MapBiomas cobertura (y-1) e dNBR S2 do
plot (média 10 m num quadrado de 30 m, composições medianas pré 1/jun-15/jul e pós 15/out-30/nov, Cloud Score+).
PRODUTOS AVALIADOS: estes valores alimentam pré-rótulos e avaliação de produtos, nunca a referência.
Saída: data/interim/units/attrs_<ano>.parquet (retomável). Uso: python scripts/extract_unit_attrs_gee.py
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.acquisition.mapbiomas_fogo import init_ee  # noqa: E402
from bccgfm.paths import DATA, INTERIM  # noqa: E402

init_ee()
import ee  # noqa: E402

from bccgfm.benchmark.gee_strata import MB_FIRE, POST_WIN, PRE_WIN, SEASON, grid, landuse, s2_nbr  # noqa: E402

MB_ANNUAL = MB_FIRE.replace("monthly", "annual")
ref = DATA / "reference" / "benchmark"
gold = pd.read_csv(ref / "sample_master.csv")
silver = pd.read_parquet(ref / "pool_prata.parquet")
U = pd.concat([gold[["unit_id", "lon", "lat", "year"]], silver[["unit_id", "lon", "lat", "year"]]], ignore_index=True)
OUT = INTERIM / "units"; OUT.mkdir(parents=True, exist_ok=True)
CHUNK = 1500


def cat_image(year):
    y = str(year)
    mbm = ee.Image(MB_FIRE).select(f"burned_monthly_{year}").unmask(0).rename("mb_month")
    mba = ee.Image(MB_ANNUAL).select(f"burned_area_{year}").unmask(0).rename("mb_annual")
    mcd = (ee.ImageCollection("MODIS/061/MCD64A1").filterDate(f"{y}-{SEASON[0]}", f"{y}-{SEASON[1]}")
           .select("BurnDate").max().unmask(0).rename("mcd_doy"))
    lu, lulc = landuse(year)
    return ee.Image.cat([mbm, mba, mcd.reproject(grid()), lu, lulc]).toInt16()


def spec_image(year):
    y = str(year)
    pre = s2_nbr(f"{y}-{PRE_WIN[0]}", f"{y}-{PRE_WIN[1]}").rename("nbr_pre30")
    post = s2_nbr(f"{y}-{POST_WIN[0]}", f"{y}-{POST_WIN[1]}").rename("nbr_post30")
    return ee.Image.cat([pre, post, pre.subtract(post).rename("dnbr30")])


def run_chunk(year, df, i):
    f = OUT / f"attrs_{year}_{i:03d}.parquet"
    if f.exists():
        return f
    pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"unit_id": r.unit_id}) for r in df.itertuples()])
    sq = pts.map(lambda ft: ft.setGeometry(ft.geometry().buffer(15).bounds()))
    for att in range(4):
        try:
            a = cat_image(year).reduceRegions(pts, ee.Reducer.first(), crs=grid(), tileScale=4).getInfo()
            b = spec_image(year).reduceRegions(sq, ee.Reducer.mean(), scale=10, tileScale=4).getInfo()
            break
        except Exception as e:  # noqa: BLE001
            if att == 3:
                print("FALHA", year, i, str(e)[:200], flush=True); return None
            time.sleep(30 * (att + 1))
    A = pd.DataFrame([x["properties"] for x in a["features"]])
    B = pd.DataFrame([x["properties"] for x in b["features"]])
    m = A.merge(B, on="unit_id", how="outer"); m["year"] = year
    m.to_parquet(f); print("ok", f.name, len(m), flush=True)
    return f


jobs = []
for year, g in U.groupby("year"):
    g = g.reset_index(drop=True)
    for i in range(0, len(g), CHUNK):
        jobs.append((int(year), g.iloc[i:i + CHUNK], i // CHUNK))
print(len(U), "unidades;", len(jobs), "lotes", flush=True)
with ThreadPoolExecutor(6) as ex:
    list(ex.map(lambda j: run_chunk(*j), jobs))
parts = [pd.read_parquet(p) for p in sorted(OUT.glob("attrs_*_*.parquet"))]
pd.concat(parts, ignore_index=True).to_parquet(OUT / "attrs_all.parquet", index=False)
print("total", sum(len(p) for p in parts))
