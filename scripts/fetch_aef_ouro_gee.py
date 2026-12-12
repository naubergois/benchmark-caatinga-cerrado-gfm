"""AlphaEarth 64-d (média do plot 3x3 de 10 m) para as 600 unidades OURO via Earth Engine (projeto não comercial,
nível Comunidade, sem billing). Alternativa rápida ao download por Source Cooperative (fetch_aef_ouro.py, ~40 s/unidade).
Coleção GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL; reduceRegions(mean) no polígono UTM do plot (mesmo da Fase 2/chips).
Valores em float (sem a quantização int8 da Source Cooperative usada no treino prata; diferença de quantização ~1e-3).
Saída: data/interim/aef_ouro_gee.parquet (unit_id, A00..A63). Retomável por (ano, zona UTM).
"""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from bccgfm.acquisition.mapbiomas_fogo import init_ee  # noqa: E402
from bccgfm.paths import DATA, INTERIM  # noqa: E402
import ee  # noqa: E402

init_ee()
OUT = INTERIM / "aef_ouro_gee.parquet"; PART = INTERIM / "aef_ouro_gee_partes"; PART.mkdir(exist_ok=True)
G = pd.read_csv(DATA / "reference" / "benchmark" / "sample_master.csv")
rows = []
for uid, yr in zip(G.unit_id, G.year):
    m = json.loads((INTERIM / "chips_log" / f"{uid}.json").read_text()); b = m["bounds_utm"]
    x0 = b[0] + 1270; y1 = b[3] - 1270
    rows.append((uid, int(yr), int(m["epsg"]), [x0, y1 - 30, x0 + 30, y1]))
df = pd.DataFrame(rows, columns=["unit_id", "year", "epsg", "box"])
bands = [f"A{i:02d}" for i in range(64)]
for (yr, epsg), g in df.groupby(["year", "epsg"]):
    pf = PART / f"{yr}_{epsg}.parquet"
    if pf.exists():
        continue
    proj = f"EPSG:{epsg}"
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Rectangle(bx, proj, False), {"unit_id": u}) for u, bx in zip(g.unit_id, g.box)])
    img = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").filterDate(f"{yr}-01-01", f"{yr + 1}-01-01").filterBounds(fc.geometry()).mosaic()
    img = img.select(img.bandNames(), bands)
    red = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=10, crs=proj).getInfo()
    out = pd.DataFrame([{**{"unit_id": f["properties"]["unit_id"]}, **{k: f["properties"].get(k) for k in bands}} for f in red["features"]])
    out.to_parquet(pf, index=False); print(yr, epsg, len(out), int(out[bands].notna().all(axis=1).sum()), flush=True)
A = pd.concat([pd.read_parquet(p) for p in PART.glob("*.parquet")]); A.to_parquet(OUT, index=False)
print("FIM", len(A), int(A[bands].notna().all(axis=1).sum()))
