"""Quadro amostral da Fase 2 no Earth Engine (servidor, gratuito, não comercial): para cada ano x tile de 1°,
(1) histograma EXATO de supercélulas de ~90 m por código de estrato (N por célula ano x tile x código) e
(2) uma pré-amostra aleatória estratificada de até K supercélulas por código (ee.Image.stratifiedSample).

A amostra final (ouro + pool prata) é sorteada localmente (scripts/draw_benchmark_sample.py) como
SRS sem reposição dentro de cada estrato h, distribuindo n_h pelas células (ano, tile) por hipergeométrica
multivariada com os N exatos; qualquer subamostra aleatória da pré-amostra de uma célula é SRS da célula.
Retomável: um JSON por (ano, tile) em data/interim/frame/. Uso: python scripts/build_frame_gee.py [--workers 8]
"""
import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.acquisition.mapbiomas_fogo import init_ee  # noqa: E402
from bccgfm.benchmark.domain import YEARS, tiles  # noqa: E402
from bccgfm.paths import INTERIM  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--k", type=int, default=250)
ap.add_argument("--years", default=",".join(map(str, YEARS))); ap.add_argument("--only", default=None)
a = ap.parse_args()
init_ee()
import ee  # noqa: E402

from bccgfm.benchmark.gee_strata import frame_proj, strata_image  # noqa: E402

OUT = INTERIM / "frame"; OUT.mkdir(parents=True, exist_ok=True)
TL = tiles()
if a.only:
    TL = [t for t in TL if t["tile_id"] == a.only]


def job(year, t):
    f = OUT / f"{year}_{t['tile_id']}.json"
    if f.exists():
        return "skip", f.name, 0
    t0 = time.time()
    img = strata_image(year); fp = frame_proj()
    reg = ee.Geometry.Rectangle(list(t["bounds"]), None, False)
    hist = img.select("code").reduceRegion(ee.Reducer.frequencyHistogram().unweighted(), reg, crs=fp,
                                           maxPixels=1e9, tileScale=4).get("code")
    seed = zlib.crc32(f"{year}_{t['tile_id']}".encode()) % 100000
    samp = img.stratifiedSample(numPoints=a.k, classBand="code", region=reg, projection=fp, seed=seed,
                                geometries=True, tileScale=4, dropNulls=True)
    for attempt in range(4):
        try:
            h = ee.Dictionary(hist).getInfo() if True else None
            url = samp.getDownloadURL(filetype="GeoJSON")
            r = requests.get(url, timeout=900); r.raise_for_status()
            js = r.json()
            break
        except Exception as e:  # noqa: BLE001
            err = str(e)[:300]
            if attempt == 3:
                return "FALHA", f.name + " " + err, time.time() - t0
            time.sleep(20 * (attempt + 1))
    feats = [{"lon": ft["geometry"]["coordinates"][0], "lat": ft["geometry"]["coordinates"][1], **ft["properties"]}
             for ft in js["features"]]
    f.write_text(json.dumps({"year": year, "tile_id": t["tile_id"], "bounds": t["bounds"], "seed": seed, "k": a.k,
                             "hist": h or {}, "sample": feats}))
    return "ok", f"{f.name} codes={len(h or {})} pts={len(feats)}", time.time() - t0


jobs = [(y, t) for y in map(int, a.years.split(",")) for t in TL]
print(len(jobs), "jobs", flush=True)
with ThreadPoolExecutor(a.workers) as ex:
    fs = [ex.submit(job, y, t) for y, t in jobs]
    for i, fu in enumerate(as_completed(fs), 1):
        st, msg, dt = fu.result()
        print(f"[{i}/{len(jobs)}] {st} {msg} {dt:.0f}s", flush=True)
