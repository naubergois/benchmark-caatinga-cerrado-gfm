"""Chips 256x256 a 10 m (S2 L2A pré/pós + AlphaEarth do ano) em torno das unidades OURO e de um
SUBCONJUNTO LIMITADO do pool prata (teto de disco; ver data/README.md). Retomável e em paralelo.

Saídas: data/chips/benchmark/<unit_id>/{s2_pre.tif, s2_post.tif, aef_<ano>.tif}  (gitignored)
        data/interim/chips_log/<unit_id>.json (metadados: datas, cenas, offset, frações válidas)
Uso: python scripts/build_unit_chips.py [--silver-cap 1400] [--workers 8] [--only-gold]
"""
import argparse
import json
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.acquisition.alphaearth import get_index  # noqa: E402
from bccgfm.acquisition.alphaearth_sourcecoop import https_vrt  # noqa: E402
from bccgfm.benchmark.unit_chips import BANDS, chip_geometry, pick_scene  # noqa: E402
from bccgfm.data.chips import write_tif  # noqa: E402
from bccgfm.paths import CHIPS, DATA, INTERIM  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--silver-cap", type=int, default=1400)
ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only-gold", action="store_true")
ap.add_argument("--only-silver", action="store_true")
ap.add_argument("--no-aef", action="store_true"); ap.add_argument("--seed", type=int, default=20261212)
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
ref = DATA / "reference" / "benchmark"
gold = pd.read_csv(ref / "sample_master.csv")
silver = pd.read_parquet(ref / "pool_prata.parquet")

# --- seleção do subconjunto prata com chip: cota igual por estrato (mín. entre cota e disponível), aleatória,
#     sem chips que se sobreponham a chips ouro (qualquer ano)
sel_f = ref / "prata_chips_selecionados.csv"
if sel_f.exists():
    sel = pd.read_csv(sel_f)
else:
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 5880, always_xy=True)
    gx, gy = tr.transform(gold.lon.to_numpy(), gold.lat.to_numpy())
    sx, sy = tr.transform(silver.lon.to_numpy(), silver.lat.to_numpy())
    from scipy.spatial import cKDTree
    d, _ = cKDTree(np.c_[gx, gy]).query(np.c_[sx, sy], p=np.inf)
    cand = silver[d > 2600].copy()
    rng = np.random.default_rng(a.seed)
    strata = sorted(cand.stratum.unique()); quota = a.silver_cap // len(strata)
    picks = []
    for h in strata:
        g = cand[cand.stratum == h]
        picks.append(g.sample(n=min(quota, len(g)), random_state=int(rng.integers(1e9))))
    sel = pd.concat(picks)
    rest = cand.drop(sel.index)
    if len(sel) < a.silver_cap:
        sel = pd.concat([sel, rest.sample(n=min(a.silver_cap - len(sel), len(rest)), random_state=a.seed)])
    sel = sel[["unit_id", "stratum", "year", "lon", "lat"]]
    sel.to_csv(sel_f, index=False)
units = gold[["unit_id", "year", "lon", "lat"]].assign(papel="ouro")
if a.only_silver:
    units = units.iloc[0:0]
if not a.only_gold:
    units = pd.concat([units, sel[["unit_id", "year", "lon", "lat"]].assign(papel="prata_chip")], ignore_index=True)

LOG = INTERIM / "chips_log"; LOG.mkdir(parents=True, exist_ok=True)
OUT = CHIPS / "benchmark"; OUT.mkdir(parents=True, exist_ok=True)
_idx_lock = threading.Lock(); _idx = {}


def aef_index():
    with _idx_lock:
        if "i" not in _idx:
            _idx["i"] = pd.read_parquet(get_index(), columns=["crs", "path", "year", "utm_west", "utm_south", "utm_east", "utm_north"])
        return _idx["i"]


def read_aef(year, epsg, b):
    x0, y0, x1, y1 = b
    idx = aef_index()
    t = idx[(idx.year == year) & (idx.crs == f"EPSG:{epsg}") & (idx.utm_west < x1) & (idx.utm_east > x0)
            & (idx.utm_south < y1) & (idx.utm_north > y0)]
    out = np.full((64, 256, 256), -128, dtype="int8")
    dst_t = from_bounds(x0, y0, x1, y1, 256, 256)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES", GDAL_HTTP_MAX_RETRY="4",
                      GDAL_HTTP_RETRY_DELAY="5"):
        for p in t.path:
            with rasterio.open("/vsicurl/" + https_vrt(p)) as src:
                with WarpedVRT(src, crs=f"EPSG:{epsg}", transform=dst_t, width=256, height=256,
                               resampling=Resampling.nearest, nodata=-128) as vrt:
                    arr = vrt.read()
            m = arr[0] != -128
            out[:, m] = arr[:, m]
    return out, len(t)


def job(r):
    lf = LOG / f"{r.unit_id}.json"
    if lf.exists():
        st = json.loads(lf.read_text())
        if st.get("status") == "ok" or (st.get("status") == "falha" and st.get("tentativas", 0) >= 2):
            return "skip", r.unit_id
    t0 = time.time()
    epsg, b = chip_geometry(r.lon, r.lat)
    d = OUT / r.unit_id
    meta = {"unit_id": r.unit_id, "papel": r.papel, "year": int(r.year), "epsg": epsg, "bounds_utm": b,
            "lon": r.lon, "lat": r.lat, "center_px": [128, 128], "plot_px": [[127, 130], [127, 130]]}
    try:
        for tag in ("pre", "post"):
            if (d / f"s2_{tag}.tif").exists() and lf.exists() and f"s2_{tag}" in json.loads(lf.read_text()):
                meta[f"s2_{tag}"] = json.loads(lf.read_text())[f"s2_{tag}"]; continue
            try:
                s = pick_scene(int(r.year), tag, epsg, b, provider="pc")
            except Exception:  # noqa: BLE001
                s = pick_scene(int(r.year), tag, epsg, b, provider="es")
            write_tif(d / f"s2_{tag}.tif", s.pop("arr"), b, epsg, nodata=0, descriptions=BANDS)
            with rasterio.open(d / f"s2_{tag}.tif", "r+") as dst:
                dst.update_tags(date=s["date"], boa_offset=s["boa_offset"], items=",".join(s["items"]))
            meta[f"s2_{tag}"] = s
        if not a.no_aef:
            aef, nt = read_aef(int(r.year), epsg, b)
            write_tif(d / f"aef_{int(r.year)}.tif", aef, b, epsg, nodata=-128, descriptions=[f"A{i:02d}" for i in range(64)])
            meta["aef"] = {"tiles": nt, "valid_frac": float((aef[0] != -128).mean())}
        meta["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        prev = json.loads(lf.read_text()).get("tentativas", 0) if lf.exists() else 0
        meta.update(status="falha", erro=str(e)[:300], tentativas=prev + 1, tb=traceback.format_exc()[-600:])
    meta["segundos"] = round(time.time() - t0, 1)
    lf.write_text(json.dumps(meta, default=str))
    return meta["status"], r.unit_id


if a.limit:
    units = units.head(a.limit)
print(len(units), "chips (ouro primeiro)", flush=True)
with ThreadPoolExecutor(a.workers) as ex:
    fs = [ex.submit(job, r) for r in units.itertuples()]
    for i, f in enumerate(as_completed(fs), 1):
        st, uid = f.result()
        if st != "skip" or i % 200 == 0:
            print(f"[{i}/{len(units)}] {st} {uid}", flush=True)
