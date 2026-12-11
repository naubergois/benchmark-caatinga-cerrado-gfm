"""Evidências LOCAIS por unidade: FIRMS (VIIRS S-NPP + MODIS; distância ao foco mais próximo e contagem a
<= 1 km na estação 1/jul-30/nov) e FireCCI51 / FireCCIS311 (dia juliano JD e confiança CL no pixel).
PRODUTOS AVALIADOS. Saída: data/interim/units/local_evidence.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.paths import DATA, INTERIM, RAW  # noqa: E402

ref = DATA / "reference" / "benchmark"
gold = pd.read_csv(ref / "sample_master.csv")
silver = pd.read_parquet(ref / "pool_prata.parquet")
U = pd.concat([gold[["unit_id", "lon", "lat", "year"]], silver[["unit_id", "lon", "lat", "year"]]], ignore_index=True)
tr = Transformer.from_crs(4326, 5880, always_xy=True)
U["x"], U["y"] = tr.transform(U.lon.to_numpy(), U.lat.to_numpy())
out = []
for year, g in U.groupby("year"):
    g = g.copy()
    fs = []
    for sensor in ("viirs-snpp", "modis"):
        p = RAW / "firms" / "domain" / f"{sensor}_{year}.parquet"
        if p.exists():
            d = pd.read_parquet(p); d["sensor"] = sensor; fs.append(d)
    F = pd.concat(fs) if fs else pd.DataFrame(columns=["longitude", "latitude", "acq_date"])
    F = F[(F.acq_date >= f"{year}-07-01") & (F.acq_date <= f"{year}-11-30")]
    for sensor in ("viirs-snpp", "modis", "any"):
        S = F if sensor == "any" else F[F.sensor == sensor]
        col = sensor.replace("-", "_")
        if len(S):
            fx, fy = tr.transform(S.longitude.to_numpy(), S.latitude.to_numpy())
            tree = cKDTree(np.c_[fx, fy])
            dist = tree.query(np.c_[g.x, g.y])[0]
            cnt = np.array([len(v) for v in tree.query_ball_point(np.c_[g.x, g.y], 1000.0)])
        else:
            dist = np.full(len(g), np.inf); cnt = np.zeros(len(g), int)
        g[f"firms_{col}_dist_m"] = dist; g[f"firms_{col}_n1km"] = cnt
    for prod in ("FireCCI51", "FireCCIS311"):
        jd_any = np.zeros(len(g), int); cl_max = np.zeros(len(g), int); have = False
        for m in range(7, 12):
            pj = RAW / "firecci" / prod / f"{year}{m:02d}_JD.tif"
            pc = RAW / "firecci" / prod / f"{year}{m:02d}_CL.tif"
            if not pj.exists():
                continue
            have = True
            with rasterio.open(pj) as s:
                jd = np.array([v[0] for v in s.sample(zip(g.lon, g.lat))])
            with rasterio.open(pc) as s:
                cl = np.array([v[0] for v in s.sample(zip(g.lon, g.lat))])
            hit = jd > 0
            jd_any = np.where(hit & (jd_any == 0), jd, jd_any); cl_max = np.maximum(cl_max, np.where(hit, cl, 0))
        g[f"{prod.lower()}_jd"] = jd_any if have else np.nan
        g[f"{prod.lower()}_cl"] = cl_max if have else np.nan
    out.append(g)
R = pd.concat(out, ignore_index=True)
(INTERIM / "units").mkdir(parents=True, exist_ok=True)
R.drop(columns=["x", "y"]).to_parquet(INTERIM / "units" / "local_evidence.parquet", index=False)
print(R.groupby("year")[["firms_any_n1km", "firecci51_jd", "fireccis311_jd"]].agg(lambda s: float((s > 0).mean())))
