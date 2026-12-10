"""Pré-rotulagem automática (dNBR + GFM zero-shot opcional) para o POOL PRATA (fora da amostra ouro)
e, separadamente, para as unidades ouro (só para análise posterior; o intérprete não vê).

Uso: python scripts/prelabel_units.py --nome pilot --pool 6000 [--gfm prithvi_eo2_burnscars]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.paths import DATA, INTERIM, PILOT, ROOT  # noqa: E402
from bccgfm.reference.prelabel import ZERO_SHOT_HOOKS  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--nome", default="pilot"); ap.add_argument("--pool", type=int, default=6000)
ap.add_argument("--gfm", default=None, help="nome do gancho zero-shot (ex.: prithvi_eo2_burnscars)")
ap.add_argument("--dnbr-thr", type=float, default=0.10); ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
out = DATA / "reference" / a.nome
frame = pd.read_parquet(out / "quadro_amostral.parquet")
gold = pd.read_csv(out / "sample_master.csv")
key = ["site_id", "row", "col"]
frame = frame.merge(gold[key].assign(_g=1), on=key, how="left")
pool = frame[frame._g.isna()].drop(columns="_g").sample(n=min(a.pool, (frame._g.isna()).sum()), random_state=a.seed)
pool["papel"] = "prata_candidato"
units = pd.concat([gold.assign(papel="ouro"), pool], ignore_index=True)

units["v_dnbr"] = (units.dnbr >= a.dnbr_thr).astype(float)
units["v_mcd64a1"] = units.mcd64a1
units["v_mapbiomas"] = units.mapbiomas
units["v_firecci"] = units.firecci
units["v_firms"] = units.firms_near.astype(float)
units["p_gfm"] = np.nan; units["v_gfm"] = np.nan

if a.gfm:
    import bccgfm.models.prithvi_zero_shot  # noqa: F401  (registra o gancho)
    hook = ZERO_SHOT_HOOKS[a.gfm]
    man = pd.read_csv(PILOT / "manifest_pilot.csv")
    for _, ch in man.iterrows():
        with rasterio.open(ROOT / json.loads(ch.files)["s2_post"]) as s:
            nm = list(s.descriptions); arr = s.read()
        p = hook(np.stack([arr[nm.index(b)] for b in ["B02", "B03", "B04", "B8A", "B11", "B12"]]))
        r0 = int(ch.chip_id.split("_r")[1].split("c")[0]) * 256; c0 = int(ch.chip_id.split("c")[-1]) * 256
        m = (units.site_id == ch.site_id) & units.row.between(r0 + 1, r0 + 254) & units.col.between(c0 + 1, c0 + 254)
        rr = units.loc[m, "row"].to_numpy() - r0; cc = units.loc[m, "col"].to_numpy() - c0
        units.loc[m, "p_gfm"] = [p[r - 1:r + 2, c - 1:c + 2].mean() for r, c in zip(rr, cc)]
        print("GFM", ch.chip_id, int(m.sum()), "unidades")
    units["v_gfm"] = np.where(units.p_gfm.notna(), (units.p_gfm > 0.5).astype(float), np.nan)

units.to_parquet(out / "prerotulos.parquet", index=False)
cols = ["papel", "v_dnbr", "v_gfm", "v_mcd64a1", "v_mapbiomas", "v_firecci", "v_firms"]
print(units[cols].groupby("papel").agg(["count", "mean"]).T)
