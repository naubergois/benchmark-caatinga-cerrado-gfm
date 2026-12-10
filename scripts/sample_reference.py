"""Sorteia a amostra OURO estratificada (300-600 unidades) e exporta para QGIS/Collect Earth.

Saídas em data/reference/<nome>/:
  sample_master.gpkg/.csv   -> COM estrato, N_h, n_h, pi, peso (NÃO abrir durante a interpretação)
  interpretacao_cega.gpkg   -> SEM estrato/peso/pré-rótulo, ordem aleatória (para o intérprete)
  collect_earth.csv         -> id, YCoordinate, XCoordinate, datas
  estratos.csv              -> N_h, n_h, pi_h, peso, área do estrato (ha)
Uso: python scripts/sample_reference.py --n 450 --n-min 40 --nome pilot
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.paths import DATA, PILOT, SITES  # noqa: E402
from bccgfm.reference.export import collect_earth_csv, interpreter_sheet, to_gpkg  # noqa: E402
from bccgfm.reference.frame import site_frame  # noqa: E402
from bccgfm.reference.sampling import draw  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=450); ap.add_argument("--n-min", type=int, default=40)
ap.add_argument("--nome", default="pilot"); ap.add_argument("--seed", type=int, default=20261210)
a = ap.parse_args()
assert 300 <= a.n <= 600, "o protocolo fixa 300-600 unidades ouro"

sites = [f["properties"] for f in json.loads((SITES / "pilot_sites.geojson").read_text())["features"]]
man = pd.read_csv(PILOT / "manifest_pilot.csv")
dates = man.groupby("site_id")[["date_pre", "date_post"]].first()
frame = pd.concat([site_frame(s) for s in sites], ignore_index=True)
frame = frame.join(dates, on="site_id")
out = DATA / "reference" / a.nome; out.mkdir(parents=True, exist_ok=True)
frame.to_parquet(out / "quadro_amostral.parquet", index=False)  # população completa (gitignored)

gold, N_h, n_h = draw(frame, a.n, a.n_min, seed=a.seed)
gold["papel"] = "ouro"
tab = pd.DataFrame({"N_h": N_h}).join(pd.Series(n_h, name="n_h")).fillna(0)
tab["pi_h"] = tab.n_h / tab.N_h; tab["peso"] = tab.N_h / tab.n_h.replace(0, float("nan"))
tab["area_ha"] = tab.N_h * 0.09  # plot 30x30 m = 0,09 ha
tab.index.name = "stratum"; tab.to_csv(out / "estratos.csv")
gold.to_csv(out / "sample_master.csv", index=False)
to_gpkg(gold, out / "sample_master.gpkg", "ouro_master")
sheet = interpreter_sheet(gold)
to_gpkg(sheet, out / "interpretacao_cega.gpkg", "ouro_cego")
sheet.to_csv(out / "interpretacao_cega.csv", index=False)
collect_earth_csv(gold, out / "collect_earth.csv")
print(tab)
print("ouro:", len(gold), "->", out)
