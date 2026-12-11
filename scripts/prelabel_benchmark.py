"""Pré-rotulagem do POOL PRATA completo (Fase 2) + fila de revisão priorizada + rótulos prata.

Votos por unidade (todos PRODUTOS AVALIADOS ou heurísticas; NUNCA verdade; prata só treina):
  v_dnbr        dNBR do plot (S2, composições medianas pré/pós, EE) >= 0,20; p_dnbr = logística(centro 0,20, escala 0,05)
  v_mapbiomas   MapBiomas Fogo Col. 5.1 mensal: mês de queima em jul-nov do ano
  v_mcd64a1     MCD64A1: BurnDate em 1/jul-30/nov
  v_firecci     FireCCI51 (2019-2022): JD > 0 em jul-nov (NaN fora da cobertura)
  v_fireccis311 FireCCIS311 (2019-2024): JD > 0 em jul-nov (NaN em 2025)
  v_firms       foco VIIRS S-NPP/MODIS a <= 1 km em 1/jul-30/nov
  v_gfm         Prithvi-EO-2.0 BurnScars zero-shot no chip pós (só unidades com chip, se --gfm; senão NaN)
Fila: prioridade = 0,5 incerteza + 0,5 divergência (src/bccgfm/reference/review_queue.py), orçamento 300,
com auditoria aleatória de 10% do consenso limitada a 25% do orçamento. As unidades OURO não entram aqui.
Saídas em data/reference/benchmark/: prerotulos_prata.parquet, prata.parquet, fila_revisao.csv/.gpkg,
resumo_prerotulagem.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.paths import DATA, INTERIM  # noqa: E402
from bccgfm.reference.export import to_gpkg  # noqa: E402
from bccgfm.reference.prelabel import dnbr_prob  # noqa: E402
from bccgfm.reference.review_queue import build_queue  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--budget", type=int, default=300)
ap.add_argument("--dnbr-thr", type=float, default=0.20); ap.add_argument("--gfm", action="store_true")
a = ap.parse_args()
REF = DATA / "reference" / "benchmark"


def votes(df):
    d = df.copy()
    d["dnbr"] = d.dnbr30
    d["p_dnbr"] = np.where(d.dnbr.notna(), dnbr_prob(d.dnbr, center=a.dnbr_thr, scale=0.05), np.nan)
    d["v_dnbr"] = np.where(d.dnbr.notna(), (d.dnbr >= a.dnbr_thr).astype(float), np.nan)
    d["v_mapbiomas"] = d.mb_month.between(7, 11).astype(float)
    doy0 = pd.to_datetime(d.year.astype(str) + "-07-01").dt.dayofyear
    doy1 = pd.to_datetime(d.year.astype(str) + "-11-30").dt.dayofyear
    d["v_mcd64a1"] = ((d.mcd_doy >= doy0) & (d.mcd_doy <= doy1)).astype(float)
    d["v_firecci"] = np.where(d.firecci51_jd.notna(), (d.firecci51_jd > 0).astype(float), np.nan)
    d["v_fireccis311"] = np.where(d.fireccis311_jd.notna(), (d.fireccis311_jd > 0).astype(float), np.nan)
    d["v_firms"] = (d.firms_any_n1km > 0).astype(float)
    return d


def load_units(which):
    if which == "ouro":
        u = pd.read_csv(REF / "sample_master.csv")
    else:
        u = pd.read_parquet(REF / "pool_prata.parquet")
    at = pd.read_parquet(INTERIM / "units" / "attrs_all.parquet").drop(columns=["year"])
    le = pd.read_parquet(INTERIM / "units" / "local_evidence.parquet").drop(columns=["lon", "lat", "year"])
    return u.merge(at, on="unit_id", how="left").merge(le, on="unit_id", how="left")


if __name__ == "__main__":
    pool = votes(load_units("prata"))
    pool["p_gfm"] = np.nan; pool["v_gfm"] = np.nan
    gf = INTERIM / "units" / "gfm_zero_shot.parquet"
    if a.gfm and gf.exists():
        g = pd.read_parquet(gf)
        pool = pool.drop(columns=["p_gfm", "v_gfm"]).merge(g[["unit_id", "p_gfm"]], on="unit_id", how="left")
        pool["v_gfm"] = np.where(pool.p_gfm.notna(), (pool.p_gfm > 0.5).astype(float), np.nan)
    pool.to_parquet(REF / "prerotulos_prata.parquet", index=False)
    scored, queue = build_queue(pool, audit_frac=0.10, budget=a.budget)
    silver = scored[scored.motivo == "prata"]
    silver.to_parquet(REF / "prata.parquet", index=False)
    vc = ["v_dnbr", "v_gfm", "v_mapbiomas", "v_mcd64a1", "v_firecci", "v_fireccis311", "v_firms"]
    qcols = ["unit_id", "lon", "lat", "year", "stratum", "motivo", "prioridade", "incerteza", "divergencia", "p_dnbr", "p_gfm"] + vc
    q = queue[qcols].copy(); q["ref_queimado"] = ""; q["confianca_1a3"] = ""; q["obs"] = ""
    q.to_csv(REF / "fila_revisao.csv", index=False); to_gpkg(q, REF / "fila_revisao.gpkg", "fila_revisao")
    res = {"pool_prata": len(pool), "prata_alto_consenso": int(len(silver)),
           "prata_queimado": int((silver.rotulo_prata == 1).sum()), "prata_nao_queimado": int((silver.rotulo_prata == 0).sum()),
           "incertos_ou_divergentes": int(scored.motivo.isin(["incerto_ou_divergente", "fora_do_orcamento"]).sum()),
           "fila_exportada": len(q), "auditoria_prata": int((scored.motivo == "auditoria_prata").sum()),
           "fora_do_orcamento": int((scored.motivo == "fora_do_orcamento").sum()),
           "votos_disponiveis_frac": {c: float(pool[c].notna().mean()) for c in vc},
           "votos_queimado_frac": {c: (float(pool[c].mean()) if pool[c].notna().any() else None) for c in vc},
           "dnbr_thr": a.dnbr_thr, "gfm": bool(a.gfm and gf.exists())}
    res["prata_por_estrato"] = silver.groupby("stratum").rotulo_prata.agg(["count", "sum"]).rename(
        columns={"count": "n", "sum": "queimado"}).astype(int).to_dict(orient="index")
    (REF / "resumo_prerotulagem.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "prata_por_estrato"}, indent=1, ensure_ascii=False))
