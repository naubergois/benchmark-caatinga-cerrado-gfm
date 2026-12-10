"""Gera (1) a fila de revisão ativa do POOL PRATA, (2) os rótulos prata de alto consenso e
(3) o subconjunto CEGO de 15% da amostra ouro para reinterpretação (acordo intra-intérprete).

Saídas em data/reference/<nome>/: fila_revisao.gpkg/.csv, prata.parquet, reinterpretacao_cega_15pct.gpkg/.csv,
collect_earth_reinterpretacao.csv, reinterpretacao_chave.csv (NÃO abrir antes de terminar), resumo_fila.json
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.paths import DATA  # noqa: E402
from bccgfm.reference.export import collect_earth_csv, interpreter_sheet, to_gpkg  # noqa: E402
from bccgfm.reference.review_queue import blind_reinterpretation, build_queue  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--nome", default="pilot"); ap.add_argument("--budget", type=int, default=300)
ap.add_argument("--audit", type=float, default=0.10); ap.add_argument("--reint", type=float, default=0.15)
a = ap.parse_args()
out = DATA / "reference" / a.nome
u = pd.read_parquet(out / "prerotulos.parquet")
pool = u[u.papel == "prata_candidato"].copy()
pool["unit_id"] = [f"P{i:05d}" for i in range(1, len(pool) + 1)]
scored, queue = build_queue(pool, audit_frac=a.audit, budget=a.budget)
silver = scored[scored.motivo == "prata"]
silver.to_parquet(out / "prata.parquet", index=False)
qcols = ["unit_id", "lon", "lat", "site_id", "date_pre", "date_post", "motivo", "prioridade", "incerteza", "divergencia",
         "p_dnbr", "p_gfm", "v_dnbr", "v_gfm", "v_mcd64a1", "v_mapbiomas", "v_firecci", "v_firms"]
q = queue[qcols].copy(); q["ref_queimado"] = ""; q["confianca_1a3"] = ""; q["obs"] = ""
q.to_csv(out / "fila_revisao.csv", index=False); to_gpkg(q, out / "fila_revisao.gpkg", "fila_revisao")

gold = pd.read_csv(out / "sample_master.csv")
reint, keytab = blind_reinterpretation(gold, frac=a.reint)
sheet = interpreter_sheet(reint.assign(unit_id=reint.reint_id))
sheet.to_csv(out / "reinterpretacao_cega_15pct.csv", index=False)
to_gpkg(sheet, out / "reinterpretacao_cega_15pct.gpkg", "reinterpretacao_cega")
collect_earth_csv(reint.assign(unit_id=reint.reint_id), out / "collect_earth_reinterpretacao.csv")
keytab.to_csv(out / "reinterpretacao_chave.csv", index=False)
res = {"pool_prata_candidatos": len(pool), "prata_alto_consenso": int(len(silver)),
       "prata_queimado": int((silver.rotulo_prata == 1).sum()), "fila_total_antes_orcamento": int((scored.motivo != "prata").sum()),
       "fila_exportada": len(q), "auditoria_prata": int((scored.motivo == "auditoria_prata").sum()),
       "ouro": len(gold), "reinterpretacao_cega": len(reint)}
(out / "resumo_fila.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, indent=1, ensure_ascii=False))
