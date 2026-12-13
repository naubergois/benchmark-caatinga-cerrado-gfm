"""Etapa 2: tabelas de delta (referência IA final x referência IA anterior) e ranking.
Pré-requisito: scripts/avaliar_referencia_amostral.py --referencia ia --rotulos eval/referencia_ia_final/referencia_ia_final_600.csv --out eval/referencia_ia_final
Não treina nada; só lê as tabelas já geradas. Referência IA, não é ouro humano."""
import pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "eval"; OLD = R / "referencia_ia"; NEW = R / "referencia_ia_final"
LAB = "referência IA, não é ouro humano"
def delta(rel, keys, vals, out, filt=None):
    a = pd.read_csv(OLD / rel); b = pd.read_csv(NEW / rel)
    if filt is not None: a, b = filt(a), filt(b)
    m = a[keys + vals].merge(b[keys + vals], on=keys, suffixes=("_anterior", "_final"))
    for v in vals: m["delta_" + v] = m[v + "_final"] - m[v + "_anterior"]
    m["rotulo_referencia"] = LAB; m.to_csv(NEW / out, index=False, float_format="%.4f"); return m
g = lambda d: d[d.agrupamento == "geral"]
mv = ["pos_ref", "f1", "f1_ic95_lo", "f1_ic95_hi", "ua", "pa", "iou", "oa", "comissao", "omissao"]
dm = delta("fase4/metricas_modelos_por_orcamento.csv", ["modelo", "orcamento"], mv, "delta_modelos_geral_por_orcamento.csv", g)
dm[dm.orcamento == "all"].to_csv(NEW / "delta_modelos_geral_todos_rotulos.csv", index=False, float_format="%.4f")
delta("fase5_auditoria_produtos/metricas_produtos.csv", ["mapa"], mv, "delta_produtos_geral.csv", g)
ar = lambda d: d[d.agrupamento == "geral"]
delta("area/area_queimada.csv", ["grupo"], ["pos", "area_ha", "area_ic95_lo_boot", "area_ic95_hi_boot", "fracao_queimada"], "delta_area_geral.csv", ar)
delta("fase5_conformal/conformal_ouro_calib.csv", ["modelo", "metodo", "nivel_nominal", "grupo"], ["pos_cal", "pos_teste", "cobertura", "cobertura_ponderada", "tamanho_medio"], "delta_conformal.csv",
      lambda d: d[d.grupo.isin(["geral", "classe=queimado"])])
# ranking (todos os rótulos, geral) por F1
rk = []
for tag, base in (("anterior", OLD), ("final", NEW)):
    t = g(pd.read_csv(base / "fase4/metricas_modelos_por_orcamento.csv")); t = t[t.orcamento == "all"].sort_values("f1", ascending=False)
    t = t[["modelo", "f1", "f1_ic95_lo", "f1_ic95_hi", "ua", "pa", "iou"]].copy(); t.insert(0, "posto", range(1, len(t) + 1)); t.insert(0, "referencia_versao", tag); rk.append(t)
rk = pd.concat(rk); rk["rotulo_referencia"] = LAB; rk.to_csv(NEW / "ranking_modelos_f1.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 250)
print(rk.round(3).to_string()); print(dm[dm.orcamento == "all"][["modelo", "f1_anterior", "f1_final", "delta_f1", "delta_ua", "delta_pa", "pos_ref_anterior", "pos_ref_final"]].round(3).to_string())
print(pd.read_csv(NEW / "delta_produtos_geral.csv")[["mapa", "f1_anterior", "f1_final", "delta_f1", "ua_anterior", "ua_final", "pa_anterior", "pa_final"]].round(3).to_string())
print(pd.read_csv(NEW / "delta_area_geral.csv").round(3).to_string())
c = pd.read_csv(NEW / "delta_conformal.csv"); print(c[(c.metodo == "mapie_split_lac") & (c.grupo == "geral")].round(3).to_string())

