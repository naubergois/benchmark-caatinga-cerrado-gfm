"""Agrega eval/fase4_eficiencia_rotulos/runs/*.json -> metricas CSV, tabela F1, curva PNG, resumo.json, README."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "eval" / "fase4_eficiencia_rotulos"
rows = [json.loads(p.read_text()) for p in sorted((OUT / "runs").glob("*.json"))]
drop = {"prob_teste", "unit_ids_treino", "args", "omissao_ic95", "comissao_ic95"}
R = pd.DataFrame([{k: v for k, v in r.items() if k not in drop} for r in rows])
R.to_csv(OUT / "metricas_por_run.csv", index=False)
ORD = ["25", "50", "100", "200", "all"]; MOD = ["aef_logreg", "unet_scratch", "prithvi_lora", "terramind_lora", "clay_lora"]
R["orcamento"] = pd.Categorical(R.orcamento, ORD, ordered=True)
G = R.groupby(["split", "modelo", "orcamento"], observed=True).agg(
    f1=("f1", "mean"), iou=("iou", "mean"), precisao=("precisao", "mean"), recall=("recall", "mean"), acc_bal=("acc_bal", "mean"),
    kappa=("kappa", "mean"), n_folds=("fold", "count"), n_treino_medio=("n_treino", "mean"), pos_treino_medio=("pos_treino", "mean"),
    tempo_treino_s=("tempo_treino_s", "sum")).reset_index()
G.to_csv(OUT / "metricas_media_por_split.csv", index=False)
# S4 sem fora_CE (3 positivos no teste)
R4 = R[(R.split == "S4") & (R.fold != "fora_CE")].groupby(["modelo", "orcamento"], observed=True).f1.mean().reset_index()
P3 = pd.read_csv(ROOT / "eval" / "fase3_baselines" / "metricas_por_split.csv")
P3m = P3.groupby(["split", "baseline"]).f1.mean()
T = G.pivot_table(index=["split", "modelo"], columns="orcamento", values="f1", observed=True)[[o for o in ORD if o in G.orcamento.astype(str).unique()]]
T = T.reindex([(s, m) for s in ["S1", "S4", "S3"] for m in MOD if (s, m) in T.index])
T["fase3_todos"] = [P3m.get((s, m), np.nan) for s, m in T.index]
T.round(3).to_csv(OUT / "tabela_f1_modelo_split_orcamento.csv")
md = ["| split | modelo | " + " | ".join(T.columns) + " |", "|---|---|" + "---|" * len(T.columns)]
for (s, m), r in T.iterrows():
    md.append(f"| {s} | {m} | " + " | ".join("—" if pd.isna(v) else f"{v:.3f}" for v in r.values) + " |")
tab = "\n".join(md)
T4 = R4.pivot(index="modelo", columns="orcamento", values="f1"); md4 = ["| modelo | " + " | ".join(map(str, T4.columns)) + " |", "|---|" + "---|" * len(T4.columns)]
for m, r in T4.reindex([m for m in MOD if m in T4.index]).iterrows():
    md4.append(f"| {m} | " + " | ".join(f"{v:.3f}" for v in r.values) + " |")
tab4 = "\n".join(md4)
splits = [s for s in ["S1", "S4", "S3"] if s in G.split.unique()]
fig, ax = plt.subplots(1, len(splits), figsize=(5 * len(splits), 4), sharey=True); ax = np.atleast_1d(ax)
for a, s in zip(ax, splits):
    for m in MOD:
        g = G[(G.split == s) & (G.modelo == m)].sort_values("orcamento")
        if len(g): a.plot(g.n_treino_medio, g.f1, "o-", label=m)
    a.set_xscale("log"); a.minorticks_off(); a.set_xticks([25, 50, 100, 200, 400, 700]); a.set_xticklabels(["25", "50", "100", "200", "400", "700"]); a.set_title(f"{s} (média dos folds)"); a.set_xlabel("rótulos de treino (log)"); a.grid(alpha=.3)
ax[0].set_ylabel("F1 (vs PRATA alto consenso — provisório, não é ouro)"); ax[0].legend(fontsize=8)
fig.suptitle("Fase 4 — eficiência de rótulo (referência: prata de alto consenso, NÃO ouro)"); fig.tight_layout()
fig.savefig(OUT / "curvas_eficiencia_rotulos.png", dpi=130)
err = json.loads((OUT / "erros_carga.json").read_text()) if (OUT / "erros_carga.json").exists() else {}
tempos = R.groupby("modelo").tempo_treino_s.sum().round(1).to_dict()
args = rows[0]["args"] if rows else {}
resumo = {"referencia": "PRATA de alto consenso (PROVISÓRIA); NÃO é a amostra ouro — ouro só após a interpretação do Nauber",
          "n_runs": len(R), "modelos": sorted(R.modelo.unique().tolist()), "splits": splits,
          "orcamentos": ORD, "seed_treino": 20261213, "seed_subamostra": 20261214, "erros_carga_gfm": err,
          "tempo_treino_s_por_modelo": tempos, "hardware": "Mac mini M4 (MPS; logreg em CPU), 16 GB; custo de nuvem 0",
          "args": args,
          "config_gfm": {"backbone": "congelado", "peft": "LoRA r=8 alpha=16 dropout=0.05 em attn.qkv/attn.proj (peft.inject_adapter_in_model)",
                         "cabeca": "LayerNorm+Linear sobre [centro_pós, centro_pós−centro_pré, média_pós−média_pré] da última camada",
                         "prithvi": "terratorch_prithvi_eo_v2_300 (Prithvi-EO-2.0-300M), 6 bandas HLS, num_frames=2, norm. oficial BurnScars",
                         "terramind": "terratorch_terramind_v1_base (TerraMind-1.0-base), S2L2A 10 bandas, siamês pré/pós, z-score do treino",
                         "clay": "timm_clay_v1_base (made-with-clay/Clay-legacy v1 base; v1.5 não disponível no terratorch 1.2.16), 10 bandas, siamês, z-score do treino",
                         "otimizacao": "AdamW (LoRA 5e-4, cabeça 1e-3), cosseno, BCE pos_weight=neg/pos, flips+rot90, limiar 0.5"},
          "avisos": ["Avaliação contra PRATA de alto consenso, NÃO contra o ouro (provisório).",
                     "O rótulo prata depende de votos espectrais (incl. dNBR); modelos que aprendem dNBR são favorecidos.",
                     "S4 fora_CE tem só 3 positivos em 118 no teste: F1 quase não informativo; ver também a média S4 sem fora_CE.",
                     "Desbalanceamento: 175/900 queimadas no subconjunto com chip (sobreamostradas vs ~2,7% no consenso).",
                     "1 semente por execução; variância entre sementes não estimada.",
                     "No orçamento 'todos', AlphaEarth logreg e U-Net reproduzem exatamente os F1 da Fase 3 (mesma configuração e seed).",
                     "Clay é a v1 base (Clay-legacy); a v1.5 não está disponível no terratorch 1.2.16.",
                     "Épocas: 10–40 conforme o orçamento (mín. 120 passos); sem busca de hiperparâmetros; limiar fixo 0,5.",
                     "S3 incluído (Cerrado→Caatinga tem só 35 positivos no teste)."]}
(OUT / "resumo.json").write_text(json.dumps(resumo, indent=1, ensure_ascii=False, default=float))
(OUT / "tabela_f1.md").write_text(tab + "\n\nS4 sem fora_CE (média MA, PI):\n\n" + tab4 + "\n")
print(tab); print(); print(tab4); print(tempos, err)

# ---- IC por célula (min–max entre folds e média dos IC95 bootstrap por fold) + README ----
C2 = R.groupby(["split", "modelo", "orcamento"], observed=True).agg(
    f1=("f1", "mean"), f1_min=("f1", "min"), f1_max=("f1", "max"),
    f1_ic95_lo_medio=("f1_ic95_lo", "mean"), f1_ic95_hi_medio=("f1_ic95_hi", "mean"), n_folds=("fold", "count")).reset_index()
C2.insert(0, "referencia", "PRATA_ALTO_CONSENSO_PROVISORIA_nao_e_ouro")
C2.round(4).to_csv(OUT / "metricas_f1_ic_por_split.csv", index=False)
for f in ["metricas_media_por_split.csv", "tabela_f1_modelo_split_orcamento.csv"]:
    d = pd.read_csv(OUT / f)
    if "referencia" not in d.columns:
        d.insert(0, "referencia", "PRATA_ALTO_CONSENSO_PROVISORIA_nao_e_ouro"); d.to_csv(OUT / f, index=False)
mdc = ["| split | modelo | " + " | ".join(ORD) + " |", "|---|---|" + "---|" * len(ORD)]
for s in splits:
    for m in MOD:
        g = C2[(C2.split == s) & (C2.modelo == m)].set_index("orcamento")
        if not len(g): continue
        cells = []
        for o in ORD:
            if o in g.index.astype(str):
                r = g.loc[o]; cells.append(f"{r.f1:.3f} ({r.f1_min:.2f}–{r.f1_max:.2f})")
            else: cells.append("—")
        mdc.append(f"| {s} | {m} | " + " | ".join(cells) + " |")
tabc = "\n".join(mdc)
ph3 = pd.read_csv(ROOT / "eval" / "fase3_baselines" / "metricas_media_por_split.csv")
ph3 = ph3[ph3.split.isin(splits)]
md3 = ["| split | " + " | ".join(ph3.baseline.unique()) + " |", "|---|" + "---|" * ph3.baseline.nunique()]
for s in splits:
    md3.append(f"| {s} | " + " | ".join(f"{v:.3f}" for v in ph3[ph3.split == s].set_index("baseline").reindex(ph3.baseline.unique()).f1.values) + " |")
readme = f"""# Fase 4 — eficiência de rótulo (LoRA em GFMs vs AlphaEarth logreg vs U-Net)

> **ATENÇÃO: avaliação contra a PRATA de alto consenso (PROVISÓRIA), NÃO contra o ouro.**
> Os números servem para comparar modelos e orçamentos entre si; a avaliação no ouro (600 unidades)
> só será feita após a interpretação cega do Nauber.

Modelos: Prithvi-EO-2.0-300M, TerraMind-1.0-base e Clay v1 base (terratorch, backbone **congelado**,
LoRA r=8 em 24 lineares de atenção; 0,45 M parâmetros treináveis no TerraMind e no Clay, 1,19 M no Prithvi, incluindo a cabeça linear), AlphaEarth 64-d + regressão
logística, U-Net do zero. Orçamentos de rótulos de treino: 25, 50, 100, 200 e todos (subamostra estratificada,
seed 20261214; treino seed 20261213). Splits: {', '.join(splits)}. Hardware: Mac mini M4 (MPS), custo de nuvem 0.
dNBR não faz parte desta fase (é limiar sem treino; ver Fase 3).

## F1 médio por modelo × split × orçamento (prata provisória, não ouro)

Entre parênteses: mínimo–máximo entre folds. IC95% bootstrap por fold em `metricas_por_run.csv`
(colunas `f1_ic95_lo/hi`) e médias desses IC em `metricas_f1_ic_por_split.csv`.

{tabc}

### S4 sem o fold fora_CE (média de fora_MA e fora_PI; prata provisória)

{tab4}

## Comparação com a Fase 3 (todos os rótulos, prata provisória)

Coluna `fase3_todos` = F1 médio da Fase 3 com todos os rótulos:

{tab}

Fase 3 completa (F1 médio por split):

{md3 and chr(10).join(md3)}

## Tempo de treino (soma de todas as execuções, s)

{json.dumps(tempos, ensure_ascii=False)}

Erros de carga de GFM: {json.dumps(err, ensure_ascii=False) if err else 'nenhum (os três GFMs carregaram)'}

## Ressalvas

""" + "\n".join(f"- {a}" for a in resumo["avisos"]) + """

![curvas](curvas_eficiencia_rotulos.png)

Arquivos: `metricas_por_run.csv` (modelo × split × fold × orçamento), `metricas_media_por_split.csv`,
`metricas_f1_ic_por_split.csv`, `tabela_f1_modelo_split_orcamento.csv`, `tabela_f1.md`, `resumo.json`,
`runs/*.json` (uma execução por arquivo, com probabilidades no teste), `curvas_eficiencia_rotulos.png`.
Gerado por `scripts/run_fase4_eficiencia.py` + `scripts/aggregate_fase4.py`.
"""
(OUT / "README.md").write_text(readme)
print(tabc)
