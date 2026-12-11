# Fase 5 — auditoria dos produtos operacionais (MapBiomas Fogo, FireCCI51, FireCCIS311) — PROVISÓRIO

> **PROVISÓRIO: referência = prata de alto consenso, NÃO é ouro.** O resultado que vale para o artigo é o modo
> `--referencia ouro`, que só roda depois da interpretação cega do Nauber. Hoje esse modo registra
> `ouro_indisponivel` em `ouro/resumo.json` e não calcula nada.

## Dados usados (todos locais, nada baixado de novo, nuvem 0)
Os três produtos já estavam extraídos por unidade desde a Fase 2 (`data/interim/units/attrs_all.parquet` e
`local_evidence.parquet`, para as 24.000 unidades prata **e** as 600 ouro):
- **MapBiomas Fogo Col. 5.1** mensal (Earth Engine, Fase 2): voto = mês de queima em jul–nov do ano. Cobertura 2019–2025.
- **FireCCI51** (MODIS 250 m, ESA CCI/CEDA, `scripts/fetch_firecci.py`): voto = JD > 0 em jul–nov. Cobertura 2019–2022 (2023–2025 não existem).
- **FireCCIS311** (Sentinel-3 SYN 300 m, ESA CCI/CEDA): voto = JD > 0 em jul–nov. Cobertura 2019–2024 (2025 não existe).
Unidades sem cobertura do produto ficam fora das métricas desse produto (`n_sem_cobertura`).

## ⚠️ Circularidade (como o dNBR na Fase 3, kappa 1,0)
A prata de alto consenso exige que **todos os votos disponíveis concordem** (`src/bccgfm/reference/review_queue.py`), e
MapBiomas Fogo, FireCCI51 e FireCCIS311 são votos desse consenso. Logo, contra a prata, cada produto acerta **por
construção** onde tem cobertura: **F1 = precisão = recall = 1,000** nas 900 unidades com chip e nas 6.819 de alto consenso.
Esse modo só testa o pipeline e mede cobertura; **não mede acurácia**.

## Sensibilidade menos circular: "deixa-o-produto-de-fora" (`--referencia prata_loo`)
No pool prata inteiro (24.000 unidades), a referência de cada produto é o consenso alto **refeito sem o voto daquele
produto** (mesma regra: demais votos disponíveis unânimes, ≥ 2 votos, incerteza < 0,3). Ainda é dependente (os outros
votos são dNBR, MCD64A1, FIRMS e os outros produtos) e favorece casos fáceis. PROVISÓRIO.

| produto | unidades c/ cobertura | queimadas ref. | F1 (IC 95% bloco 50 km) | precisão | recall | omissão | comissão |
|---|---|---|---|---|---|---|---|
| MapBiomas Fogo c5.1 | 7.041 | 231 | 0,715 (0,648–0,774) | 0,648 | 0,797 | 0,203 | 0,352 |
| FireCCI51 | 4.039 | 103 | 0,908 (0,867–0,944) | 0,957 | 0,864 | 0,136 | 0,043 |
| FireCCIS311 | 5.757 | 148 | 0,926 (0,890–0,953) | 0,926 | 0,926 | 0,074 | 0,074 |

Destaques (provisórios): o MapBiomas Fogo tem comissão alta (0,35), pior no MA/Cerrado (F1 0,652, precisão 0,546) e em
2021 (F1 0,615); no PI/Cerrado vai a 0,781. FireCCIS311 é o mais estável (F1 0,88–0,98 por ano; Caatinga 0,955 vs Cerrado 0,917).
CE tem só 2–5 queimadas de referência: ICs inúteis. Como o MapBiomas tem resolução de 30 m e os FireCCI de 250–300 m,
e a referência LOO é dominada por dNBR + MCD64A1 (500 m) + FIRMS, a sensibilidade pode penalizar o MapBiomas por detectar
cicatrizes pequenas que os produtos grossos não veem. Só o ouro resolve isso.

## Arquivos
- `prata_chips900/` — contra a prata nas 900 unidades das Fases 3–5 (circular; documenta cobertura).
- `prata_prata_total/` — contra as 6.819 unidades prata de alto consenso (circular).
- `prata_loo_pool_24000/` — sensibilidade deixa-o-produto-de-fora.
- `ouro/resumo.json` — hoje `ouro_indisponivel`.
- Em cada pasta: `metricas_produtos.csv` (geral, estado, ano, bioma, bioma×estado; F1, precisão, recall, omissão,
  comissão, TP/FP/FN/TN, IC 95% por bootstrap de blocos de 50 km, 1000 réplicas, seed 20261216) e `resumo.json`.
- `resumo_geral_produtos.csv` — linhas "geral" de todos os modos.

## Repetir contra o OURO (sem retrabalho)
```bash
# depois da interpretação cega (e da reinterpretação de 15%):
.venv/bin/python scripts/run_fase5_auditoria_produtos.py --referencia ouro \
    --rotulos data/reference/benchmark/pacote_interpretacao/interpretacao.csv   # colunas unit_id, ref_queimado (1/0/NI)
```
- NI é tratado como não resposta (excluído). As métricas são ponderadas pelo peso amostral (`sample_master.csv`, coluna
  `weight`); `--sem-pesos` desliga. Os valores dos produtos para as 600 unidades ouro já existem localmente.
- Se o arquivo não existir ou `ref_queimado` estiver vazio, o script grava `ouro/resumo.json` com `ouro_indisponivel` e sai.
- Modos prata: `--referencia prata [--conjunto chips900|prata_total]` e `--referencia prata_loo`.
