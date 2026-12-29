# GFM Caatinga–Cerrado — Manuscrito v2 completo (Kimi, 28/12/2026)

Pasta criada para cumprir o card #552 sem sobrescrever `manuscrito_v1_rascunho.md`, `ESQUELETO.md`, `FIGURAS_TABELAS.csv` ou `README.md` (que têm edições em andamento de outras IAs).

## Entregáveis
- `manuscrito_v2_completo.pdf` — manuscrito completo compilado em inglês (15 páginas, 12 tabelas, 18 referências verificadas localmente; abstract impessoal, prosa contínua sem `\paragraph`, limitações enxutas com frase final de escopo). Compilação limpa (`tectonic`, zero warnings de Overfull).
- `manuscrito_v2_completo.tex` — fonte LaTeX (usa `thebibliography` embutido, não precisa de `.bib` externo).
- `contrastes_gfm_v2.py` — script reprodutível (sem treino/inferência de modelos; lê predições e rótulos salvos). Roda da raiz do repo: `nice -n 10 .venv/bin/python manuscrito_rascunho/v2_kimi/contrastes_gfm_v2.py` (~3 s, CPU).
- `gerar_latex_v2.py` — preenche as tabelas do `.tex` direto dos CSVs (evita transcrição manual): `python3 manuscrito_rascunho/v2_kimi/gerar_latex_v2.py`.
- `modelos_referencia_ia_f1_ci.csv` — F1 dos modelos na referência IA (573 válidos, 11 positivos) com IC95 oficial estratificado (2.000 réplicas reproduzidos com erro máx. 4,91e-5) e **novo IC95 de cluster por bloco de 50 km** (10.000 réplicas de bootstrap em dois estágios por bloco dentro do estrato, mesmas réplicas para todos os modelos).
- `contrastes_referencia_ia_pareados.csv` — 41 contrastes pareados (21 pares de modelos no orçamento completo + 20 de orçamentos) com IC95 estratificado 10k e IC95 por bloco de 50 km.
- `s2_por_dominio_blocos.csv` e `s2_contrastes_por_dominio_blocos.csv` — S2 temporal (rótulos prata) separado em todos os 379 plots (189 blocos), blocos conhecidos do treino (143 blocos, 305 plots, 75 positivos) e **blocos inéditos** (46 blocos, 74 plots, 13 positivos), com reprodução exata (erro 0,0) dos ICs oficiais de 1.000 réplicas.
- `resumo_gfm_v2.json` — resumo estruturado dos parâmetros-chave.

## Principais conclusões novas (não esconder)
1. Com incerteza agrupada por bloco espacial, os IC95 de F1 alargam (Clay `[0,111; 0,723]` contra `[0,204; 0,673]` oficial) e até **Clay − AlphaEarth** (+0,167) passa a cruzar zero (`[-0,0073; +0,3930]`), assim como Clay − TerraMind (`[-0,0593; +0,1529]`) e Clay − Prithvi (`[-0,0561; +0,1840]`).
2. Nos **46 blocos inéditos** de S2 (rótulos prata), Clay, TerraMind e Prithvi produzem predições **idênticas** (F1 0,960, IC `[0,824; 1,000]`, diferenças pareadas 0,0000) — empate em 13 positivos, não prova de equivalência.
3. Os orçamentos de rótulos têm curvas não monótonas e dependentes da referência (Prithvi a 100 rótulos supera todos em −0,105 de F1, IC por bloco `[-0,216; -0,011]`); o critério pré-registrado H2 (limite inferior ≥ 0,90 com 3 seeds) **não foi atendido** (1 seed, IC cruza zero).
4. A referência continua sendo **interpretada por IA (não ouro humano)**; o ouro humano cego (`interpretacao.csv`) segue vazio.
