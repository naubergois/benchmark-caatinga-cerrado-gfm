# Avaliação principal — referência amostral interpretada por IA (não é ouro humano) — Fases 3 a 5 nas 600 unidades da amostra

> **Referência principal do benchmark, interpretada por IA — NÃO é ouro humano.** Por decisão do Nauber
> (12/12/2026), esta é a avaliação principal. A referência foi interpretada por um **único assistente de IA**
> (`interprete = "IA_assistente (não é ouro humano)"`), olhando só as imagens Sentinel-2 pré/pós, o dNBR e os focos
> FIRMS do pacote cego, a pedido do Nauber (11/12/2026). Todas as tabelas levam `referencia=ia_NAO_OURO`, o código
> interno desta referência. No artigo e em qualquer citação, use "referência amostral interpretada por IA (não é ouro humano)".
> Os resultados contra a prata de alto consenso (`eval/fase3_baselines/`, `eval/fase4_eficiencia_rotulos/`,
> `eval/fase5_*/`) passam a ser secundários/provisórios. Um ouro humano continua possível no futuro
> (`--referencia ouro`, que hoje recusa porque `interpretacao.csv` está vazio).
> O arquivo de rótulos (`pacote_interpretacao/interpretacao_ia.csv`) e as predições por unidade (`data/interim/predicoes_ouro/`)
> **não são versionados**; aqui só há agregados.

**Referência:** 600 unidades, 554 não queimadas, **17 queimadas**, 29 NI (não resposta). As 17 queimadas estão concentradas no
estrato T4 (≥ 250 ha; 13), 3 em T2 e 1 em T3; nenhuma em T0/T1, no CE nem em 2025. **Com 17 positivos, os ICs são muito largos**.

## Método (PROTOCOLO §5, §10.1) — `scripts/avaliar_referencia_amostral.py`, `src/bccgfm/eval/design.py`
- Pesos w = N_h / n'_h (30 estratos; n'_h = unidades válidas 0/1). NI = não resposta, peso redistribuído no estrato.
- Totais ponderados TP/FP/FN/TN (estimador de razão, Stehman 2014): UA (1 − comissão), PA (1 − omissão), F1, IoU, OA.
- Área queimada Â = Σ N_h ȳ_h × 0,0894 ha (área do plot). IC 95%: bootstrap estratificado (2000 réplicas, seed 20261218,
  as mesmas réplicas para todos os mapas) e IC analítico da área total.
- Domínios: UF, ano, bioma, classe de tamanho do estrato de evidência, uso da terra (CSVs completos em cada pasta).
- Modelos treinados nas 900 unidades prata de alto consenso com chip (sem sobreposição com chips ouro) e aplicados às 600
  unidades ouro (`scripts/run_modelos_unidades_ouro.py`, hiperparâmetros das Fases 3–4, um processo por modelo).
  AlphaEarth das unidades ouro via Earth Engine (gratuito; idêntico à Source Cooperative: diferença máx. 8e-8 em 56 unidades).

## Área queimada estimada (2019–2025, domínio MA/PI/CE Cerrado+Caatinga) — `area/`
Â = **16,0 Mha somados nos 7 anos** (IC 95% bootstrap 7,4–26,0; analítico 6,7–25,3), ≈ **2,3 Mha/ano**, 3,7% do domínio-ano.
Por bioma: Cerrado 11,6 Mha (4,8%), Caatinga 4,4 Mha (2,4%). Por UF: PI 8,7, MA 7,3, CE 0. Por ano: 2019 4,6 → 2024 0,14 e 2025 0
(a queda em 2023–2025 pode ser viés da interpretação por IA — ver ressalvas).

## Produtos operacionais (geral; F1 / UA / PA com IC 95%) — `fase5_auditoria_produtos/`
| produto | n | F1 | UA (1−comissão) | PA (1−omissão) | IoU |
|---|---|---|---|---|---|
| MapBiomas Fogo c5.1 | 571 | 0,40 (0,11–0,62) | 0,35 (0,09–0,62) | 0,46 (0,12–0,78) | 0,25 |
| FireCCI51 (2019–22) | 316 | 0,59 (0,20–0,82) | 0,69 (0,24–0,99) | 0,51 (0,15–0,81) | 0,41 |
| FireCCIS311 (2019–24) | 474 | 0,52 (0,23–0,73) | 0,42 (0,16–0,67) | 0,69 (0,36–0,90) | 0,35 |
| MCD64A1 | 571 | 0,50 (0,19–0,73) | 0,45 (0,15–0,73) | 0,58 (0,24–0,83) | 0,34 |

## Modelos (todos os rótulos prata; F1 / UA / PA com IC 95%) — `fase3/`, `fase4/`
| modelo | F1 | UA | PA | IoU |
|---|---|---|---|---|
| Clay v1 LoRA | 0,57 (0,34–0,75) | 0,41 (0,22–0,61) | 0,93 (0,77–0,99) | 0,40 |
| Prithvi-EO-2.0 LoRA | 0,50 (0,28–0,68) | 0,34 (0,17–0,53) | 0,93 (0,77–0,99) | 0,33 |
| TerraMind LoRA | 0,44 (0,21–0,62) | 0,30 (0,13–0,50) | 0,77 (0,48–0,97) | 0,28 |
| AlphaEarth logreg | 0,37 (0,17–0,55) | 0,24 (0,10–0,41) | 0,74 (0,44–0,98) | 0,23 |
| U-Net (do zero) | 0,21 (0,10–0,31) | 0,12 (0,05–0,19) | 0,99 (0,97–1,00) | 0,12 |
| dNBR ≥ 0,27 | 0,20 (0,09–0,31) | 0,11 (0,05–0,18) | 0,90 (0,67–1,00) | 0,11 |
| dNBR limiar do treino | 0,19 (0,09–0,30) | 0,11 (0,05–0,18) | 0,90 (0,67–1,00) | 0,11 |

Todos os modelos superestimam a queima (comissão 0,59–0,89): foram treinados na prata, cujo consenso inclui dNBR ≥ 0,20, e a
IA marcou 0 em muita Caatinga decídua com dNBR alto sem carvão. Curvas por orçamento (25–todos) em `fase4/`.

## Conformal (H4) — `fase5_conformal/`
Calibração nas unidades ouro com `calib_conformal=1` (30% por estrato, sorteio da Fase 2; 171 válidas, 4 queimadas), teste nas
outras 400 (13 queimadas). Cobertura empírica do split global MAPIE LAC (90% / 95%): Clay 0,895 / 0,955; Prithvi 0,902 / 0,942;
TerraMind 0,920 / 0,950; AlphaEarth 0,940 / 0,975; U-Net 0,892 / 0,935. Na classe queimada (13 unidades) a 90% cai para
0,69–0,77 nos GFMs. Por bioma, o split global fica alto na Caatinga (0,95–0,99) e baixo no Cerrado (0,82–0,86 nos GFMs); o
Mondrian por bioma aproxima os dois (Cerrado 0,86–0,89, Caatinga 0,94–0,95), coerente com H4, mas com só 4 queimadas na
calibração isso não é conclusivo.

## Ressalvas
1. **Referência interpretada por IA (não é ouro humano), avaliação principal por decisão do Nauber**: um único intérprete de IA, sem acordo entre intérpretes; a interpretação da IA pode ter sido conservadora em Caatinga decídua
   e pode ter subestimado queimas (sobretudo 2023–2025), o que infla a comissão aparente dos mapas.
2. **17 positivos** (13 no teste conformal, 4 na calibração): ICs muito largos; domínios com 0–3 positivos não são interpretáveis.
3. Produtos com cobertura parcial (FireCCI51 2019–22, FireCCIS311 até 2024) são avaliados em domínios diferentes.
4. Uma seed; modelos treinados só na prata (circular com dNBR/produtos).

Reproduzir: `scripts/referencia_modelos_chain.sh` (predições; retomável) e
`.venv/bin/python scripts/avaliar_referencia_amostral.py --referencia ia` (~12 s). Contra o ouro, depois da interpretação humana:
`--referencia ouro` (saídas em `eval/referencia_ouro/`). Custo de nuvem: 0.
