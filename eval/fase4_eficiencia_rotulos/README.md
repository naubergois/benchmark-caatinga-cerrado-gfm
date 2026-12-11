# Fase 4 — eficiência de rótulo (LoRA em GFMs vs AlphaEarth logreg vs U-Net)

> **ATENÇÃO: avaliação contra a PRATA de alto consenso (PROVISÓRIA), NÃO contra o ouro.**
> Os números servem para comparar modelos e orçamentos entre si; a avaliação no ouro (600 unidades)
> só será feita após a interpretação cega do Nauber.

Modelos: Prithvi-EO-2.0-300M, TerraMind-1.0-base e Clay v1 base (terratorch, backbone **congelado**,
LoRA r=8 em 24 lineares de atenção; 0,45 M parâmetros treináveis no TerraMind e no Clay, 1,19 M no Prithvi, incluindo a cabeça linear), AlphaEarth 64-d + regressão
logística, U-Net do zero. Orçamentos de rótulos de treino: 25, 50, 100, 200 e todos (subamostra estratificada,
seed 20261214; treino seed 20261213). Splits: S1, S4, S3. Hardware: Mac mini M4 (MPS), custo de nuvem 0.
dNBR não faz parte desta fase (é limiar sem treino; ver Fase 3).

## F1 médio por modelo × split × orçamento (prata provisória, não ouro)

Entre parênteses: mínimo–máximo entre folds. IC95% bootstrap por fold em `metricas_por_run.csv`
(colunas `f1_ic95_lo/hi`) e médias desses IC em `metricas_f1_ic_por_split.csv`.

| split | modelo | 25 | 50 | 100 | 200 | all |
|---|---|---|---|---|---|---|
| S1 | aef_logreg | 0.777 (0.68–0.89) | 0.835 (0.81–0.86) | 0.853 (0.83–0.87) | 0.891 (0.85–0.92) | 0.931 (0.91–0.97) |
| S1 | unet_scratch | 0.681 (0.56–0.77) | 0.805 (0.63–0.89) | 0.788 (0.70–0.87) | 0.832 (0.72–0.93) | 0.864 (0.80–0.92) |
| S1 | prithvi_lora | 0.828 (0.72–0.91) | 0.897 (0.85–0.96) | 0.914 (0.84–0.96) | 0.928 (0.90–0.97) | 0.947 (0.93–0.97) |
| S1 | terramind_lora | 0.846 (0.80–0.87) | 0.861 (0.82–0.90) | 0.886 (0.81–0.94) | 0.909 (0.80–0.96) | 0.949 (0.93–0.97) |
| S1 | clay_lora | 0.907 (0.86–0.96) | 0.908 (0.82–0.94) | 0.898 (0.87–0.93) | 0.937 (0.90–0.97) | 0.948 (0.93–0.97) |
| S4 | aef_logreg | 0.560 (0.35–0.81) | 0.611 (0.40–0.81) | 0.704 (0.50–0.83) | 0.720 (0.50–0.90) | 0.690 (0.33–0.94) |
| S4 | unet_scratch | 0.516 (0.21–0.69) | 0.756 (0.70–0.86) | 0.500 (0.32–0.61) | 0.716 (0.59–0.89) | 0.810 (0.67–0.89) |
| S4 | prithvi_lora | 0.800 (0.69–0.91) | 0.792 (0.57–0.92) | 0.852 (0.80–0.91) | 0.893 (0.80–0.95) | 0.903 (0.80–0.96) |
| S4 | terramind_lora | 0.681 (0.44–0.85) | 0.686 (0.31–0.90) | 0.759 (0.44–0.92) | 0.761 (0.44–0.93) | 0.885 (0.80–0.93) |
| S4 | clay_lora | 0.726 (0.50–0.88) | 0.740 (0.40–0.93) | 0.799 (0.50–0.95) | 0.862 (0.67–0.96) | 0.895 (0.80–0.96) |
| S3 | aef_logreg | 0.676 (0.55–0.80) | 0.698 (0.60–0.80) | 0.716 (0.65–0.78) | 0.747 (0.74–0.75) | 0.803 (0.78–0.82) |
| S3 | unet_scratch | 0.641 (0.50–0.78) | 0.663 (0.60–0.73) | 0.729 (0.71–0.75) | 0.745 (0.69–0.80) | 0.860 (0.84–0.88) |
| S3 | prithvi_lora | 0.545 (0.40–0.68) | 0.764 (0.63–0.90) | 0.784 (0.68–0.89) | 0.886 (0.89–0.89) | 0.896 (0.86–0.93) |
| S3 | terramind_lora | 0.613 (0.40–0.82) | 0.591 (0.41–0.77) | 0.719 (0.57–0.87) | 0.752 (0.62–0.89) | 0.854 (0.83–0.88) |
| S3 | clay_lora | 0.702 (0.51–0.89) | 0.667 (0.47–0.86) | 0.763 (0.61–0.92) | 0.899 (0.88–0.92) | 0.920 (0.90–0.94) |

### S4 sem o fold fora_CE (média de fora_MA e fora_PI; prata provisória)

| modelo | 25 | 50 | 100 | 200 | all |
|---|---|---|---|---|---|
| aef_logreg | 0.664 | 0.717 | 0.806 | 0.830 | 0.868 |
| unet_scratch | 0.669 | 0.706 | 0.592 | 0.740 | 0.882 |
| prithvi_lora | 0.800 | 0.903 | 0.878 | 0.940 | 0.954 |
| terramind_lora | 0.799 | 0.875 | 0.917 | 0.919 | 0.928 |
| clay_lora | 0.838 | 0.911 | 0.948 | 0.959 | 0.942 |

## Comparação com a Fase 3 (todos os rótulos, prata provisória)

Coluna `fase3_todos` = F1 médio da Fase 3 com todos os rótulos:

| split | modelo | 25 | 50 | 100 | 200 | all | fase3_todos |
|---|---|---|---|---|---|---|---|
| S1 | aef_logreg | 0.777 | 0.835 | 0.853 | 0.891 | 0.931 | 0.931 |
| S1 | unet_scratch | 0.681 | 0.805 | 0.788 | 0.832 | 0.864 | 0.864 |
| S1 | prithvi_lora | 0.828 | 0.897 | 0.914 | 0.928 | 0.947 | — |
| S1 | terramind_lora | 0.846 | 0.861 | 0.886 | 0.909 | 0.949 | — |
| S1 | clay_lora | 0.907 | 0.908 | 0.898 | 0.937 | 0.948 | — |
| S4 | aef_logreg | 0.560 | 0.611 | 0.704 | 0.720 | 0.690 | 0.690 |
| S4 | unet_scratch | 0.516 | 0.756 | 0.500 | 0.716 | 0.810 | 0.810 |
| S4 | prithvi_lora | 0.800 | 0.792 | 0.852 | 0.893 | 0.903 | — |
| S4 | terramind_lora | 0.681 | 0.686 | 0.759 | 0.761 | 0.885 | — |
| S4 | clay_lora | 0.726 | 0.740 | 0.799 | 0.862 | 0.895 | — |
| S3 | aef_logreg | 0.676 | 0.698 | 0.716 | 0.747 | 0.803 | 0.803 |
| S3 | unet_scratch | 0.641 | 0.663 | 0.729 | 0.745 | 0.860 | 0.860 |
| S3 | prithvi_lora | 0.545 | 0.764 | 0.784 | 0.886 | 0.896 | — |
| S3 | terramind_lora | 0.613 | 0.591 | 0.719 | 0.752 | 0.854 | — |
| S3 | clay_lora | 0.702 | 0.667 | 0.763 | 0.899 | 0.920 | — |

Fase 3 completa (F1 médio por split):

| split | aef_logreg | dnbr_fixo_027 | dnbr_limiar_tr | unet_scratch |
|---|---|---|---|---|
| S1 | 0.931 | 0.888 | 0.897 | 0.864 |
| S4 | 0.690 | 0.751 | 0.759 | 0.810 |
| S3 | 0.803 | 0.847 | 0.861 | 0.860 |

## Tempo de treino (soma de todas as execuções, s)

{"aef_logreg": 0.7, "clay_lora": 2590.8, "prithvi_lora": 1708.5, "terramind_lora": 571.5, "unet_scratch": 673.3}

Erros de carga de GFM: nenhum (os três GFMs carregaram)

## Ressalvas

- Avaliação contra PRATA de alto consenso, NÃO contra o ouro (provisório).
- O rótulo prata depende de votos espectrais (incl. dNBR); modelos que aprendem dNBR são favorecidos.
- S4 fora_CE tem só 3 positivos em 118 no teste: F1 quase não informativo; ver também a média S4 sem fora_CE.
- Desbalanceamento: 175/900 queimadas no subconjunto com chip (sobreamostradas vs ~2,7% no consenso).
- 1 semente por execução; variância entre sementes não estimada.
- No orçamento 'todos', AlphaEarth logreg e U-Net reproduzem exatamente os F1 da Fase 3 (mesma configuração e seed).
- Clay é a v1 base (Clay-legacy); a v1.5 não está disponível no terratorch 1.2.16.
- Épocas: 10–40 conforme o orçamento (mín. 120 passos); sem busca de hiperparâmetros; limiar fixo 0,5.
- S3 incluído (Cerrado→Caatinga tem só 35 positivos no teste).

![curvas](curvas_eficiencia_rotulos.png)

Arquivos: `metricas_por_run.csv` (modelo × split × fold × orçamento), `metricas_media_por_split.csv`,
`metricas_f1_ic_por_split.csv`, `tabela_f1_modelo_split_orcamento.csv`, `tabela_f1.md`, `resumo.json`,
`runs/*.json` (uma execução por arquivo, com probabilidades no teste), `curvas_eficiencia_rotulos.png`.
Gerado por `scripts/run_fase4_eficiencia.py` + `scripts/aggregate_fase4.py`.
