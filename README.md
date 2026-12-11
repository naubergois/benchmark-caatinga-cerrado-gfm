# benchmark-caatinga-cerrado-gfm

Benchmark público de área queimada para a **Caatinga e o Cerrado (MA, PI, CE, 2019–2025)**, com teste de
generalização inter-bioma de **modelos de fundação geoespaciais** (Prithvi-EO-2.0, TerraMind, Clay e embeddings
AlphaEarth), ajuste **LoRA** e **calibração conformal**. Prof. Nauber Gois (UNIFOR). O alvo são revistas A1 (RSE, ISPRS J, TGRS, JAG).

- Desenho científico, hipóteses H1–H4, splits e métricas: **[PROTOCOLO.md](PROTOCOLO.md)**. A §10 traz a referência com um único intérprete.
- Ambiente no Mac mini, com o que instalou, o que falhou e os bloqueios: **[ENVIRONMENT.md](ENVIRONMENT.md)**.
- Dados, fontes e fluxo da referência: **[data/README.md](data/README.md)**.

> MapBiomas Fogo, MCD64A1, FireCCI e FIRMS são **produtos avaliados, nunca verdade**. A avaliação usa só a
> amostra ouro (probabilística, estratificada, interpretada às cegas em Sentinel-2).

## Estrutura
```
PROTOCOLO.md  ENVIRONMENT.md  README.md  pyproject.toml  requirements*.txt
data/         sites/ (versionado), pilot/ (manifesto), reference/ (amostra ouro e filas); raw/ interim/ chips/ ignorados
src/bccgfm/   acquisition/ (S2, MCD64A1, FIRMS, MapBiomas, AlphaEarth), data/ (chips), reference/ (estratos,
              amostragem, pré-rotulagem, fila, exportação), eval/ (métricas, Olofsson, ECE, conformal, acordo), models/
models/       configs/ (U-Net baseline, Prithvi-EO-2.0 + LoRA, AlphaEarth leve); weights/ (ignorado)
eval/         metrics.yaml, tabela_custo.csv
experiments/  splits/ (S1–S4), label_efficiency/ (1, 5, 10, 25 e 100%)
scripts/      select_pilot_sites, run_pilot, smoke_prithvi_mps, sample_reference, prelabel_units, build_review_queue
tests/        testes do módulo de avaliação e da referência
docs/         referencias.md (verificadas em 10/12/2026)
```

## Uso rápido (Mac mini)
```bash
source .venv/bin/activate
python scripts/select_pilot_sites.py      # sítios piloto (FIRMS + IBGE)
python scripts/run_pilot.py               # S2, MCD64A1, FIRMS, MapBiomas (tentativa), AlphaEarth -> chips + manifesto
python scripts/smoke_prithvi_mps.py       # 1 forward do Prithvi-EO-2.0-BurnScars no MPS
python scripts/sample_reference.py --n 450
python scripts/prelabel_units.py --gfm prithvi_eo2_burnscars
python scripts/build_review_queue.py
pytest -q
```

## Resultados — Fase 3 (baselines, provisório)

Baselines do protocolo (limiar dNBR fixo 0,27 e ajustado no treino, AlphaEarth 64-d + regressão logística, U-Net
ResNet34 do zero) nos splits S1–S4, em 900 unidades prata com chip. Detalhes, ICs e tabela por fold:
[`eval/fase3_baselines/`](eval/fase3_baselines/README.md).

**Avisos (leia antes de citar qualquer número):**
1. **Referência = rótulos PRATA de alto consenso, NÃO a amostra ouro.** A avaliação contra o ouro (600 unidades, PROTOCOLO §4–§5) aguarda a interpretação cega do Nauber. Estes números são provisórios e servem para validar o pipeline, não como resultado do benchmark.
2. **As baselines dNBR são circulares contra a prata:** o dNBR é um dos votos do consenso (o dNBR do EE ≥ 0,20 reproduz 100% dos rótulos de consenso — ver `resumo.json`). O bom desempenho do dNBR aqui é inflado por construção.
3. **Desbalanceamento e poucos positivos:** subconjunto de 900 unidades com chip (175 queimadas, ~19%, sobreamostradas em relação aos 2,7% do consenso). O teste **S4 fora_CE tem só 3 queimadas em 118** — F1/IoU nele são essencialmente não informativos (IC 0–1). S3 Cerrado→Caatinga tem 35 positivos.
4. U-Net com 1 semente, sem pesos pré-treinados; AlphaEarth com regressão logística balanceada (classificador leve). Nenhum modelo de fundação foi ajustado (fine-tuning é Fase 4).

| split | baseline | F1 | IoU | Precisão | Recall | Acc. bal. | Kappa |
|---|---|---|---|---|---|---|---|
| S1 | aef_logreg | 0.931 | 0.871 | 0.920 | 0.946 | 0.963 | 0.914 |
| S1 | dnbr_fixo_027 | 0.888 | 0.801 | 0.859 | 0.923 | 0.944 | 0.861 |
| S1 | dnbr_limiar_tr | 0.897 | 0.817 | 0.854 | 0.951 | 0.956 | 0.873 |
| S1 | unet_scratch | 0.864 | 0.762 | 0.838 | 0.908 | 0.929 | 0.828 |
| S2 | aef_logreg | 0.906 | 0.828 | 0.882 | 0.932 | 0.947 | 0.877 |
| S2 | dnbr_fixo_027 | 0.939 | 0.884 | 0.923 | 0.955 | 0.965 | 0.920 |
| S2 | dnbr_limiar_tr | 0.944 | 0.895 | 0.924 | 0.966 | 0.971 | 0.927 |
| S2 | unet_scratch | 0.881 | 0.788 | 0.876 | 0.886 | 0.924 | 0.845 |
| S3 | aef_logreg | 0.803 | 0.671 | 0.742 | 0.879 | 0.906 | 0.751 |
| S3 | dnbr_fixo_027 | 0.847 | 0.744 | 0.794 | 0.921 | 0.942 | 0.820 |
| S3 | dnbr_limiar_tr | 0.861 | 0.765 | 0.786 | 0.968 | 0.963 | 0.836 |
| S3 | unet_scratch | 0.860 | 0.756 | 0.909 | 0.818 | 0.900 | 0.828 |
| S4 | aef_logreg | 0.690 | 0.582 | 0.636 | 0.762 | 0.853 | 0.656 |
| S4 | dnbr_fixo_027 | 0.751 | 0.651 | 0.692 | 0.950 | 0.954 | 0.727 |
| S4 | dnbr_limiar_tr | 0.759 | 0.663 | 0.679 | 0.979 | 0.966 | 0.735 |
| S4 | unet_scratch | 0.810 | 0.692 | 0.781 | 0.844 | 0.904 | 0.784 |

## Resultados — Fase 4 (eficiência de rótulo, provisório)

LoRA r=8 (backbone congelado; 0,45 M parâmetros treináveis no TerraMind e no Clay, 1,19 M no Prithvi) em Prithvi-EO-2.0-300M, TerraMind-1.0-base e Clay v1 base
(terratorch; os três carregaram), comparados com AlphaEarth logreg e U-Net do zero, com 25/50/100/200/todos os rótulos
de treino nos splits S1, S4 e S3 (250 execuções, Mac mini M4 MPS, ~1,5 h de treino, custo de nuvem 0).
**Avaliação contra a prata de alto consenso (provisória), NÃO contra o ouro.**

F1 médio (todos os rótulos → 25 rótulos):

| split | Prithvi LoRA | TerraMind LoRA | Clay LoRA | AlphaEarth logreg | U-Net |
|---|---|---|---|---|---|
| S1 | 0,947 → 0,828 | 0,949 → 0,846 | 0,948 → 0,907 | 0,931 → 0,777 | 0,864 → 0,681 |
| S4 | 0,903 → 0,800 | 0,885 → 0,681 | 0,895 → 0,726 | 0,690 → 0,560 | 0,810 → 0,516 |
| S3 | 0,896 → 0,545 | 0,854 → 0,613 | 0,920 → 0,702 | 0,803 → 0,676 | 0,860 → 0,641 |

Com todos os rótulos, Prithvi e Clay superam as baselines treinadas da Fase 3 (AlphaEarth logreg e U-Net) nos três splits;
o TerraMind também, exceto em S3 (0,854 contra 0,860 da U-Net). Com 100–200 rótulos, Prithvi e Clay já igualam ou superam
a U-Net treinada com todos os rótulos em S1 e S4. O maior ganho está em S4 (generalização entre estados): 0,90 contra 0,69
do AlphaEarth logreg. Ressalvas: S4 fora_CE tem só 3 positivos no teste;
uma seed; dNBR não entra nesta fase. Detalhes, ICs e curvas: [`eval/fase4_eficiencia_rotulos/`](eval/fase4_eficiencia_rotulos/README.md).


## Resultados — Fase 5 (conformal, auditoria de produtos e esqueleto do manuscrito, provisório)

**Tudo contra a prata de alto consenso (PROVISÓRIO, NÃO é ouro).** Mac mini M4, ~21 min de re-treino, custo de nuvem 0.

**Conformal split (MAPIE 1.6.0, LAC)** para Clay LoRA, Prithvi LoRA e AlphaEarth logreg em S1 e S4, calibrando em 20% do
treino de cada fold (modelo re-treinado nos 80% restantes, hiperparâmetros da Fase 4). Cobertura empírica (n = 900 por split):

| modelo | S1 90% | S1 95% | S4 90% | S4 95% |
|---|---|---|---|---|
| Clay LoRA | 0,888 | 0,950 | 0,867 | 0,950 |
| Prithvi LoRA | 0,882 | 0,957 | 0,877 | 0,960 |
| AlphaEarth logreg | 0,906 | 0,959 | 0,819 | 0,894 |

Tamanho médio do conjunto 0,87–0,98; conjuntos incertos {0,1} ≈ 0 (≤ 0,3%); a incerteza aparece como conjunto vazio
(2–17%), o comportamento esperado do LAC binário com classificador forte. A 95% os GFMs atingem a nominal nos dois splits; o
AlphaEarth falha em S4 (permutabilidade quebrada entre UFs). O Mondrian por classe eleva a cobertura de queimados de 0,83–0,89
para 0,91–0,95 a 90%. S4 fora_CE tem 3 positivos. Detalhes: [`eval/fase5_conformal/`](eval/fase5_conformal/README.md).

**Auditoria de MapBiomas Fogo c5.1, FireCCI51 e FireCCIS311.** Contra a prata o resultado é **circular** (os três produtos
são votos do consenso unânime): F1 = 1,000 onde há cobertura, que é de 100% (MapBiomas), 58% (FireCCI51, só 2019–2022) e 83%
(FireCCIS311, sem 2025) das 900 unidades. Na sensibilidade menos circular "deixa-o-produto-de-fora" (pool de 24.000):
MapBiomas F1 0,715 (precisão 0,648, recall 0,797), FireCCI51 0,908, FireCCIS311 0,926, com o MapBiomas pior no MA/Cerrado
(0,652). O script já roda contra o ouro (`--referencia ouro`) e hoje registra `ouro_indisponivel`.
Detalhes: [`eval/fase5_auditoria_produtos/`](eval/fase5_auditoria_produtos/README.md).

**Esqueleto do manuscrito** (só estrutura e tópicos, sem texto final): [`manuscrito_rascunho/`](manuscrito_rascunho/README.md).
