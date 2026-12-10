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
