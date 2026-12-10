# Dados

**Nada de dado bruto vai para o git** (ver `.gitignore`). Versionam-se só definições pequenas: sítios, manifestos e amostras.

| Pasta | Conteúdo | Git |
|---|---|---|
| `raw/` | downloads originais (FIRMS CSV, IBGE, índice AlphaEarth, …) | não |
| `interim/` | cubos por sítio (S2 pré/pós, MCD64A1, MapBiomas Fogo, AEF, dNBR diagnóstico) | não |
| `chips/` | chips 256×256 por fonte | não |
| `sites/` | `pilot_sites.geojson` (definição dos sítios) | sim |
| `pilot/` | `manifest_pilot.csv/.parquet`, `pilot_log.json`, `smoke_prithvi_mps.json`, `mapbiomas_pilot_summary.json` | sim |
| `reference/<nome>/` | amostra ouro, planilhas cegas, fila de revisão, reinterpretação 15% | sim (exceto parquets grandes) |

## Fontes e acesso (situação em 10/12/2026)
| Fonte | Papel | Acesso usado | Login? |
|---|---|---|---|
| Sentinel-2 L2A | imagem | Planetary Computer STAC (fallback Earth Search) | não |
| MCD64A1 C6.1 | **produto avaliado** | Planetary Computer `modis-64A1-061` | não |
| FIRMS VIIRS/MODIS | **produto avaliado** / apoio | CSV anual por país (`/data/country/`) | não (API exige `FIRMS_MAP_KEY`) |
| MapBiomas Fogo 5.1 / Monitor | **produto avaliado** | GEE, projeto `benchmark-caatinga-cerrado` (não comercial; GCS público segue 403) | sim (conta Google, credencial fora do repo) |
| FireCCI51 / S311 | **produto avaliado** | CEDA/ESA CCI (script na Fase 2) | não baixado |
| AlphaEarth (anual) | embedding | Source Cooperative (espelho CC-BY) ou GEE | não (espelho) |
| IBGE biomas/UF | estratificação | geoftp.ibge.gov.br | não |

## Fluxo da referência (um intérprete)
1. `scripts/sample_reference.py` → amostra ouro estratificada com π_h e pesos (+ planilha cega, GPKG, CSV Collect Earth).
2. `scripts/prelabel_units.py [--gfm prithvi_eo2_burnscars]` → pré-rótulos (dNBR + GFM zero-shot) do pool prata.
3. `scripts/build_review_queue.py` → fila ativa (incerto/divergente + auditoria de 10%), rótulos prata e subconjunto cego de 15% para acordo intra-intérprete.

A amostra do piloto válida para interpretação é `reference/pilot_mb/` (com MapBiomas, E1 preenchido); `reference/pilot/` é a versão anterior, sem MapBiomas.

No piloto, o "quadro amostral" é só os 3 sítios de 10 km. O sorteio real usa a área de estudo inteira por ano.
