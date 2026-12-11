# INVENTARIO.md — arquivos fora do commit

Gerado em 10/12/2026 (horário de Fortaleza). Estes arquivos existem no disco do projeto, mas **não estão versionados** no git: são dados brutos pesados, rasters/chips binários, pesos de modelo, saídas intermediárias grandes, ou material retido. O hash curto permite conferir que a cópia local é a mesma registrada aqui.

Hash curto = primeiros 12 hex do SHA-256. Para diretórios, é o SHA-256 da lista ordenada de linhas `caminho_relativo tamanho_em_bytes sha256_do_arquivo` (um arquivo por linha, separadas por `\n`).

## Pesados / intermediários (fora do commit por tamanho)

| Caminho | Tipo | Tamanho | Hash curto | Método do hash | Descrição / fonte |
|---|---|---|---|---|---|
| `models/weights/prithvi_eo2_300m_burnscars/` | diretório, 5 arquivos | 1.2 GB (1297798696 bytes) | `d50b8fea424c` | sha256 da lista ordenada `caminho tamanho sha256` | Pesos do Prithvi-EO-2.0 300M BurnScars (Hugging Face), inferência zero-shot |
| `data/raw/firecci/FireCCI51/` | diretório, 56 arquivos | 37.4 MB (39267367 bytes) | `c4856c1b533f` | sha256 da lista ordenada `caminho tamanho sha256` | FireCCI51 (ESA CCI, CEDA): rasters mensais CL/JD, jun–dez 2019–2022 |
| `data/raw/firecci/FireCCIS311/` | diretório, 84 arquivos | 270.9 MB (284064184 bytes) | `ef32e12039bb` | sha256 da lista ordenada `caminho tamanho sha256` | FireCCIS311 (ESA CCI, CEDA): rasters mensais CL/JD, jun–dez 2019–2024 |
| `data/chips/` | diretório, 249 arquivos | 265.0 MB (277903403 bytes) | `806cd89c0701` | sha256 da lista ordenada `caminho tamanho sha256` | Chips S2 pré/pós + AlphaEarth: piloto (48 chips) e benchmark (U0001–U0003) |
| `data/interim/pilot/` | diretório, 30 arquivos | 260.2 MB (272815824 bytes) | `626cf27936e5` | sha256 da lista ordenada `caminho tamanho sha256` | Rasters intermediários do piloto MA/PI/CE 2024 (S2, AEF, dNBR, MCD64A1, MapBiomas) + recortes FIRMS |
| `data/raw/firms/viirs-snpp_2024_Brazil.csv` | arquivo | 147.1 MB (154270311 bytes) | `70bddaf02d8e` | sha256 do arquivo | FIRMS VIIRS S-NPP 2024, CSV anual do Brasil (arquivo bruto; >50 MB) |
| `data/raw/alphaearth/aef_index.parquet` | arquivo | 74.2 MB (77829744 bytes) | `f738e7d274ad` | sha256 do arquivo | Índice AlphaEarth Foundations (Source Cooperative) (>50 MB) |
| `data/interim/frame/` | diretório, 422 arquivos | 325.8 MB (341593019 bytes) | `e8b4f08c3e3d` | sha256 da lista ordenada `caminho tamanho sha256` | Saídas dos estratos GEE por tile-ano (JSON, 326 MB; ~59 MB comprimido), regeneráveis pelo script |
| `data/interim/frame_v0_dnbr010/` | diretório, 21 arquivos | 15.5 MB (16234295 bytes) | `12a4a154cef8` | sha256 da lista ordenada `caminho tamanho sha256` | Saídas GEE de uma versão anterior do frame (dNBR 0,10), superadas |

Total fora do commit por tamanho: 2.6 GB (2761776843 bytes).

## Retido por desenho do estudo (fora do repo público)

| Caminho | Arquivos | Tamanho | Hash curto | Motivo |
|---|---|---|---|---|
| `data/reference/benchmark/chave_NAO_ABRIR/` | 1 | 17 B (17 bytes) | `43d77015cde3` | Chave da reinterpretação cega. Existe, mas fica **retida até o fim da reinterpretação cega**: publicá-la agora quebraria o desenho cego do estudo. |

Observação: `data/raw/firms/modis_2024_Brazil.csv` (42,6 MB) e os parquets FIRMS recortados ao domínio (`data/raw/firms/domain/`) estão versionados normalmente.
