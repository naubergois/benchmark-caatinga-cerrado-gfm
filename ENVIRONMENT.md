# Ambiente — Mac mini (10/12/2026)

- **Máquina:** Mac mini. O `sysctl machdep.cpu.brand_string` informa "Apple M6" (o projeto chama de M4), com 16 GB de RAM e macOS 27.0.
- **Python:** 3.12.16 gerenciado pelo **uv 0.13.13** (`~/.local/bin/uv`). O venv fica em `.venv/` dentro do projeto. O Python do sistema (3.9.6) não foi usado.
- **Recriar:** `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt`. As versões exatas estão em `requirements-lock.txt` (181 pacotes).

## Instalado (todos importam sem erro)
| Pacote | Versão | Pacote | Versão |
|---|---|---|---|
| torch | 2.15.0 | rasterio (GDAL 3.12.2) | 1.5.2 |
| torchvision | 0.29.2 | mapie | 1.6.0 |
| terratorch | 1.2.16 | pystac-client | 0.9.1 |
| peft | 0.22.0 | planetary-computer | 1.0.0 |
| torchgeo | 0.10.1 | odc-stac | 0.5.3 |
| lightning | 2.6.6 | stackstac | 0.5.1 |
| timm | 1.0.32 | geopandas | 1.2.1 |
| segmentation-models-pytorch | 0.6.0 | earthengine-api | 1.7.56 |
| huggingface-hub | 2.7.0 | xarray | 2026.12.0 |
| numpy | 2.5.5 | scipy | 1.18.1 |
| pyarrow | 26.0.1 | pytest | 9.2.0 |

**Falhas de instalação:** nenhuma. Não foi preciso usar alternativa para nenhum pacote. O conformal foi implementado em código próprio (`src/bccgfm/eval/conformal.py`), para ter controle do Mondrian por estrato. O MAPIE 1.6.0 está instalado para comparação.

## MPS
- `torch.backends.mps.is_available()` = **True** e `is_built()` = **True**.
- **Smoke test** (`scripts/smoke_prithvi_mps.py`, resultado em `data/pilot/smoke_prithvi_mps.json`): Prithvi-EO-2.0-300M-BurnScars (HF `ibm-nasa-geospatial`, 1,3 GB, download livre) montado pelo `EncoderDecoderFactory` do TerraTorch. Foram 324,2 M de parâmetros, **0 chaves faltando e 0 inesperadas** no `load_state_dict`. Um forward de um chip de 1×6×256×256 no **MPS** levou 1,4 s e devolveu 1×2×256×256. Não houve treino.

## Bloqueios
1. **MapBiomas Fogo (Col. 5.1 e Monitor do Fogo):** as URLs de download direto que o próprio MapBiomas publica (`storage.googleapis.com/mapbiomas-public/initiatives/brasil/collection_10/fire-col5/...`) devolveram **HTTP 403 AccessDenied** para acesso anônimo em 10/12/2026. As URLs da Col. 4 (`collection_9/fire-col4/...`) também. A rota GEE (assets `projects/mapbiomas-public/assets/brazil/fire/collection5_1/...`) exige credencial do Earth Engine, que **não existe** neste Mac (não há `~/.config/earthengine/credentials`). Observação: `ee.Initialize()` sem credencial **trava** em vez de falhar, por isso o piloto checa o arquivo antes. **Para destravar:** `earthengine authenticate` com uma conta Google, mais um projeto Cloud registrado no Earth Engine (uso não comercial é gratuito). Depois disso, `mapbiomas_fogo.export_gee()` já está pronto.
2. **AlphaEarth oficial (GEE):** a mesma credencial. *Contorno usado:* o espelho público da Source Cooperative (`tge-labs/aef`, CC-BY 4.0, "não suportado oficialmente pelo Google"), que funcionou sem login. A leitura leva ~2 min por sítio de 10 km.
3. **FireCCI51 / FireCCI S311:** ainda não foram baixados (é a Fase 2; o acesso é aberto via ESA CCI/CEDA). No piloto eles entram como NaN e não votam.
4. **FIRMS API:** não há `FIRMS_MAP_KEY`. *Contorno:* o CSV anual por país (`/data/country/`), sem chave, que funcionou para VIIRS S-NPP e MODIS 2024.
5. **NASA Earthdata:** não foi necessário. O MCD64A1 veio do Planetary Computer (`modis-64A1-061`), sem login. Não há `~/.netrc`.
6. **Consequência no piloto:** sem MapBiomas e FireCCI, o estrato **E1_consenso** (≥ 2 produtos de área) ficou vazio. Só o MCD64A1 vota como produto de área.

## Uso de disco (dados não versionados)
`data/raw` 349 MB, `data/interim` 261 MB, `data/chips` 250 MB, `models/weights` 1,2 GB. Não houve nuvem paga.
