# Piloto de dados (10/12/2026)

Há 3 sítios de 10,24 × 10,24 km (`data/sites/pilot_sites.geojson`), escolhidos pela célula de 0,1° com mais focos VIIRS em set–out/2024 dentro do estado e do bioma-alvo. **Esse é só o critério do piloto.** O benchmark sorteia unidades probabilisticamente, inclusive sem foco.

| UF | Bioma | Centro | S2 pré | S2 pós | Chips 256² | Focos VIIRS (pré→pós) | MCD64A1 queimado (fração) | dNBR > 0,27 (diagnóstico) |
|---|---|---|---|---|---|---|---|---|
| MA | Cerrado | −45,15; −7,35 | 2024-08-16 | 2024-10-10 | 16 | 188 | 0,50 | 0,19 |
| PI | Caatinga | −43,45; −8,55 | 2024-07-09 | 2024-10-22 | 16 | 497 | 0,46 | 0,43 |
| CE | Caatinga | −38,85; −6,45 | 2024-07-31 | 2024-10-09 | 16 | 27 | 0,10 | 0,02 |

- O `manifest_pilot.csv/.parquet` tem 48 chips, com chip_id, UF, bioma, EPSG, limites UTM e WGS84, datas, IDs das cenas S2, fração válida (SCL), contagem de focos, frações de diagnóstico, status de cada fonte, `label_status` e caminhos dos arquivos.
- Funcionaram: S2 L2A (Planetary Computer), MCD64A1 (Planetary Computer), FIRMS VIIRS e MODIS (CSV por país) e AlphaEarth 2024 (Source Cooperative). O MapBiomas Fogo ficou **bloqueado** (ver ENVIRONMENT.md).
- O dNBR e o MCD64A1 aqui são **diagnóstico ou produto avaliado**, não rótulo. Os chips estão sem referência até a interpretação ouro.
- Na amostra ouro do piloto (`data/reference/pilot/`), foram 450 unidades em 8 estratos (bioma × evidência), com π_h entre 0,0007 e 0,06. O pool prata teve 6.000 unidades: 3.085 de alto consenso viraram prata, 2.915 ficaram incertas ou divergentes, e a fila exportada tem 300 (225 por prioridade e 75 de auditoria). A reinterpretação cega tem 68 unidades (15%).
