# Protocolo — Benchmark Caatinga–Cerrado de área queimada para modelos de fundação geoespaciais (BCC-GFM)

*Versão 0.3 — 11/12/2026 — Prof. Nauber Gois (UNIFOR). Fase 1 (fundação). Documento vivo: toda mudança de desenho fica registrada na §10.*

> **Regra central.** MapBiomas Fogo (Coleção 5.1 e Monitor do Fogo), MCD64A1, FireCCI e FIRMS são **produtos avaliados**, nunca verdade. A única referência de avaliação é a **amostra ouro**: uma amostra probabilística estratificada interpretada às cegas em Sentinel-2 pré e pós-fogo (§4).

## 1. Pergunta científica

Modelos de fundação geoespaciais (Prithvi-EO-2.0, TerraMind, Clay) e embeddings AlphaEarth, pré-treinados ou ajustados majoritariamente fora do semiárido, **generalizam para mapear área queimada a 10 m na Caatinga e no Cerrado do MA, PI e CE (2019–2025)**? Com quantos rótulos locais, e com que calibração, eles superam e corrigem os produtos operacionais? E **quanta área queimada fica fora desses produtos**, estimada com estimadores de amostragem e IC?

Contexto verificado (ver `docs/referencias.md`): os benchmarks públicos de cicatriz para GFMs vêm dos EUA/Canadá ou de grandes eventos (HLS Burn Scars, ImpactMesh-Fire, arXiv:2605.04989). O MapBiomas Monitor do Fogo restringe o mapeamento a um buffer de 5 km em torno dos focos INPE. Os produtos MODIS perdem muitas cicatrizes pequenas nas savanas brasileiras. Não encontramos avaliação de Prithvi, Clay ou TerraMind na Caatinga, mas isso **ainda precisa de busca sistemática (Scopus/WoS)** antes de afirmar novidade.

## 2. Hipóteses

- **H1 — colapso parcial zero-shot.** Usados *zero-shot*, como o Prithvi-EO-2.0-300M-BurnScars ou o TerraMind-base-Fire, os GFMs perdem desempenho de forma substancial no semiárido em relação ao relatado nos benchmarks de origem. A perda é maior na Caatinga do que no Cerrado e maior em cicatrizes < 25 ha. *Teste:* F1/IoU ouro por bioma e classe de tamanho contra os valores de referência publicados e contra o ajuste local, com IC bootstrap por bloco.
- **H2 — eficiência de rótulo com LoRA.** O ajuste LoRA com **≤ 5% dos rótulos de treino** atinge **≥ 90% do F1** do *full fine-tuning* com 100%. *Teste:* curvas de 1, 5, 10, 25 e 100%, com 3 sementes, nos splits S2 e S3. A razão F1(LoRA, 5%) / F1(full, 100%) tem IC bootstrap, e o critério é o limite inferior ≥ 0,90.
- **H3 — AlphaEarth é fraco em cicatrizes pequenas e recentes.** Os embeddings anuais de 10 m com classificador leve têm omissão maior em cicatrizes < 25 ha e nas queimadas do fim da estação, quando o ano sintetizado tem poucas observações pós-fogo, do que os modelos bitemporais S2. *Teste:* omissão por classe de tamanho e por "dias entre o fogo e o fim do ano", na interação modelo × classe.
- **H4 — a calibração não transfere entre biomas, e o conformal estratificado restaura a cobertura.** Calibrado num bioma, o modelo tem ECE maior no outro, e a predição conformal *split* global fica abaixo da cobertura nominal (1−α) no bioma de destino. O conformal **estratificado (Mondrian)** por bioma × classe de tamanho, com poucas unidades de calibração locais, restaura a cobertura dentro de ±2 p.p. *Teste:* ECE e cobertura por estrato no split S3.

## 3. Área, período e dados

- **Área:** MA, PI e CE, nos biomas Cerrado e Caatinga (limites IBGE 1:250.000; UFs IBGE 2024).
- **Período:** 2019–2025 (Sentinel-2 L2A consistente). A estação de fogo principal vai de julho a novembro.
- **Imagens:** Sentinel-2 L2A (10 bandas + SCL) via STAC gratuito (Planetary Computer; *fallback* AWS Earth Search). Pares bitemporais pré e pós-fogo, com o *offset* de reflectância (+1000, baseline ≥ 04.00) removido.
- **Produtos avaliados:** MapBiomas Fogo Col. 5.1 (anual e mensal, Landsat 30 m), Monitor do Fogo (S2 10 m, mensal), MCD64A1 C6.1 (500 m), FireCCI51 (250 m) e FireCCI S311 (Sentinel-3, 300 m), focos FIRMS VIIRS (375 m) e MODIS (1 km).
- **Embeddings:** AlphaEarth Foundations `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` (64-d, 10 m), pelo GEE ou pelo espelho público da Source Cooperative (CC-BY 4.0).
- **Modelos:** dNBR com limiar; U-Net bitemporal do zero; Prithvi-EO-2.0-300M (zero-shot BurnScars, só decoder, LoRA, *full FT* e inicialização aleatória como ablação); TerraMind-1.0-base (S2 e S2+S1+DEM); Clay v1.5; AlphaEarth com classificador leve.

## 4. Desenho do benchmark e da referência

### 4.1 Unidade e quadro amostral
- **Unidade:** um plot de 3 × 3 pixels S2 (30 m × 30 m = 0,09 ha), centrado num pixel de 10 m. A população é a grade completa de plots não sobrepostos de cada ano × UF × bioma, dentro da máscara de vegetação natural e uso agropecuário. Água e área urbana são excluídas.
- **Intervalo de referência:** por ano, o par S2 pré (início da estação) e pós (fim da estação). Para a datação há uma janela de ~30 dias definida pelo intérprete.

### 4.2 Estratos (evidência automática × bioma; no benchmark completo, também × ano × UF)
| Estrato | Definição (produtos **avaliados**, usados só para estratificar) | Papel |
|---|---|---|
| E1_consenso | ≥ 2 produtos de área marcam queimado | acurácia do usuário dos produtos |
| E2_um_produto | exatamente 1 produto de área marca queimado | divergência entre produtos |
| E3_so_foco | nenhum produto de área, mas há foco FIRMS a ≤ 1 km no intervalo | queimada com foco e sem área |
| E4_so_espectral | nenhum produto nem foco, mas dNBR ≥ 0,10 | **queimada "escondida"** (omissão) |
| E5_sem_evidencia | nenhum sinal | omissão residual; é o maior estrato |

As **células sem foco** (E4, E5) entram obrigatoriamente na amostra. Sem elas, a omissão dos produtos condicionados a focos não é estimável.

### 4.3 Splits
- **S1 — espacial em blocos:** blocos de 50 × 50 km em 5 folds, estratificados por UF × bioma, com buffer de 2 km.
- **S2 — temporal:** treino em 2019–2022 e teste em 2023–2025.
- **S3 — inter-bioma:** Cerrado → Caatinga e Caatinga → Cerrado.
- **S4 — leave-one-state-out:** MA, PI e CE.

Definições em `experiments/splits/*.yaml`. As unidades ouro pertencem ao bloco, ano, bioma e UF em que caem. **Nenhuma unidade ouro é usada em treino ou calibração do fold em que é teste.** A calibração conformal usa uma partição separada das unidades ouro do domínio de destino, sorteada dentro dos estratos, e o relatório deixa claro o que é calibração e o que é teste.

## 5. Métricas
- **Pixel/plot, contra o ouro:** F1 e IoU da classe queimado, omissão (1 − acurácia do produtor) e comissão (1 − acurácia do usuário). Tudo **ponderado pelos pesos amostrais** (1/π_h) e reportado por **classe de tamanho da cicatriz**: < 25, 25–250, 250–1000 e > 1000 ha (o tamanho vem do polígono interpretado ou, para FP, do polígono predito). Os IC 95% são por bootstrap estratificado, reamostrando unidades dentro do estrato e blocos entre estratos.
- **Área, no estilo de Olofsson:** área queimada estimada pelo estimador estratificado, A·Σ_h W_h ȳ_h com W_h = N_h/N, com EP e IC 95%. Acurácias global, do usuário e do produtor vêm do estimador de razão de Stehman (2014), válido quando os estratos **não coincidem** com as classes do mapa avaliado. Também se reporta o viés de área de cada produto (área mapeada − área estimada). Implementação em `src/bccgfm/eval/olofsson.py`.
- **Calibração:** ECE com 15 bins e diagramas de confiabilidade por bioma, UF e classe de tamanho.
- **Conformal:** cobertura empírica e tamanho médio do conjunto, para α = 0,05 e 0,10, por estrato (bioma × tamanho × evidência), nas versões global e estratificada (`src/bccgfm/eval/conformal.py`).
- **Custo:** tabela com parâmetros totais e treináveis, tempo de treino e inferência por chip, memória de pico, energia estimada e custo de nuvem (US$ 0 nesta fase), em `eval/tabela_custo.csv`.
- **Acordo da referência:** concordância e kappa de Cohen **intra-intérprete** (§10), com IC bootstrap.

## 6. Tamanho da amostra
São 300–600 unidades ouro, com alocação de **mínimo de 40–50 por estrato** e o restante proporcional a √N_h (compromisso entre precisão de área e acurácia do usuário). Com n_h ≥ 50 e uma proporção próxima de 0,5, o EP por estrato fica ≤ 0,07. Com 450 unidades, o EP da proporção global fica abaixo de 0,02 nos cenários do piloto. Se o orçamento de interpretação exigir, há uma **segunda fase**: a amostra pode ser estendida com o mesmo desenho e semente (amostras aninhadas), sem quebrar as probabilidades de inclusão.

## 7. Riscos e mitigação
- **Rótulos prata enviesados para os produtos:** eles nunca avaliam, e a auditoria aleatória de 10% estima a taxa de erro deles.
- **Nuvem e fumaça:** são poucas na estação seca. Usa-se a máscara SCL, e as unidades sem par válido ficam como "não interpretável" e entram como não-resposta no estimador.
- **Novidade:** fazer busca sistemática antes da submissão.
- **Licenças:** CC-BY no AlphaEarth e no ImpactMesh. Conferir as licenças do MapBiomas, do Prithvi e do TerraMind antes de publicar os pesos.
- **Acesso:** MapBiomas e AlphaEarth oficial dependem do GEE. Desde 10/12/2026 o acesso usa o projeto Cloud `benchmark-caatinga-cerrado`, registrado no Earth Engine para uso **não comercial** (nível Comunidade, sem billing); ver `ENVIRONMENT.md`.

## 8. Entregáveis abertos
O código, o conjunto ouro (coordenadas, rótulos, estratos e pesos), os rótulos prata com procedência, os pesos LoRA e as tabelas de custo vão para Zenodo e Hugging Face. Revistas-alvo: RSE → ISPRS J → IEEE TGRS/JAG. Communications Earth & Environment entra se a área "escondida" for expressiva.

## 9. Fases
1. **Fundação (esta):** protocolo, estrutura, ambiente, piloto de dados e ferramentas de referência.
2. Aquisição 2019–2025, quadro amostral completo, sorteio ouro e interpretação.
3. Zero-shot e linhas de base (H1, H3).
4. LoRA e curvas de rótulo (H2), com o custo estimado antes de qualquer rodada pesada.
5. Calibração e conformal (H4), estimativa de área e redação.

## 10. Mudança de desenho (10/12/2026): referência com um único intérprete

**Motivo.** Não há equipe de rotulagem. O desenho original previa dupla interpretação de ≥ 20% e referência densa, o que não é viável para uma pessoa só. A referência foi redesenhada para ser **executável por um único intérprete**, mantendo a validade estatística das estimativas.

**10.1 Referência ouro = amostra probabilística, nunca parede a parede.** São **300–600 unidades** (plots de 30 m), sorteadas pelo desenho estratificado da §4.2 (`scripts/sample_reference.py`). Cada unidade tem estrato *h*, população N_h, tamanho n_h, **probabilidade de inclusão π_h = n_h/N_h** e **peso w = 1/π_h = N_h/n_h**. A soma dos pesos é igual a N. A interpretação é feita por uma pessoa em QGIS (`interpretacao_cega.gpkg`) ou no Collect Earth (`collect_earth.csv`), com S2 pré e pós em falsa-cor (B12/B8A/B04) e os focos FIRMS como camada de apoio. A pessoa registra queimado (0/1), confiança (1–3), data aproximada, cobertura e observações. **O intérprete não vê estrato, peso nem pré-rótulos**, e a ordem das unidades é aleatória. Os estimadores são os da §5: área queimada Â = A·Σ_h W_h ȳ_h, com V̂(p̂) = Σ_h W_h² s_h²/n_h; acurácias do usuário e do produtor por estimador de razão (Stehman 2014); omissão e comissão dos produtos com IC 95%.

**10.2 Pré-rotulagem automática e fila de revisão ativa (só fora do ouro).** O dNBR (pseudo-probabilidade logística) e um GFM *zero-shot* (gancho `prithvi_eo2_burnscars`) pré-rotulam um **pool de unidades de treino** fora da amostra ouro (`scripts/prelabel_units.py`). A fila (`scripts/build_review_queue.py`) ordena por **prioridade = 0,5·incerteza + 0,5·divergência**, em que incerteza = 1 − |2p̄ − 1| e divergência = desvio-padrão normalizado dos votos de dNBR, GFM, MapBiomas, MCD64A1, FireCCI e FIRMS. **A pessoa só revisa as unidades incertas ou divergentes**, dentro de um orçamento (padrão de 300 unidades). As unidades de **alto consenso** (votos unânimes, incerteza < 0,3 e ≥ 2 votos) viram **rótulos prata**. Uma **auditoria aleatória de 10%** das unidades de consenso, limitada a 25% do orçamento de revisão, também vai para a fila, para estimar a taxa de erro do prata. As auditadas deixam de ser prata até serem revisadas.

> *Por que a amostra ouro é interpretada por inteiro.* Se as unidades de consenso da amostra ouro fossem puladas, a referência herdaria o erro dos produtos justamente onde eles concordam, e o estimador de comissão ficaria enviesado. Por isso a fila ativa vale para o **pool de treino**, e as 300–600 unidades ouro são todas interpretadas, às cegas. É uma carga de ~10–20 h para uma pessoa, a 1–2 min por unidade.

**10.3 Rótulos prata por consenso entre produtos, fora do ouro.** Também viram prata as áreas fora da amostra ouro em que os produtos avaliados (MapBiomas Fogo, MCD64A1, FireCCI e FIRMS como suporte de presença) e os pré-rótulos concordam. Eles **só treinam**. Os produtos continuam sendo produtos avaliados, e **o ouro é a única referência de avaliação**. Cada rótulo prata guarda a procedência (quais fontes votaram e em que sentido), e o *buffer* espacial em torno das unidades ouro (≥ 1 bloco do split) impede vazamento.

**10.4 Acordo INTRA-intérprete.** Uma **reinterpretação cega de 15% da amostra ouro** é feita pelo **mesmo intérprete**, ≥ 2 semanas depois, com novos IDs (`R-xxxx`) e ordem embaralhada (`reinterpretacao_cega_15pct.gpkg`). A chave de correspondência fica num arquivo separado. Reportam-se a concordância e o kappa de Cohen, com IC bootstrap (`src/bccgfm/eval/agreement.py`).

**Limitações declaradas.** (i) O acordo é **intra-intérprete**: mede consistência, não viés sistemático do intérprete, e não substitui o acordo inter-intérpretes. (ii) Há um único intérprete, então um viés de julgamento, por exemplo em queimadas antigas ou de baixa severidade, afeta toda a referência. Isso é mitigado com protocolo escrito de interpretação, chave de casos-tipo com imagens, campo de confiança, análise de sensibilidade excluindo unidades de confiança 1 e, se surgir colaborador, uma reinterpretação externa de uma subamostra. (iii) O prata pode herdar vieses dos produtos, o que é mitigado pela auditoria de 10% e por nunca usá-lo em avaliação. (iv) Unidades "não interpretáveis" são tratadas como não-resposta, com ajuste de peso no estrato.

**O que mudou em relação à v0.1.** Saiu a dupla interpretação de ≥ 20%. Entrou o acordo intra-intérprete de 15%. Ficou explícita a separação ouro/prata. Foram criados a fila ativa e os scripts `sample_reference.py`, `prelabel_units.py` e `build_review_queue.py`, além do módulo `src/bccgfm/reference/`.

## 11. Quadro amostral e sorteio da Fase 2 (refeito em 11/12/2026)

**Problema encontrado.** O primeiro sorteio (commit `c0707bc`, 10/12/2026 19:46) foi feito sobre um quadro **parcial**: `resumo_sorteio.json` registrava `arquivos_quadro: 18` de 511 (ano × tile de 1°). Eram os tiles do oeste (lon ≤ −40°, MA/PI) de 2019 e um tile de 2024, gerados por uma versão anterior do quadro (dNBR ≥ 0,10, hoje em `data/interim/frame_v0_dnbr010/`). Nenhum tile do CE estava pronto, e o sorteio não foi refeito quando o quadro novo terminou. Além disso, o quadro novo (dNBR ≥ 0,20) ficou com **422/511** arquivos: o log contava "511/511" porque o contador incluía as 211 tentativas que falharam com HTTP 429 (`Exceeded Earth Engine concurrency limit … Restricted Mode`). Faltavam 89 lotes, principalmente de 2020 (36) e 2021 (38).

**Limiar espectral do quadro.** A evidência espectral do estrato usa dNBR ≥ **0,20** (`gee_strata.DNBR_THR`). Com 0,10, a versão v0 do quadro marcava ~50% das unidades sem outra evidência por causa da fenologia da estação seca (Caatinga decídua).

**Correção.** Os 89 lotes foram refeitos no próprio Earth Engine (projeto não comercial, sem billing) com concorrência menor (`--workers 4` e depois `--workers 2`). O quadro ficou com **511/511 arquivos reais**, todos com histograma. O Planetary Computer não foi necessário. Ele também não substitui o EE no quadro, porque o MapBiomas Fogo e o MapBiomas Cobertura só estão acessíveis pelo GEE. **Regra nova:** o sorteio só roda com o quadro completo (`arquivos_quadro` = 511), e essa contagem é checada a partir dos arquivos, não do contador do log.

**Sorteio refeito** (`scripts/draw_benchmark_sample.py`, **semente 20261210**, registrada em `resumo_sorteio.json`):
- População: 4.783.974.516 unidades de 30 m × ano (2019–2025, MA/PI/CE, Cerrado e Caatinga). São **30 estratos** (bioma × uso × classe de tamanho da evidência).
- **Ouro: 600 unidades** em 2 lotes. O lote 1 tem 449 unidades e é uma subamostra estratificada válida sozinha (a alocação de 450 com mínimo de 9 por estrato arredondou para 449). O mínimo é de **12 por estrato**, e o restante é proporcional a √N_h, com n_h entre 12 e 38. Com 30 estratos e no máximo 600 unidades, o mínimo de 40–50 da §6 não cabe: 30 × 40 = 1.200. A §6 vale para o desenho de 5 estratos de evidência, e aqui fica o compromisso √N_h com piso de 12.
- **Pool prata: 24.000 unidades**, fora das supercélulas ouro, com os mesmos 30 estratos e nenhuma supercélula repetida com o ouro.
- A UF e o ano não são estratos, mas aparecem na amostra pela hipergeométrica sobre as células ano × tile. Por UF, o ouro tem CE 140, MA 223 e PI 237. Por ano, de 2019 a 2025: 74, 84, 80, 101, 74, 89 e 98.
- A chave da reinterpretação cega de 15% (90 unidades, semente 20261211) foi regenerada em `chave_NAO_ABRIR/`, **fora do repositório**.
- **Pré-rotulagem do pool prata** (`scripts/prelabel_benchmark.py`, dNBR ≥ 0,20). As 24.000 unidades foram pré-rotuladas. **6.819** viraram prata de alto consenso (183 queimado e 6.636 não queimado) e 17.106 ficaram incertas ou divergentes. A fila de revisão tem **300** unidades (225 incertas ou divergentes e 75 de auditoria de 10%). **Sem voto GFM:** a amostra nova ainda não tem chips S2 (`scripts/build_unit_chips.py` não foi rodado para ela), e o voto `v_gfm` entra quando os chips existirem. O dNBR de plot marca 41% do pool como queimado, contra 3–5% dos produtos, o que é consistente com o efeito da Caatinga decídua. Por isso o dNBR sozinho raramente forma consenso.
- **Splits** (`scripts/build_splits.py`, semente 20261210): são 298 blocos de 50 km. Todos os folds e destinos têm teste não vazio, com S4 fora CE = 140. Nenhum chip de treino se sobrepõe a um de teste no S1, e nenhuma prata de treino no S2 fica no mesmo local de um ouro de teste. As 1.083 pratas que sobrepõem chips ouro ficam fora do treino. O S2 usa a validação de 2022 por blocos (16 ouro e 170 prata).
- A amostra de 10/12 (592 ouro e 2.980 prata) está **invalidada**. Ela fica só no histórico do git, e os chips U0001–U0003 dela foram arquivados como `*_v0_amostra_parcial`.

## 12. Referências
**Verificadas na web em 10/12/2026** (lista completa com URLs em `docs/referencias.md`): Szwarcman et al., Prithvi-EO-2.0 (arXiv:2412.02732); Jakubik et al., TerraMind (arXiv:2504.11171); Brown et al., AlphaEarth Foundations (arXiv:2507.22291); LoRA de GFMs para incêndios com Sentinel-2 (arXiv:2605.04989); SHRUG-FM (arXiv:2511.10370); PANGAEA (arXiv:2412.04204); Alencar et al. 2022, Remote Sensing 14(11):2510 (doi:10.3390/rs14112510); Roteta et al. 2019, RSE 222:1–17 (doi:10.1016/j.rse.2018.12.011); ATBD MapBiomas Fogo Col. 4 e 5.1; método do Monitor do Fogo; avaliação MCD64 no Cerrado (JAG 2019); ImpactMesh-Fire / TerraMind-base-Fire (HF).

**Referências metodológicas clássicas** (não estavam na lista verificada; conferir o DOI antes da submissão): Olofsson et al. 2014, *Good practices for estimating area and assessing accuracy of land change*, RSE 148:42–57; Stehman 2014, *Estimating area and map accuracy for stratified random sampling when the strata are different from the map classes*, IJRS 35(13):4923–4939; Guo et al. 2017, *On Calibration of Modern Neural Networks*, ICML (arXiv:1706.04599); Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction* (arXiv:2107.07511); Hu et al., *LoRA* (arXiv:2106.09685); Key & Benson 2006, *Landscape Assessment* (FIREMON, USDA RMRS-GTR-164-CD).
