# Esqueleto do manuscrito (RASCUNHO — só estrutura e notas em tópicos, sem texto final)

> **Status (12/12/2026):** por decisão do Nauber, a **avaliação principal** do artigo usa a **referência amostral
> interpretada por IA (não é ouro humano)**: as 600 unidades da amostra probabilística estratificada, interpretadas por
> um único assistente de IA em 11/12/2026. Resultados em `eval/referencia_ia/` (todas as tabelas com o código interno
> `referencia=ia_NAO_OURO`). Em todo o texto, figuras e tabelas, a referência deve ser chamada de "referência amostral
> interpretada por IA (não é ouro humano)" — nunca de ouro humano. Os resultados contra a prata de alto consenso
> (Fases 3–5, `eval/fase3_baselines/`, `eval/fase4_eficiencia_rotulos/`, `eval/fase5_*/`) ficam como
> **secundários/provisórios** ou no suplemento. A planilha de interpretação humana (`interpretacao.csv`) segue vazia e
> intacta: um ouro humano é trabalho futuro possível. Nada aqui é texto para submissão.

Alvo: RSE / ISPRS J / IEEE TGRS / JAG (PROTOCOLO.md). Título provisório (a decidir):
*"Do geospatial foundation models generalize to semi-arid burned-area mapping? A label-efficient, calibrated
benchmark for the Caatinga and Cerrado"*.

## 0. Resumo (tópicos)
- Lacuna: GFMs avaliados em benchmarks temperados/úmidos; semiárido (Caatinga) e transição Cerrado sem referência probabilística.
- O que fazemos: benchmark aberto MA/PI/CE 2019–2025, amostra probabilística estratificada de 600 unidades interpretada por IA às cegas em Sentinel-2, 4 splits (espacial, temporal, inter-bioma, UF fora).
- Resultados-chave (referência IA, `eval/referencia_ia/`):
  - Área queimada 2019–2025: 16,0 Mha (IC 95% 7,4–26,0); Cerrado 11,6, Caatinga 4,4 Mha.
  - Produtos (F1): FireCCI51 0,59; FireCCIS311 0,52; MCD64A1 0,50; MapBiomas Fogo 0,40.
  - Modelos (F1): Clay LoRA 0,57; Prithvi LoRA 0,50; TerraMind LoRA 0,44; AlphaEarth logreg 0,37; U-Net 0,21; dNBR 0,20.
  - Conformal: cobertura global 0,89–0,94 a 90% e 0,94–0,98 a 95%; classe queimada 0,69–0,77 nos GFMs a 90%.
- Mensagem: [a definir]; sempre com a ressalva de 17 unidades queimadas e ICs largos.

## 1. Introdução
- Fogo no Cerrado/Caatinga: relevância (emissões, degradação, política pública — MapBiomas Fogo, PrevFogo).
- Produtos operacionais (MapBiomas Fogo, MCD64A1, FireCCI51, FireCCIS311) divergem no semiárido; omissão de cicatrizes pequenas.
- GFMs (Prithvi-EO-2.0, TerraMind, Clay, AlphaEarth) e ajuste eficiente (LoRA); pouca evidência fora do domínio de origem.
- Incerteza: conformal como garantia de cobertura; não testado em área queimada no semiárido.
- Contribuições (H1–H4 do PROTOCOLO §2) + dados/código abertos.

## 2. Área de estudo e dados
- MA, PI, CE; biomas Caatinga e Cerrado; 2019–2025; janela jul–nov.
- Sentinel-2 L2A (pré/pós), AlphaEarth 64-d, FIRMS, MCD64A1, MapBiomas Fogo c5.1, FireCCI51 (2019–2022), FireCCIS311 (2019–2024).
- Fig. 1 (mapa da área, estratos e unidades).
- Tab. 1 (fontes, resolução, período, papel: entrada vs produto avaliado).

## 3. Métodos
### 3.1 Desenho amostral e referência
- Unidade = plot 30×30 m; quadro EE 511 tiles; estratos bioma × uso da terra × classe de evidência (30 estratos; PROTOCOLO §4, §11).
- Amostra de 600 unidades (lote 1 = 449; lote 2 completa 600), IDs cegos U0001–U0600 em ordem aleatória; pesos w = N_h/n'_h.
- **Referência principal = referência amostral interpretada por IA (não é ouro humano).** Protocolo da interpretação por IA (descrição factual a partir das notas de trabalho):
  - Feita em 11/12/2026 por um único assistente de IA, a pedido do Nauber, sobre o pacote de interpretação cega (só Sentinel-2 e focos FIRMS; sem produtos, estratos ou pré-rótulos prata).
  - Entrada visual: montagens geradas dos rasters do pacote (`pre_tc`, `pos_tc`, `pre_fc` B12/B8A/B4, `pos_fc`, `dnbr`), 8 unidades por imagem, 75 imagens. Cada linha da montagem traz: zoom de ~480 m de pré/pós em cor natural e em falsa-cor e do dNBR, com o plot de 30 m marcado; contexto de 2,56 km pré e pós em falsa-cor; cabeçalho com ID, ano, datas pré/pós, dNBR médio do plot, nº de pixels do plot com dNBR ≥ 0,27, nº de pixels sem dado, nº de focos FIRMS no chip e distância/data do foco mais próximo.
  - Ordem: lote 1 por ID, depois lote 2 por ID.
  - Saída: os mesmos campos da planilha de interpretação (ref_queimado 0/1/NI, confiança 1–3, data aproximada do fogo, fração queimada do plot, caso difícil, observação), gravados em arquivo separado (`interpretacao_ia.csv`, não versionado), com `interprete = "IA_assistente (não é ouro humano)"`.
  - Os códigos de caso difícil usados (ex.: `caatinga_decidua`, `colheita_preparo`, `solo_exposto`, `nuvem_fumaca`, `cicatriz_antiga`, `rebrota`) seguem o GUIA-INTERPRETACAO.md; as observações citam dNBR, cor da falsa-cor, carvão e focos.
  - Resultado: 554 não queimadas, 17 queimadas, 29 NI (NI quase todos por nuvem/sombra sobre o plot). As 17 queimadas: 13 em T4 (≥ 250 ha), 3 em T2, 1 em T3; nenhuma em T0/T1, no CE ou em 2025.
  - Sem reinterpretação e sem segundo intérprete: não há acordo intra- nem inter-intérpretes para a referência IA.
- Pool prata 24.000; prata de alto consenso (unanimidade de votos) usada só para TREINO e como avaliação secundária/provisória.
- Notas: circularidade da prata com dNBR e com os produtos (ver §3.5 e Fase 5); os modelos foram treinados na prata e avaliados na referência IA.
- Ouro humano: a planilha `interpretacao.csv` (interpretação humana cega) não foi preenchida; permanece como trabalho futuro possível (`--referencia ouro`).
### 3.2 Splits
- S1 blocos espaciais (5 folds, buffer), S2 temporal (2023–2025 teste), S3 inter-bioma (2 direções), S4 UF fora (MA/PI/CE).
- Na referência IA as métricas são do desenho amostral (sem split): os modelos treinados em cada split/orçamento da prata são aplicados às 600 unidades.
### 3.3 Modelos
- Baselines: dNBR fixo 0,27 e ajustado; AlphaEarth + logreg; U-Net ResNet34 do zero.
- GFMs com LoRA r=8 (backbone congelado): Prithvi-EO-2.0-300M (bitemporal nativo), TerraMind-1.0-base e Clay v1 (siameses); cabeça leve.
- Eficiência de rótulo: 25/50/100/200/todos.
### 3.4 Incerteza: conformal split
- MAPIE SplitConformalClassifier (LAC), níveis 90/95%; variantes Mondrian por classe e por bioma.
- Contra a prata (secundário): 20% do treino como calibração, em S1 e S4.
- Contra a referência IA (principal): calibração nas unidades da amostra com `calib_conformal=1` (30% por estrato; 171 válidas, 4 queimadas), teste nas outras 400 (13 queimadas). H4: Mondrian por bioma.
### 3.5 Auditoria dos produtos operacionais
- Regra de voto por produto (jul–nov); cobertura temporal; métricas por UF/ano/bioma.
- **Referência principal = referência amostral interpretada por IA**, ponderada pelo desenho (estimador de razão, Stehman 2014; NI como não resposta). Prata = secundária (circular); sensibilidade "deixa-o-produto-de-fora".
### 3.6 Métricas e inferência
- F1, IoU, UA (1 − comissão), PA (1 − omissão), omissão, comissão, OA; ponderados pelos pesos amostrais.
- IC 95%: bootstrap estratificado (2000 réplicas, mesmas réplicas para todos os mapas); IC analítico da área total.
- Secundário (prata, por split): IC por bootstrap por bloco de 50 km.
- Custo: parâmetros treináveis, tempo de treino/inferência, hardware (Mac mini M4), nuvem = 0.

## 4. Resultados (estrutura; avaliação principal = referência amostral interpretada por IA, não é ouro humano)
### 4.1 Área queimada estimada pela referência IA
- Tab. 2 ← `eval/referencia_ia/area/area_queimada.csv` (total, UF, ano, bioma, classe de evidência, uso da terra) + `nao_resposta_por_estrato.csv`.
- Pontos: 16,0 Mha (7,4–26,0); PI 8,7, MA 7,3, CE 0; queda em 2023–2025 pode refletir viés conservador da IA.
### 4.2 Acurácia dos produtos operacionais
- Tab. 3 ← `eval/referencia_ia/fase5_auditoria_produtos/metricas_produtos.csv` (geral; por UF/ano/bioma).
- Fig. 4 (F1/omissão/comissão por UF × ano × produto) ← mesmo CSV; cuidado com domínios de 0–3 positivos.
- Suplemento: `eval/fase5_auditoria_produtos/prata_loo_pool_24000/metricas_produtos.csv` (sensibilidade); `prata_chips900` só documenta a circularidade/cobertura.
### 4.3 Modelos: baselines e GFMs com LoRA
- Tab. 4 ← `eval/referencia_ia/fase4/metricas_modelos_por_orcamento.csv` (orçamento "all") e `eval/referencia_ia/fase3/metricas_baselines.csv`.
- Pontos: GFMs LoRA (0,44–0,57) acima de AlphaEarth (0,37), U-Net (0,21) e dNBR (0,20); todos com comissão alta (0,59–0,89).
### 4.4 Eficiência de rótulo
- Fig. 2 ← `eval/referencia_ia/fase4/metricas_modelos_por_orcamento.csv` (F1 por orçamento 25–todos contra a referência IA).
- Suplemento: curvas por split contra a prata, `eval/fase4_eficiencia_rotulos/curvas_eficiencia_rotulos.png`.
### 4.5 Incerteza conformal (H4)
- Tab. 5 ← `eval/referencia_ia/fase5_conformal/conformal_ouro_calib.csv` (cobertura, cobertura ponderada, tamanho médio, incertos, vazios; por bioma e classe).
- Pontos: global perto da nominal; classe queimada abaixo; Mondrian por bioma melhora o Cerrado (não conclusivo, 4 queimadas na calibração).
- Suplemento: conformal por split contra a prata, `eval/fase5_conformal/conformal_por_split.csv`, `cobertura_conformal.png`, `conformal_por_fold.csv`.
### 4.6 Resultados secundários contra a prata (splits S1–S4)
- Tab. S? ← `eval/fase3_baselines/metricas_media_por_split.csv`, `eval/fase4_eficiencia_rotulos/tabela_f1_modelo_split_orcamento.csv`.
- Nota: dNBR circular contra prata.
### 4.7 Custo computacional
- Tab. 6 ← `eval/tabela_custo.csv`.

## 5. Discussão (tópicos)
- GFMs vs produtos operacionais no semiárido: FireCCI51 (0,59) e Clay (0,57) próximos; ICs se sobrepõem muito.
- Comissão alta dos modelos treinados na prata vs interpretação conservadora da IA na Caatinga decídua: separar erro do modelo de viés da referência.
- Eficiência de rótulo e viabilidade operacional local (Mac mini, nuvem 0).
- Conformal: cobertura marginal vs por classe e por bioma.
- Limitações: referência interpretada por um único assistente de IA (não é ouro humano); sem acordo entre intérpretes; só 17 unidades queimadas → ICs largos; possível viés conservador na Caatinga decídua; ouro humano (`interpretacao.csv`) como trabalho futuro possível; plot 30 m; prata circular; uma seed nas Fases 3–5; Clay v1 legado (v1.5 indisponível no terratorch 1.2.16); FireCCI sem 2023–2025 (51) e sem 2025 (S311).

## 6. Conclusão (tópicos)
- [a escrever; citar a referência sempre como interpretada por IA]

## Disponibilidade de dados e código
- Repositório público, splits, manifestos, scripts por fase; agregados da referência IA em `eval/referencia_ia/`.
- Os rótulos por unidade da IA (`interpretacao_ia.csv`), o pacote de interpretação e as predições por unidade não são publicados no repositório (funcionam como pré-rótulos).
- Chave da reinterpretação cega publicada só ao fim.

## Material suplementar planejado
- S1 protocolo completo; S2 guia de interpretação (+ descrição da interpretação por IA); S3 resultados por split contra a prata (secundário); S4 auditoria prata (circularidade) e sensibilidade deixa-o-produto-de-fora; S5 ambiente/versões.
