# Esqueleto do manuscrito (RASCUNHO — só estrutura e notas em tópicos, sem texto final)

> **Status:** todos os números citados abaixo vêm das Fases 3–5 e foram medidos contra a **prata de alto consenso
> (PROVISÓRIO, NÃO é ouro)**. O manuscrito só pode reportar resultados finais depois da interpretação cega do Nauber
> (amostra ouro de 600 unidades) e da reexecução dos scripts em modo `ouro`. Nada aqui é texto para submissão.

Alvo: RSE / ISPRS J / IEEE TGRS / JAG (PROTOCOLO.md). Título provisório (a decidir):
*"Do geospatial foundation models generalize to semi-arid burned-area mapping? A label-efficient, calibrated
benchmark for the Caatinga and Cerrado"*.

## 0. Resumo (tópicos)
- Lacuna: GFMs avaliados em benchmarks temperados/úmidos; semiárido (Caatinga) e transição Cerrado sem referência probabilística.
- O que fazemos: benchmark aberto MA/PI/CE 2019–2025, amostra ouro estratificada interpretada às cegas, 4 splits (espacial, temporal, inter-bioma, UF fora).
- Resultados-chave a preencher com OURO: F1 dos GFMs LoRA vs baselines; eficiência de rótulo; cobertura conformal; acurácia dos produtos operacionais.
- Mensagem: [a definir após o ouro].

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
- Unidade = plot 30×30 m; quadro EE 511 tiles; estratos evidência × bioma × ano × UF (PROTOCOLO §4, §11).
- Ouro 600 (lote 1 = 450), intérprete único, cego a produtos; reinterpretação cega de 15% (acordo intra-intérprete).
- Pool prata 24.000; prata de alto consenso (unanimidade de votos) usada só para TREINO e testes de pipeline.
- Notas: circularidade da prata com dNBR e com os produtos (ver §3.5 e Fase 5).
### 3.2 Splits
- S1 blocos espaciais (5 folds, buffer), S2 temporal (2023–2025 teste), S3 inter-bioma (2 direções), S4 UF fora (MA/PI/CE).
### 3.3 Modelos
- Baselines: dNBR fixo 0,27 e ajustado; AlphaEarth + logreg; U-Net ResNet34 do zero.
- GFMs com LoRA r=8 (backbone congelado): Prithvi-EO-2.0-300M (bitemporal nativo), TerraMind-1.0-base e Clay v1 (siameses); cabeça leve.
- Eficiência de rótulo: 25/50/100/200/todos.
### 3.4 Incerteza: conformal split
- MAPIE SplitConformalClassifier (LAC), 20% do treino como calibração; níveis 90/95%.
- Variante Mondrian por classe; H4 (Mondrian por bioma × tamanho em S3) — a rodar contra o ouro (calib_conformal=1, 30% do ouro).
### 3.5 Auditoria dos produtos operacionais
- Regra de voto por produto (jul–nov); cobertura temporal; métricas por UF/ano/bioma.
- Referência final = ouro ponderado pelo desenho (estimador de Olofsson; src/bccgfm/eval). Prata = só pipeline (circular); sensibilidade "deixa-o-produto-de-fora".
### 3.6 Métricas e inferência
- F1, IoU, precisão, recall, omissão, comissão, acurácia balanceada, kappa; IC 95% bootstrap por bloco de 50 km.
- Custo: parâmetros treináveis, tempo de treino/inferência, hardware (Mac mini M4), nuvem = 0.

## 4. Resultados (estrutura; números finais só com ouro)
### 4.1 Baselines (H1/H3 parcial)
- Tab. 2 ← `eval/fase3_baselines/metricas_media_por_split.csv` (+ ICs em `metricas_por_split.csv`).
- Nota: dNBR circular contra prata (kappa 1,0) — some no ouro.
### 4.2 GFMs com LoRA e eficiência de rótulo (H2)
- Tab. 3 ← `eval/fase4_eficiencia_rotulos/tabela_f1_modelo_split_orcamento.csv` / `metricas_f1_ic_por_split.csv`.
- Fig. 2 ← `eval/fase4_eficiencia_rotulos/curvas_eficiencia_rotulos.png` (refazer com ouro e 3 seeds, como pede H2).
- Pontos: GFMs > baselines em S4 (0,90 vs 0,69 AlphaEarth, prata); Clay robusto com 25 rótulos em S1.
### 4.3 Incerteza conformal (H4 parcial)
- Tab. 4 ← `eval/fase5_conformal/conformal_por_split.csv` (cobertura, tamanho médio, incertos, vazios, cobertura por classe).
- Fig. 3 ← `eval/fase5_conformal/cobertura_conformal.png`.
- Tab. S? ← `eval/fase5_conformal/conformal_por_fold.csv` (S4 por UF; fora_CE com 3 positivos).
- Pendente: H4 completo (S3, Mondrian bioma × tamanho, calibração no ouro).
### 4.4 Acurácia dos produtos operacionais
- Tab. 5 ← `eval/fase5_auditoria_produtos/ouro/metricas_produtos.csv` (AINDA NÃO EXISTE; rodar `--referencia ouro`).
- Fig. 4 (F1/omissão/comissão por UF × ano × produto) ← mesmo CSV.
- Provisório/apêndice: `prata_loo_pool_24000/metricas_produtos.csv` (sensibilidade); `prata_chips900` só documenta a circularidade/cobertura.
### 4.5 Custo computacional
- Tab. 6 ← `eval/tabela_custo.csv`.

## 5. Discussão (tópicos)
- GFMs vs produtos operacionais no semiárido: onde ganham (S4, cicatrizes pequenas?) — depende do ouro.
- Eficiência de rótulo e viabilidade operacional local (Mac mini, nuvem 0).
- Conformal: cobertura marginal vs por classe; quebra de permutabilidade entre UFs/biomas.
- Limitações: intérprete único; plot 30 m; prata circular; uma seed nas Fases 3–5; Clay v1 legado (v1.5 indisponível no terratorch 1.2.16); FireCCI sem 2023–2025 (51) e sem 2025 (S311).

## 6. Conclusão (tópicos)
- [a escrever depois do ouro]

## Disponibilidade de dados e código
- Repositório público, splits, manifestos, scripts por fase; chave da reinterpretação cega publicada só ao fim.

## Material suplementar planejado
- S1 protocolo completo; S2 guia de interpretação; S3 tabelas por fold; S4 auditoria prata (circularidade); S5 ambiente/versões.
