# Guia de interpretação — amostra ouro do BCC-GFM (intérprete único)

*Versão 1.0 — 10/12/2026 — Fase 2. Vale para o pacote `data/reference/benchmark/pacote_interpretacao/`.*

Este guia é para **uma pessoa só** interpretar as unidades da amostra ouro (e, depois, a fila de revisão do pool prata). O objetivo é dizer, para cada **plot de 30 × 30 m** (o quadrado vermelho), se ele **queimou dentro do intervalo de referência do ano**, que vai da imagem pré à imagem pós.

> **Regras de ouro**
> 1. Você vê **só imagem Sentinel-2 e focos FIRMS**. Nenhum produto (MapBiomas Fogo, MCD64A1, FireCCI) aparece no pacote. **Não abra** esses produtos, nem `sample_master.csv`, `estratos.csv`, `prerotulos_prata.parquet` ou `chave_NAO_ABRIR/` antes de terminar a interpretação **e** a reinterpretação.
> 2. Interprete **todas** as unidades ouro, inclusive as "fáceis". A fila "só o incerto" vale apenas para o pool prata (PROTOCOLO §10.2).
> 3. Filtre a coluna `lote` de `interpretacao.csv`. Siga a ordem crescente dos IDs dentro do **lote 1** (449 unidades) e depois dentro do **lote 2** (151 unidades). Os lotes estão intercalados na planilha. Mantenha as linhas inteiras e preserve a ordem original ao salvar. O lote 1 sozinho já é uma amostra estratificada válida.
> 4. Na dúvida, registre a dúvida (confiança 1 e observação). **Não** consulte produto nenhum para desempatar.

## 1. O que você recebe

| Arquivo | Uso |
|---|---|
| `fichas/U####.jpg` | Ficha de cada unidade, com 8 painéis (abaixo). É o jeito mais rápido de interpretar. |
| `interpretacao.csv` | Planilha que você preenche: uma linha por unidade, com coordenadas, ano e datas pré/pós. |
| `interpretacao.gpkg` | QGIS: camadas `unidades`, `plots_30m`, `chips_2560m` e `focos_firms_pre_pos`. |
| `rasters/U####/` | `pre_tc`, `pos_tc` (cor natural), `pre_fc`, `pos_fc` (falsa-cor SWIR) e `dnbr.tif`, para o QGIS. |
| `qgis/abrir_unidade.py` | No Terminal Python do QGIS: `exec(open('.../qgis/abrir_unidade.py').read()); abrir('U0001')`. |
| `collect_earth.csv` | Mesmas unidades no formato do Collect Earth (id, YCoordinate, XCoordinate, datas e ficha). |
| `reinterpretacao_15pct/` | Mesma estrutura, com IDs `R####`. **Só abra depois de ≥ 2 semanas** (§7). |

**Painéis da ficha.** A linha de cima mostra o contexto de 2,56 km: pré em cor natural, pós em cor natural, pré em falsa-cor SWIR e pós em falsa-cor SWIR com os focos. A linha de baixo é um zoom de 640 m (o quadrado amarelo de cima): pré em cor natural, pós em cor natural, pós em falsa-cor SWIR e dNBR. O quadrado vermelho é o plot, de 3 × 3 pixels de 10 m. As áreas em ciano são nuvem ou sombra segundo a SCL. Os focos aparecem como ○ (VIIRS 375 m) e □ (MODIS 1 km), e só entram os detectados entre a data pré e a data pós.

As escalas de cor são **fixas** e iguais no pré e no pós. Assim, uma mudança de cor é mudança real de reflectância, e não de contraste.

## 2. Intervalo de referência

- **Pré:** a melhor cena de 1/jun a 15/jul do ano (ou de 1/mai a 31/jul, se não houver cena limpa).
- **Pós:** a melhor cena de 15/out a 30/nov (ou de 1/out a 15/dez).
- **Pergunta:** o plot queimou **entre a data pré e a data pós**? Uma cicatriz que já estava na imagem pré é fogo anterior ao intervalo, e a resposta é **0** com a observação `cicatriz_antiga`.

## 3. Critérios: queimado e não queimado

**Queimado (1)** quando a maior parte do plot (≥ 50% dos 9 pixels) mostra, **no pós e não no pré**:
- **Carvão ou cinza:** em cor natural, preto, cinza-escuro ou marrom-escuro; cinza esbranquiçado quando a cinza é fina ou a queima foi completa em capim.
- **Resposta SWIR:** na falsa-cor B12/B8A/B4, a cicatriz recente fica **marrom-escura, vinho ou quase preta**. O NIR (B8A) cai muito e o SWIR2 (B12) sobe pouco ou se mantém. A vegetação viva aparece verde, e o solo seco ou a vegetação seca, rosa ou bege.
- **dNBR:** valores **≥ ~0,27** (amarelo-laranja a vermelho na paleta) indicam queima moderada ou alta. De 0,10 a 0,27 pode ser queima leve ou só seca, e aí decidem a cor e a forma.
- **Forma e contexto:** bordas nítidas, frente de fogo, manchas que seguem o vento ou o relevo, aceiros e estradas como limite, focos FIRMS próximos e com data coerente.
- **Persistência:** a mancha continua escura em todo o pós e não some com mudança de iluminação. Cicatriz não tem a forma nem o deslocamento de uma sombra de nuvem.

**Não queimado (0)** quando o pós tem a mesma textura do pré, só mais seca: bege, rosa, cinza-claro ou marrom-claro **sem** o escurecimento típico. Também quando a mudança tem outra causa (casos da §4).

**Fração queimada do plot** (`fracao_queimada_plot`): 0, 25, 50, 75 ou 100. O rótulo `ref_queimado=1` exige **≥ 50**. Plots com 25 recebem `ref_queimado=0` e a observação `borda`.

**Não interpretável** (`ref_queimado=NI`): nuvem, sombra ou falta de dado no plot no pré **ou** no pós, sem como decidir. Use o mínimo possível. O estimador trata NI como não resposta.

## 4. Casos difíceis do semiárido (coluna `caso_dificil`)

| Código | Situação | Como decidir |
|---|---|---|
| `caatinga_decidua` | A Caatinga perde as folhas na seca: o NIR cai, o dNBR sobe (0,1–0,25) e a imagem fica bege ou cinza. | Folha caída **não escurece** a cor natural e, na falsa-cor, fica rosa ou cinza-claro, não marrom-escuro ou preto. A textura de copa e os galhos continuam visíveis. É 0, a menos que haja carvão. |
| `solo_exposto` | Solo exposto ou areia: reflectância alta e dNBR perto de zero ou negativo. | Solo claro não é cicatriz. Solo **escuro** (latossolo vermelho-escuro, várzea seca) também não muda entre pré e pós. Compare sempre os dois. |
| `colheita_preparo` | Colheita, gradagem ou plantio: o talhão escurece de forma geométrica. | Talhão retangular com linhas de máquina, mudança abrupta só dentro dos limites da lavoura e sem foco. É 0, a menos que haja carvão (queima de palha ou de resteva conta como 1, com a observação). |
| `sombra` | Sombra de nuvem ou de relevo. | A sombra acompanha uma nuvem deslocada, tem borda difusa e "aparece" também nas bandas visíveis. Relevo sombreado existe no pré e no pós. Na dúvida, NI ou confiança 1. |
| `agua_umido` | Água, várzea, vereda ou lagoa temporária: NIR baixo e escuro, que imita carvão. | A água é escura **também no pré** e, na falsa-cor, tende ao azul-escuro ou preto liso. A vereda queimada perde o verde-escuro e ganha textura de cinza. Use o contexto. |
| `cicatriz_antiga` | Cicatriz de antes do pré, ou de outro ano, que vai "clareando". | Se já está no pré, é 0. A cicatriz antiga fica mais clara e menos contrastada, às vezes com rebrota verde por cima. |
| `fogo_pequeno` | Fogo menor que o plot, ou só na borda. | Use a fração. Fogo < 50% do plot é 0, com `fracao_queimada_plot=25` e a observação `borda`. |
| `nuvem_fumaca` | Nuvem fina ou fumaça no pós. | A fumaça é azulada ou esbranquiçada e some no SWIR (o B12 atravessa a fumaça). Decida pela falsa-cor. Se o plot estiver coberto, NI. |
| `afloramento` | Afloramento rochoso, lajedo ou chapada com rocha escura. | Igual no pré e no pós, com borda natural e sem mudança. É 0. |
| `rebrota` | Fogo no começo do intervalo e rebrota rápida até o pós (comum no Cerrado). | Procure cinza residual, uma mancha verde mais clara e uniforme que o entorno, focos no meio do intervalo e dNBR moderado. Se convencer, 1 com confiança 1–2. |
| `queima_controlada` | Aceiro, queima de pasto ou de cana. | Conta como queimado (1): o benchmark mede área queimada, não a causa. |

## 5. Árvore de decisão

```
1. O plot tem dado válido no pré e no pós (sem ciano, sem nuvem/fumaça densa sobre ele)?
   não → ref_queimado = NI (confiança 1). FIM.
2. Já havia cicatriz escura no plot na imagem PRÉ?
   sim → 0, caso_dificil = cicatriz_antiga (se não houver queima nova por cima). FIM.
3. No PÓS, ≥ 50% do plot está escuro (carvão/cinza na cor natural) E marrom-escuro/preto na falsa-cor SWIR?
   sim → 4.   não → 6.
4. A mudança se explica por água, sombra, solo escuro, colheita/preparo ou rocha (§4)?
   sim → 0 com o caso. FIM.     não → 5.
5. dNBR do plot ≥ ~0,27, ou forma/contexto de cicatriz (borda nítida, foco coerente)?
   sim → 1 (confiança 3 se as três evidências concordam, 2 se duas). FIM.
   não → 1 com confiança 1 (escurecimento convincente, dNBR fraco: queima leve de capim). FIM.
6. Mudança sutil (dNBR 0,10–0,27, bege→cinza)?
   folha caída/seca (textura preservada, sem carvão) → 0 (caatinga_decidua). FIM.
   rebrota com cinza residual + foco no meio do intervalo → 1 (rebrota), confiança 1–2. FIM.
   nada → 0 (confiança 3). FIM.
```

## 6. Confiança e uso do FIRMS

- **Confiança 3 (alta):** sinal claro em cor natural, falsa-cor e dNBR, ou ausência clara de qualquer sinal.
- **Confiança 2 (média):** duas das três evidências concordam, ou há um caso difícil resolvido com segurança.
- **Confiança 1 (baixa):** você decidiu, mas outra pessoa poderia decidir diferente.

**FIRMS é apoio, não prova.**
- O foco tem incerteza de posição de ~375 m no VIIRS e ~1 km no MODIS, e marca calor, não área queimada.
- Foco perto e com data no intervalo **aumenta** a confiança numa cicatriz visível.
- Foco **sem** cicatriz visível não basta para marcar 1. Pode ser fogo pequeno, de outro alvo (olaria, carvoaria, queima de lixo, indústria) ou fora do plot.
- **Ausência** de foco não é evidência de não queimado: nuvem, fumaça, horário de passagem e fogo rápido explicam a falta.
- O campo `data_aprox_fogo` pode usar a data do foco mais próximo **coerente** com a cicatriz, senão o meio do intervalo. Formato AAAA-MM ou AAAA-MM-DD.

## 7. Reinterpretação cega de 15% (acordo INTRA-intérprete)

- **O quê:** 15% das unidades ouro (`reinterpretacao_15pct/`), com novos IDs `R####` e ordem embaralhada. Use as mesmas fichas e as mesmas regras.
- **Quando:** **≥ 2 semanas** depois de terminar as unidades correspondentes, de preferência depois de toda a primeira passada.
- **Como:**
  - Preencha `reinterpretacao_15pct/interpretacao.csv` do zero. **Não** abra `pacote_interpretacao/interpretacao.csv` nem as suas notas da primeira passada, e não tente lembrar das unidades.
  - **Não** abra `chave_NAO_ABRIR/reinterpretacao_chave.csv`. Quem cruza R↔U é o script de acordo (`src/bccgfm/eval/agreement.py`), depois que as duas passadas estiverem fechadas.
- **Divulgação:** o protocolo declara que esse é um acordo **intra-intérprete** (concordância e κ de Cohen com IC). Não é acordo entre intérpretes e não substitui um. A primeira passada é a referência; a segunda só mede a consistência.

## 8. Tempo por unidade e ritmo

- **Meta:** 1–2 min por unidade pela ficha, e 3–4 min nos casos difíceis abertos no QGIS. Para 600 unidades, isso dá **~12–18 h**; o lote 1 (449) leva ~9–14 h. A reinterpretação (90) toma ~2–3 h.
- **Ritmo:** blocos de 45–60 min com pausa. Registre os minutos por bloco na coluna `minutos` (média do bloco por unidade, se preferir), que alimenta a tabela de custo do protocolo.
- **Calibração inicial:** antes de começar, use 10–20 unidades **do pool prata** (`pacote_revisao_prata/`) como treino do olho, e não unidades ouro.

## 9. Campos da planilha

| Campo | Valores |
|---|---|
| `ref_queimado` | 1, 0 ou NI |
| `confianca_1a3` | 1, 2 ou 3 |
| `data_aprox_fogo` | AAAA-MM(-DD), ou vazio se 0 ou NI |
| `fracao_queimada_plot` | 0, 25, 50, 75 ou 100 |
| `caso_dificil` | um código da §4 (ou vários, separados por `;`), ou vazio |
| `obs` | texto livre (`borda`, `nuvem no pós`, …) |
| `interprete`, `data_interp`, `minutos` | quem, quando e quanto tempo |

Salve sempre em CSV UTF-8, sem mudar a ordem nem os nomes das colunas.
