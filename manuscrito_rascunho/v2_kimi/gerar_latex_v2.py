#!/usr/bin/env python3
"""Generate full LaTeX v2 manuscript from verified CSVs in the benchmark repository."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path.cwd()
HERE = ROOT / "manuscrito_rascunho" / "v2_kimi"

LBL = {
    "clay_lora": "Clay v1 LoRA",
    "terramind_lora": "TerraMind LoRA",
    "prithvi_lora": "Prithvi-EO-2.0 LoRA",
    "aef_logreg": "AlphaEarth logreg",
    "unet_scratch": "U-Net (scratch)",
    "dnbr_fixo_027": "dNBR $\\geq$ 0.27",
    "dnbr_limiar_tr": "dNBR fitted threshold",
}
MORDER = list(LBL.keys())

ms = pd.read_csv(HERE / "modelos_referencia_ia_f1_ci.csv", dtype={"orcamento": str})
cd = pd.read_csv(HERE / "contrastes_referencia_ia_pareados.csv", dtype={"orc_A": str, "orc_B": str})
s2p = pd.read_csv(HERE / "s2_por_dominio_blocos.csv", dtype={"orcamento": str})
s2c = pd.read_csv(HERE / "s2_contrastes_por_dominio_blocos.csv")

# Published tables
pub4 = pd.read_csv(ROOT / "eval/referencia_ia_final/fase4/metricas_modelos_por_orcamento.csv")
pub3 = pd.read_csv(ROOT / "eval/referencia_ia_final/fase3/metricas_baselines.csv")
pub = pd.concat([pub4, pub3], ignore_index=True)
pub_all = pub[(pub.agrupamento == "geral") & (pub.orcamento.astype(str) == "all")].drop_duplicates(subset=["modelo"]).set_index("modelo")
prods = pd.read_csv(ROOT / "eval/referencia_ia_final/fase5_auditoria_produtos/metricas_produtos.csv")
prods = prods[prods.agrupamento == "geral"].set_index("mapa")
stab = pd.read_csv(ROOT / "eval/sensibilidade_limitrofes/estabilidade_ranking.csv")
wide = pd.read_csv(ROOT / "eval/sensibilidade_limitrofes/f1_tabela_larga.csv")
splits_t = pd.read_csv(ROOT / "eval/fase4_eficiencia_rotulos/tabela_f1_modelo_split_orcamento.csv")
f3m = pd.read_csv(ROOT / "eval/fase3_baselines/metricas_media_por_split.csv")
area = pd.read_csv(ROOT / "eval/referencia_ia_final/area/area_queimada.csv")
cf = pd.read_csv(ROOT / "eval/referencia_ia_final/fase5_conformal/conformal_ouro_calib.csv")

fnum = lambda x, d=3: f"{x:.{d}f}"


def esc_table_rows(lines):
    return "\n".join(lines)


# T3: full budget models on AI reference
t3_rows = []
for m in MORDER:
    r = ms[(ms.modelo == m) & (ms.orcamento == "all")].iloc[0]
    p = pub_all.loc[m]
    t3_rows.append(
        f"{LBL[m]} & {fnum(r.f1)} & [{fnum(p.f1_ic95_lo)}, {fnum(p.f1_ic95_hi)}] & [{fnum(r.ci95_bloco_lo)}, {fnum(r.ci95_bloco_hi)}] & {fnum(p.ua,2)} & {fnum(p.pa,2)} \\\\"
    )

# T4: all 21 full-budget pairs
t4_rows = []
for mA, mB in [ (a, b) for i, a in enumerate(MORDER) for b in MORDER[i+1:] ]:
    r = cd[(cd.modelo_A == mA) & (cd.orc_A == "all") & (cd.modelo_B == mB) & (cd.orc_B == "all")].iloc[0]
    short_map = {"clay_lora": "Clay", "terramind_lora": "TerraMind", "prithvi_lora": "Prithvi", "aef_logreg": "AlphaEarth", "unet_scratch": "U-Net", "dnbr_fixo_027": "dNBR fixo", "dnbr_limiar_tr": "dNBR ajust."}
    shortA = short_map[mA]
    shortB = short_map[mB]
    t4_rows.append(
        f"{shortA} $-$ {shortB} & {r.delta_F1:+.4f} & [{r.ci95_estrat10k_lo:+.4f}, {r.ci95_estrat10k_hi:+.4f}] & [{r.ci95_bloco_lo:+.4f}, {r.ci95_bloco_hi:+.4f}] \\\\"
    )

# T5: budgets F1
t5_rows = []
for m in MORDER[:5]:
    vals = []
    for b in ["25", "50", "100", "200", "all"]:
        vals.append(fnum(ms[(ms.modelo == m) & (ms.orcamento == b)].iloc[0].f1))
    sens_min = ms[(ms.modelo == m)].iloc[0]
    wmin = wide[m].min(); wmax = wide[m].max()
    t5_rows.append(f"{LBL[m]} & " + " & ".join(vals) + f" & {wmin:.3f}--{wmax:.3f} \\\\")
pub4_s = pub4.copy()
pub4_s["orcamento"] = pub4_s.orcamento.astype(str)
for m in ["dnbr_fixo_027", "dnbr_limiar_tr"]:
    vals = [fnum(pub4_s[(pub4_s.modelo == m) & (pub4_s.orcamento == b) & (pub4_s.agrupamento == "geral")].iloc[0].f1) for b in ["25", "50", "100", "200", "all"]]
    t5_rows.append(f"{LBL[m]} & " + " & ".join(vals) + f" & {wide[m].min():.3f}--{wide[m].max():.3f} \\\\")

# T6: products
t6_rows = []
pmeta = [
    ("MapBiomas_Fogo_c5.1", "MapBiomas Fogo c5.1", "2019--2025"),
    ("MCD64A1", "MCD64A1", "2019--2025"),
    ("FireCCIS311", "FireCCIS311", "2019--2024"),
    ("FireCCI51", "FireCCI51", "2019--2022"),
]
for k, name, yrs in pmeta:
    r = prods.loc[k]
    t6_rows.append(f"{name} & {yrs} & {int(r.n)} & {int(r.pos_ref)} & {r.f1:.3f} & [{r.f1_ic95_lo:.3f}, {r.f1_ic95_hi:.3f}] & {r.ua:.3f} & {r.pa:.3f} \\\\")

# T7: sensitivity stability
t7_rows = []
sens_lbl = {
    "clay_lora": "Clay v1 LoRA", "prithvi_lora": "Prithvi-EO-2.0 LoRA", "terramind_lora": "TerraMind LoRA",
    "aef_logreg": "AlphaEarth logreg", "dnbr_fixo_027": "dNBR $\\geq$ 0.27", "dnbr_limiar_tr": "dNBR fitted threshold", "unet_scratch": "U-Net (scratch)",
}
for _, r in stab.iterrows():
    m = r["modelo"]
    l1000 = wide.loc[wide.cenario == "L1000", m].iloc[0]
    rev = wide.loc[wide.cenario == "REVERTE_14_IA_ANTERIOR", m].iloc[0]
    t7_rows.append(f"{sens_lbl[m]} & {r.f1_min:.3f} & {r.f1_mediana:.3f} & {r.f1_max:.3f} & {int(r.posto_min)}--{int(r.posto_max)} & {int(r.n_cenarios_1o)}/16 & {l1000:.3f} & {rev:.3f} \\\\")

# T8: S2 by domain
t8_rows = []
for m in ["clay_lora", "terramind_lora", "prithvi_lora", "aef_logreg", "unet_scratch"]:
    cells = []
    for d in ["all_379", "known_blocks", "unseen_blocks"]:
        r = s2p[(s2p.dominio == d) & (s2p.modelo == m)].iloc[0]
        cells.append(f"{r.f1:.3f} [{r.ci95_bloco_lo:.3f}, {r.ci95_bloco_hi:.3f}]")
    t8_rows.append(f"{LBL[m]} & {cells[0]} & {cells[1]} & {cells[2]} \\\\")

# T9: S2 paired deltas 10 rows x 3 domains
t9_rows = []
pairs_s2 = [(a, b) for i, a in enumerate(["clay_lora", "terramind_lora", "prithvi_lora", "aef_logreg", "unet_scratch"]) for b in ["clay_lora", "terramind_lora", "prithvi_lora", "aef_logreg", "unet_scratch"][i+1:]]
short = {
    "clay_lora": "Clay", "terramind_lora": "TerraMind", "prithvi_lora": "Prithvi", "aef_logreg": "AlphaEarth", "unet_scratch": "U-Net",
}
for a, b in pairs_s2:
    vals = []
    for d in ["all_379", "known_blocks", "unseen_blocks"]:
        r = s2c[(s2c.dominio == d) & (s2c.modelo_A == a) & (s2c.modelo_B == b)].iloc[0]
        vals.append(f"{r.delta_F1:+.4f} [{r.ci95_bloco_lo:+.4f}, {r.ci95_bloco_hi:+.4f}]")
    t9_rows.append(f"{short[a]} $-$ {short[b]} & " + " & ".join(vals) + " \\\\")

# T10: secondary silver S1, S3, S4
t10_rows = []
for sp in ["S1", "S3", "S4"]:
    for m in ["clay_lora", "terramind_lora", "prithvi_lora", "aef_logreg", "unet_scratch"]:
        r = splits_t[(splits_t.split == sp) & (splits_t.modelo == m)].iloc[0]
        t10_rows.append(f"{sp} & {LBL[m]} & {r['25']:.3f} & {r['50']:.3f} & {r['100']:.3f} & {r['200']:.3f} & {r['all']:.3f} \\\\")
    for bl, blname in [("dnbr_fixo_027", "dNBR $\\geq$ 0.27 (fase 3)"), ("dnbr_limiar_tr", "dNBR fitted (fase 3)")]:
        rr = f3m[(f3m.split == sp) & (f3m.baseline == bl)].iloc[0]
        t10_rows.append(f"{sp} & {blname} & -- & -- & -- & -- & {rr.f1:.3f} \\\\")

# T11: conformal at 0.90
t11_rows = []
for m in ["clay_lora", "prithvi_lora", "terramind_lora", "aef_logreg", "unet_scratch"]:
    for meth, mname in [("mapie_split_lac", "LAC (marginal)"), ("mondrian_bioma", "Mondrian por bioma")]:
        sub = cf[(cf.modelo == m) & (cf.metodo == meth) & (cf.nivel_nominal == 0.90)].set_index("grupo")
        t11_rows.append(
            f"{LBL[m]} & {mname} & {sub.loc['geral','cobertura']:.3f} & {sub.loc['bioma=Caatinga','cobertura']:.3f} & {sub.loc['bioma=Cerrado','cobertura']:.3f} & {sub.loc['classe=queimado','cobertura']:.2f} \\\\"
        )

# T12: area
t12_rows = []
area_map = [("geral", "todos", "Total 2019--2025"), ("bioma", "Caatinga", "Bioma Caatinga"), ("bioma", "Cerrado", "Bioma Cerrado"),
            ("estado", "PI", "Piauí"), ("estado", "MA", "Maranhão"), ("estado", "CE", "Ceará")]
for a, g, name in area_map:
    r = area[(area.agrupamento == a) & (area.grupo == g)].iloc[0]
    t12_rows.append(f"{name} & {int(r.pos)} & {r.area_ha/1e6:.2f} & [{r.area_ic95_lo_boot/1e6:.2f}, {r.area_ic95_hi_boot/1e6:.2f}] \\\\")

# T13: cost from JSONs
t13_rows = []
for m, jname in [("Clay v1 LoRA", "clay_lora"), ("TerraMind LoRA", "terramind_lora"), ("Prithvi-EO-2.0 LoRA", "prithvi_lora"),
                 ("AlphaEarth logreg", "aef_logreg"), ("U-Net (scratch)", "unet_scratch")]:
    d = json.loads((ROOT / f"data/interim/predicoes_ouro/{jname}__ball.json").read_text())
    tr_t = d.get("tempo_treino_s", 0)
    inf_s = d.get("tempo_inferencia_s", 0)
    ptr = d.get("params_treinaveis_M") or 0
    ptot = d.get("params_total_M") or (24.49 if jname == "unet_scratch" else 0)
    ms_str = f"{inf_s / 600 * 1000:.1f}" if inf_s and inf_s > 0 else "n/r"
    ptot_str = f"{ptot:.2f}" if ptot > 0 else "n/r"
    ptr_str = f"{ptr:.3f}" if ptr > 0 else "$<0.001$"
    t13_rows.append(f"{m} & {ptr_str} & {ptot_str} & {tr_t:.1f} & {ms_str} " + r"\\")
tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=25mm]{geometry}
\usepackage{booktabs,amsmath,amssymb,array,url}
\setlength{\parindent}{1.5em}
\setlength{\parskip}{3pt}
\setlength{\emergencystretch}{2.5em}
\renewcommand{\arraystretch}{1.12}
\begin{document}
\raggedbottom

\begin{center}
{\Large\bfseries Do Geospatial Foundation Models Generalize to Semi-Arid Burned-Area Mapping? Reference Dependence, Label Efficiency and Spatial Overlap in the Caatinga and Cerrado\par}
\vspace{4pt}
{\small Complete draft v2 (expanded from \texttt{manuscrito\_v1\_rascunho.md}) --- internal review, not submitted\par}
\end{center}

\begin{abstract}
Geospatial foundation models (GFMs) are predominantly benchmarked in temperate or humid landscapes, and their transferability to tropical semi-arid fire regimes is difficult to establish when reference labels themselves depend on spectral rules or automated interpreters. This study evaluates Prithvi-EO-2.0-300M, TerraMind-1.0-base, and Clay v1 adapted with low-rank updates (LoRA), alongside AlphaEarth logistic regression, a U-Net trained from scratch, and dNBR thresholds in Maranhão, Piauí, and Ceará, Brazil, from 2019 to 2025, and compares them with four operational burned-area products. Primary evaluation uses an adjudicated AI-interpreted probability sample of 600 plots (573 interpretable: 11 burned, 562 unburned; 27 non-interpretable), explicitly not human ground truth, with design-based ratio estimators (Stehman, 2014). With all 900 silver training plots, Clay LoRA achieved the highest weighted F1 (0.472), followed by TerraMind LoRA (0.430) and Prithvi-EO-2.0 LoRA (0.411), whereas high-consensus silver temporal holdout scores reached 0.966 for Clay. This gap confounds label provenance with prevalence, sampling, and geographic overlap: 143 of 189 test blocks also occur in training. New paired analyses with 10,000 shared bootstrap replicates show that block-cluster intervals (resampling 50 km blocks within strata) are wider than unit-stratified intervals, crossing zero for Clay versus TerraMind ($+0.0417$, block interval $[-0.0593, +0.1529]$), Clay versus Prithvi ($+0.0608$, $[-0.0561, +0.1840]$), and even Clay versus AlphaEarth ($+0.1670$, $[-0.0073, +0.3930]$). In the 46 unseen test blocks of the temporal holdout, the three adapted GFMs produced identical predictions (F1 0.960). Operational products attained F1 between 0.339 (MapBiomas Fogo c5.1) and 0.677 (FireCCI51, 2019--2022), and design-based cumulative burned area was estimated at 11.4 million hectares (95\% interval 3.8--20.8). Independent blind human interpretation remains essential to separate model error from reference error.
\end{abstract}

\noindent\textbf{Keywords:} burned-area mapping; geospatial foundation models; Caatinga; Cerrado; probability sampling; LoRA; conformal prediction; reference sensitivity.

\section{Introduction}
Fire is a recurrent ecological and land-use disturbance across the Brazilian Cerrado and Caatinga, yet mapping burned area in semi-arid environments is complicated by small and fragmented scars, rapid post-fire vegetation recovery, deciduous leaf fall, exposed soil, and agricultural clearing. Operational products such as MapBiomas Fogo, MCD64A1, FireCCI51, and FireCCIS311 do not agree in coverage or omission/commission behavior across these biomes, and studies of Brazilian savannas and semi-arid vegetation document systematic omission of smaller fire scars by coarse-resolution or hotspot-buffered products \cite{alencar2022, mcd64cerrado2019, roteta2019, mapbiomasatbd}. The MapBiomas Monitor do Fogo, for instance, restricts Sentinel-2 classification to a 5 km buffer around INPE active-fire hotspots, which shapes both where scars can be mapped and how agreement with it should be interpreted \cite{monitorfogo}.

Geospatial foundation models offer a plausible route to local adaptation with few labels. Prithvi-EO-2.0 \cite{prithvi2024}, TerraMind \cite{terramind2025}, Clay v1 \cite{claymodel}, and the annual 64-dimensional AlphaEarth embedding field \cite{alphaearth2025} can be adapted to burned-area mapping through low-rank adaptation (LoRA) \cite{hu2022lora} or lightweight classifiers, a strategy that has shown promise for wildfire mapping with Sentinel-2 imagery in North America \cite{lorafire2026}. However, public benchmark evidence for GFMs remains concentrated in North American or humid/temperate settings \cite{pangaea2024, lorafire2026}. Whether their relative performance survives contact with an independent probability sample in the Brazilian semi-arid zone is less clear than a single accuracy score suggests.

This study makes three points explicit. First, agreement with labels generated by spectral consensus or automated interpreters measures different constructs from agreement with an independent human ground-truth interpretation. Second, comparing F1 scores from different samples, different label prevalences, and different spatial overlaps confounds reference error with spatial memorization. Third, uncertainty intervals for model comparisons should respect both the stratified sampling design and spatial clustering. The benchmark therefore combines a design-weighted evaluation against an adjudicated AI-interpreted probability reference (explicitly not human ground truth), secondary transfer tests against high-consensus silver labels across four split designs, scenario sensitivity to four disputed labels, and conformal coverage diagnostics. New paired contrasts with stratified and block-cluster bootstrap intervals are reported together with exact counts of known and unseen spatial blocks.

\section{Study Area and Data}
The study frame covers the Caatinga and Cerrado biomes within Maranhão (MA), Piauí (PI), and Ceará (CE), Brazil, for fire seasons from 2019 to 2025 (observation window from July to November). The sampling frame was built from 511 Earth-observation tiles, partitioned into 50 km spatial blocks in projected coordinates (EPSG:5880), with units defined as 30 m by 30 m plots ($\approx$ 0.09 ha nominal area; mean computed plot area in the sample is approximately 0.09 ha). Thirty sampling strata combine biome, land-use class, and a five-level fire-evidence size class (T0 no evidence, T1 active-fire hotspot only, T2 $<25$ ha, T3 25--250 ha, T4 $\geq$ 250 ha), following the protocol (\texttt{PROTOCOLO.md}).

Table~\ref{tab:sources} summarizes the data sources and their distinct roles. A key design principle is that operational products are either evaluated objects on the probability sample or contributors to silver labels for training, never an unquestioned ground truth. Sentinel-2 L2A pre- and post-fire imagery, false-color composites (B12/B8A/B4), and the differenced normalized burn ratio (dNBR) were used for training features and visual interpretation support.

\begin{table}[htbp]
\centering
\caption{Data sources, coverage, and roles in the benchmark.}
\label{tab:sources}
{\small
\begin{tabular}{p{3.5cm}p{2.7cm}p{7.2cm}}
\toprule
Source & Spatial/temporal scope & Role in this study \\
\midrule
Sentinel-2 L2A (pre/post) & 10 m, Jul--Nov 2019--2025 & Imagery features for chips and visual interpretation composites \\
dNBR (fixed and fitted) & Sentinel-2 derived & Baseline threshold map; also enters silver consensus construction \\
AlphaEarth annual embeddings & 64 dimensions, 10 m, 2017--2025 & Linear classifier input (\texttt{aef\_logreg}) \\
FIRMS / INPE active fires & Thermal anomalies, 2019--2025 & Support layer shown in interpretation sheets and silver evidence \\
High-consensus silver labels & 900 labeled plots with chips & Training labels and provisional secondary evaluation labels \\
Probability reference sample & 600 plots, 30 strata & Primary evaluation reference (AI-interpreted, not human gold) \\
MapBiomas Fogo c5.1 & 2019--2025 & Evaluated operational product (and component of silver voting) \\
MCD64A1 & 2019--2025 & Evaluated operational product (and component of silver voting) \\
FireCCI51 & 2019--2022 & Evaluated operational product within temporal coverage \\
FireCCIS311 & 2019--2024 & Evaluated operational product within temporal coverage \\
\bottomrule
\end{tabular}}
\end{table}

\section{Methods}

\subsection{Probability sample and adjudicated AI-interpreted reference}
The primary evaluation set consists of 600 plots sampled probabilistically across 30 strata, with blind identifiers \texttt{U0001}--\texttt{U0600} (449 in batch 1 and 151 in batch 2), yielding inclusion weights $w = N_h/n_h$. Model predictions were never shown to the interpreter.

On 11 December 2026, a single AI assistant interpreted all 600 units blindly from 75 composite images (eight units per image) containing pre- and post-fire natural-color and false-color zooms of about 480 m, dNBR maps, 2.56 km context, plot-mean dNBR, pixel counts with $\mathrm{dNBR}\geq 0.27$, and active-fire hotspot counts and distances, guided by a pre-existing interpretation guide. Initial outputs comprised 17 burned, 554 unburned, and 29 non-interpretable (NI) units. A second AI system (ChatGPT desktop) then blindly reviewed 101 units selected toward difficult cases, without access to the first interpretation, strata, products, or keys. On the 77 units with binary labels from both systems, raw agreement was 89.6\% but Cohen's $\kappa$ was 0.165 (95\% interval $-0.06$ to $0.51$), because prevalence was extremely skewed; treating NI as a third class gave 86.1\% agreement and $\kappa=0.658$ (0.49--0.81). Only one unit (\texttt{U0148}) was positive in both reviews, whereas 14 units disagreed (8 binary flips and 6 NI-related). A third visual pass by the original AI adjudicated those 14 discordant units, reverting six initial positives to 0 and converting two NI units to 0.

The final adjudicated AI-interpreted reference has 11 burned, 562 unburned, and 27 NI units. The 499 units outside the 101-unit review retain their original single-AI labels. This reference is used throughout under the explicit label ``AI-interpreted reference (not human ground truth)''. The blind human interpretation spreadsheet (\texttt{interpretacao.csv}) remains unfilled, so no human gold-standard accuracy is claimed in this draft.

\subsection{Silver training labels, models, and adaptation}
Training labels came from high-consensus silver labels obtained by unanimity among spectral and product votes. A pool of 900 plots with extracted image chips was selected, containing 175 positives in the full training budget used for inference on the probability sample (\texttt{ball}). Because dNBR and operational products enter the consensus rule, silver labels share information with the evaluated spectral baselines and with model input features; silver scores are therefore treated as secondary and provisional, and dNBR scores against silver are subject to circularity.

Five learned model configurations and two non-learned threshold rules were evaluated:
\begin{itemize}
\item \textbf{Adapted GFMs with LoRA:} Prithvi-EO-2.0-300M (revision \texttt{9eb1b110...}, native bitemporal input), TerraMind-1.0-base (revision \texttt{fb96c70d...}), and Clay v1 (legacy v1 release, revision \texttt{f521fae...}, siamese encoder). Backbones were frozen with rank-8 LoRA updates on attention modules ($\mathrm{LoRA}$ rank $r=8$) and a lightweight prediction head over paired pre/post features. Trainable parameters were approximately 0.45 M for Clay and TerraMind and 1.19 M for Prithvi (Table~\ref{tab:cost}). Clay v1.5 was unavailable in the installed TerraTorch version (1.2.16), so legacy Clay v1 was used.
\item \textbf{Non-pretrained and embedding baselines:} logistic regression on 64-dimensional AlphaEarth embeddings (\texttt{aef\_logreg}), a U-Net with ResNet34 encoder trained from scratch (\texttt{unet\_scratch}), and dNBR threshold rules using a fixed cutoff of 0.27 and a training-fitted threshold (0.25 for full budget).
\end{itemize}
For budget experiments on the silver pool, training subsets were nested, class-stratified subsamples of size 25, 50, 100, 200, and 900 (all) plots, with at least 5 positives in the 25-label budget (subset seed 20261214, training seed 20261213). For the adapted models, epoch budgets were 40, 30, 18, 10, and 10 for budgets 25, 50, 100, 200, and all, respectively, using a minimum of 10 epochs in the matched historical protocol. In the temporal S2 experiment, an initial TerraMind full-budget run stopped after 6 epochs (F1 0.942) was re-run with 10 epochs to match the archived S1, S3, and S4 protocol, yielding 0.930; the matched run is used everywhere. Learned predictions on the 600 probability-sample units were fixed before adjudication and thresholded at probability $\geq 0.5$, with no re-tuning on the reference labels. Each model configuration used a single training seed.

\subsection{Evaluation splits}
Four split designs were defined on the frame for transfer tests against silver labels: S1 spatial holdout in 50 km blocks (five folds with 2 km buffer, blocks assigned to folds by dominant state-biome domain), S2 temporal holdout (training on 2019--2022, testing on 2023--2025), S3 cross-biome transfer (Cerrado to Caatinga and Caatinga to Cerrado with distance buffers, averaging both directions), and S4 leave-one-state-out (MA, PI, and CE). In the primary evaluation against the probability reference, models trained on the silver pool and on split/budget subsets of it are applied to the same 600 units, and metrics are estimated with the sampling design over the 573 interpretable units. For S2, the \texttt{temporal.py} adapter of the 26 December 2026 experiment selected all 505 silver plots from 2019--2022 for training (83 positives) and all 379 plots from 2023--2025 for testing (88 positives), leaving 16 plots from 2022 out of both sets.

\subsection{Design-based estimation and uncertainty}
Within each stratum $h$, NI labels were treated as non-response and weights were renormalized among interpretable plots to $w_i = N_h / n'_h$. Under Stehman's (2014) ratio estimator for strata different from map classes, weighted totals $\widehat{TP}$, $\widehat{FP}$, $\widehat{FN}$, and $\widehat{TN}$ were estimated by summing $w_i$ over the corresponding joint outcomes. Weighted F1, intersection over union (IoU), user's accuracy (UA, precision), and producer's accuracy (PA, recall) are given by
\[
F_1 = \frac{2\,\widehat{TP}}{2\,\widehat{TP}+\widehat{FP}+\widehat{FN}}, \qquad
UA = \frac{\widehat{TP}}{\widehat{TP}+\widehat{FP}}, \qquad
PA = \frac{\widehat{TP}}{\widehat{TP}+\widehat{FN}}.
\]
Design-based area was estimated as $\widehat{A} = A_u \sum_h N_h \bar{y}_h$, where $A_u$ is the nominal plot area and $\bar{y}_h$ is the stratum mean among valid responses.

Uncertainty was assessed with three shared-index schemes so that every model is evaluated on identical bootstrap replicates (preserving pairing):
\begin{enumerate}
\item \textbf{Official stratified bootstrap (2,000 replicates, seed 20261218):} resampling $n'_h$ valid units with replacement inside each stratum. Re-running this scheme in the present draft reproduced the published CSV point estimates and 95\% intervals to within $4.91\times 10^{-5}$ (CSV rounding to four decimals).
\item \textbf{High-precision stratified bootstrap (10,000 replicates, seed 20261228):} same design, used for paired differences of F1 and label budgets.
\item \textbf{Two-stage spatial block-cluster bootstrap (10,000 replicates, seed 20261229):} to account for spatial correlation among plots falling in the same 50 km block (230 distinct blocks among the 573 valid plots), each stratum $h$ first draws $m_h$ blocks with replacement ($m_h$ = number of distinct blocks in $h$), pools the valid units belonging to the drawn blocks, and then draws $n'_h$ units with replacement from that pool. Every replicate therefore retains fixed stratum sample sizes $n'_h$ and original design weights $w_i$, while breaking independence between plots in the same block. Percentile 95\% intervals are pointwise (not adjusted for multiple comparisons).
\end{enumerate}
For the S2 temporal holdout, metrics are unweighted over test plots and intervals come from block bootstrap (resampling whole 50 km test blocks with replacement). The official 1,000-replicate block bootstrap with seed 20261213 was reproduced with zero numerical error on F1 intervals for all 25 archived runs; new 10,000-replicate block bootstraps were computed separately within the full test set (189 blocks), the known blocks (143 blocks), and the unseen blocks (46 blocks). Pairwise contrast intervals are exploratory and unadjusted for multiplicity.

\subsection{Scenario sensitivity and conformal calibration}
Label sensitivity varied the four most consequential disputed plots --- \texttt{U0211} (adjudicated 1, fraction 50\%), \texttt{U0389} (0, fraction 25\%), \texttt{U0427} (0, fraction 25\%), and \texttt{U0121} (0, clearing without charcoal) --- over all $2^4=16$ binary assignments while keeping model predictions and sampling weights fixed, and also evaluated reverting all 14 adjudicated units to the pre-adjudication AI labels. Scenario ranges are sensitivity bounds, not confidence intervals. Conformal calibration used MAPIE (version 1.6.0) split LAC \cite{vovk2005, romano2020, angelopoulos2023} and Mondrian partitions by biome and by class \cite{barber2023}, calibrated on the 173 valid reference units flagged for calibration in the probability design and tested on the remaining 400 units.

\section{Results}

\subsection{Model performance on the AI-interpreted probability reference}
Table~\ref{tab:modelos-ia} reports full-budget results on the 573 valid reference units. Clay v1 LoRA achieved the highest point F1 (0.4715, rounded to 0.472), followed by TerraMind LoRA (0.4298) and Prithvi-EO-2.0 LoRA (0.4106). Producer's accuracy was 0.98 for all three adapted GFMs, but user's accuracy was only 0.31 for Clay and 0.26--0.28 for the other two: after weighting, approximately 69\% of the burned area mapped by Clay disagreed with the adjudicated AI reference. AlphaEarth logistic regression reached F1 0.305 (UA 0.19, PA 0.80), while dNBR thresholds and the from-scratch U-Net stayed at F1 0.15--0.16 with user's accuracy of 0.08--0.09 and producer's accuracy of 0.99--1.00, illustrating severe commission error from semi-arid spectral confounders when thresholding dNBR alone.

Accounting for spatial clustering widened the 95\% intervals noticeably. Clay's interval moved from $[0.204, 0.673]$ under the official within-stratum unit bootstrap to $[0.111, 0.723]$ under the block-cluster bootstrap, and Prithvi's moved from $[0.170, 0.604]$ to $[0.091, 0.662]$.

\begin{table}[htbp]
\centering
\caption{Design-weighted performance at the full silver training budget on the 573 valid units of the adjudicated AI reference (11 positives, 27 NI handled by non-response adjustment). Official CIs use 2,000 stratified unit bootstraps; block-cluster CIs use 10,000 two-stage 50 km block bootstraps.}
\label{tab:modelos-ia}
{\small
\begin{tabular}{lccccc}
\toprule
Model & F1 & Official 95\% CI & Block-cluster 95\% CI & UA & PA \\
\midrule
__T3__
\bottomrule
\end{tabular}}
\end{table}

\subsection{Paired model differences and dependence on the reference}
Table~\ref{tab:pareados} lists all 21 pairwise F1 differences at full budget on the same 573 units, comparing 10,000-replicate stratified intervals and block-cluster intervals side by side. Clay's point F1 exceeded TerraMind by $+0.0417$ and Prithvi by $+0.0608$, but intervals cross zero under both resampling schemes and are wider with block clustering ($[-0.0593, +0.1529]$ and $[-0.0561, +0.1840]$, respectively). More strikingly, under block clustering the difference between Clay and AlphaEarth logistic regression ($+0.1670$), which had a positive stratified interval ($[+0.0247, +0.3225]$), also crosses zero ($[-0.0073, +0.3930]$). Only differences between the full-budget Clay model and the high-commission baselines (U-Net and dNBR) remained bounded away from zero in both schemes, and even those pointwise intervals do not account for testing 21 pairs simultaneously. TerraMind and Prithvi were statistically indistinguishable from each other ($\Delta = +0.0192$, intervals crossing zero), and their ordering swapped relative to the pre-adjudication reference.

\begin{table}[htbp]
\centering
\caption{Exploratory paired F1 differences (model A minus model B) at full budget on the same 573 valid units of the AI reference (10,000 shared replicates per scheme; pointwise intervals without multiplicity adjustment).}
\label{tab:pareados}
{\footnotesize
\begin{tabular}{lccc}
\toprule
Contrast (A $-$ B) & $\Delta$F1 & Stratified 10k 95\% CI & Block-cluster 95\% CI \\
\midrule
__T4__
\bottomrule
\end{tabular}}
\end{table}

Comparing these F1 values with scores obtained on silver labels (Table~\ref{tab:s2dom}) quantifies why reference and sampling cannot be conflated. Clay reached F1 0.966 on the 379 silver temporal test plots, against 0.472 on the design-weighted AI sample. That difference of roughly 0.49 F1 points does \emph{not} measure model degradation alone: it simultaneously mixes (i) circular agreement with high-consensus labels built partly from spectral thresholds on the silver set versus independent-looking AI visual interpretation on the probability sample, (ii) positive prevalence (88/379 = 23.2\% in S2 test versus design-weighted burned share estimated from 11/573 unweighted valid plots) and stratum weighting, and (iii) spatial overlap with training blocks. Conversely, when the reference AI reverted 6 of 17 initial positives to unburned during adjudication, Clay's weighted F1 fell from 0.57 to 0.47 and estimated area fell by 29\% (Section~\ref{sec:area}), showing how sensitive scores are to label adjudication even when predictions are frozen.

\subsection{Operational products on the same AI reference}
Table~\ref{tab:produtos} shows design-weighted F1 for operational products within their covered observation windows. FireCCI51 (2019--2022, 316 plots and 9 positives) reached 0.677, FireCCIS311 (2019--2024, 476 plots) reached 0.580, and MCD64A1 (2019--2025, 573 plots) reached 0.570, all above MapBiomas Fogo c5.1 at 0.339. Because coverage years and positive counts differ (9 positives for FireCCI51, 11 for the others), cross-product differences should not be read as head-to-head rankings on identical observations; likewise, comparisons between products and adapted GFMs on overlapping periods were not computed here as new paired tests and rely on overlapping intervals. Operational maps also share fire-related information with the silver labels on which models were trained, whereas their direct confrontation with the AI sample avoids label-creation identity only for AI labels independent of product votes.

\begin{table}[htbp]
\centering
\caption{Design-weighted F1, 95\% stratified bootstrap intervals, UA, and PA of operational products against the adjudicated AI reference within each product's coverage.}
\label{tab:produtos}
{\small
\begin{tabular}{llrrcclcc}
\toprule
Product & Years & Plots & Pos. & F1 & 95\% CI & UA & PA \\
\midrule
__T6__
\bottomrule
\end{tabular}}
\end{table}

\subsection{Label budgets and scenario sensitivity to four labels}
Table~\ref{tab:orcamentos} gives F1 on the AI reference for all training budgets (25 to 900 plots). On this reference, label efficiency curves are non-monotonic and do not identify a single best budget. TerraMind scored highest at 25 labels (0.538), Prithvi at 100 labels (0.515), and Clay at 50 labels (0.477), slightly above its full-budget score (0.472). Paired contrasts reinforce caution: Clay at all labels minus Clay at 50 labels was $-0.0057$ (10k stratified 95\% interval $[-0.120, +0.151]$, block-cluster $[-0.154, +0.226]$). Prithvi at all labels actually fell below Prithvi at 100 labels by $-0.1048$ (stratified $[-0.188, -0.034]$, block-cluster $[-0.216, -0.011]$), and U-Net at all labels fell below U-Net at 200 labels by $-0.1618$ (block-cluster $[-0.300, -0.034]$), swings consistent with tuning noise on 11 positives and a single training seed rather than a stable label-efficiency law.

With respect to hypothesis H2 in the benchmark protocol (at most 5\% of training labels retaining at least 90\% of full-budget F1 with lower bootstrap bound $\geq 0.90$ across three seeds), point ratios are suggestive but the criterion is not met: Clay at 25 labels (2.8\% of 900) retained 97\% of its full-budget F1 point estimate on the AI reference ($0.4572/0.4715$) and 95\% on S2 silver labels ($0.9146/0.9655$), yet the paired difference intervals include zero and only one training seed was run (also 25 labels correspond to 2.8\% of the pool, not exactly 5\%). Moreover, class-stratified subsampling assumes the class label of a candidate training plot is known in advance; field acquisition of positive plots can be far costlier than this count implies.

\begin{table}[htbp]
\centering
\caption{Weighted F1 on the AI reference by silver training budget (plots), plus scenario range over the 16 assignments of the four disputed labels at full budget (last column, sensitivity range rather than CI).}
\label{tab:orcamentos}
{\small
\begin{tabular}{lcccccc}
\toprule
Model & 25 & 50 & 100 & 200 & All (900) & Scenario min--max \\
\midrule
__T5__
\bottomrule
\end{tabular}}
\end{table}

Across the 16 combinations of the four disputed labels (Table~\ref{tab:sens}), Clay remained first in 16/16 scenarios, the three adapted GFMs stayed above AlphaEarth in 16/16, and AlphaEarth stayed above dNBR and U-Net in 16/16. Only Prithvi and TerraMind exchanged second place (8 scenarios each), driven by \texttt{U0389} (setting it to 1 favors Prithvi; 0 favors TerraMind). Absolute values were far from invariant: Clay's F1 ranged from 0.410 to 0.546 (positives from 10 to 14) and estimated area from 9.8 to 14.7 Mha, while reverting all 14 adjudications to the original AI labels restored 17 positives, Clay F1 0.568, and area 16.0 Mha. Thus the coarse tier structure is robust to these four labels on point estimates, while absolute F1 values move by roughly $\pm 0.07$ --- entirely inside the block-cluster confidence interval.

\begin{table}[htbp]
\centering
\caption{Sensitivity of full-budget F1 on the AI reference to 16 assignments of four disputed plots (\texttt{U0211}, \texttt{U0389}, \texttt{U0427}, \texttt{U0121}), compared with the adjudicated reference (\texttt{L1000}) and full reversion of the 14 adjudicated plots to the earlier AI labels.}
\label{tab:sens}
{\small
\begin{tabular}{lccccccc}
\toprule
Model & Min & Median & Max & Rank range & 1st place & Final & Reverted \\
\midrule
__T7__
\bottomrule
\end{tabular}}
\end{table}

\subsection{Temporal transfer S2 and the known-versus-unseen block split}
Table~\ref{tab:s2dom} separates the S2 temporal holdout (2019--2022 training, 2023--2025 testing) into blocks that also appeared in the training sample and blocks absent from training. Although no plot coordinates are shared between train and test, 143 of the 189 test blocks (75.7\%) contain training plots; these known blocks contribute 305 of the 379 test plots (80.5\%) and 75 of the 88 positives (85.2\%). Only 46 blocks are geographically unseen, contributing 74 plots and 13 positives.

In the overall 379 plots, Clay achieved F1 0.966 (block-bootstrap 95\% CI $[0.936, 0.989]$, 10k draws), Prithvi 0.954 ($[0.920, 0.982]$), and TerraMind 0.930 ($[0.889, 0.964]$). Clay minus Prithvi was $+0.0115$ with a 10k block-bootstrap interval of $[-0.0102, +0.0358]$ (Table~\ref{tab:s2pareados}), so Clay's point advantage is not statistically separated from Prithvi. When restricting to blocks already present in training, scores are nearly unchanged (Clay 0.966, Prithvi 0.953, TerraMind 0.925), and Clay minus TerraMind is $+0.0413$ ($[+0.0128, +0.0787]$).

In the 46 unseen blocks, all three adapted GFMs achieved \emph{identical} classification counts: 12 true positives, 0 false positives, and 1 false negative among 13 positives and 61 negatives, giving F1 = 0.960 with a wide block-bootstrap interval of $[0.824, 1.000]$. Consequently, every paired difference among the three GFMs in unseen blocks is exactly $0.0000$ ($[0.0000, +0.0000]$). This three-way tie is a statement about those 74 plots under silver labels, not evidence that the three architectures are equivalent in general: 13 positives cannot distinguish high-performing systems, and silver labels still reward matching the consensus rule. Even AlphaEarth (F1 0.923, CI $[0.800, 1.000]$) and U-Net (F1 0.846, $[0.625, 0.968]$) scored well on unseen blocks against silver labels, whereas the same models scored 0.305 and 0.152 against the design-weighted AI reference. The contrast between Tables~\ref{tab:modelos-ia} and \ref{tab:s2dom} is therefore the central empirical warning of the benchmark.

\begin{table}[htbp]
\centering
\caption{Temporal holdout S2 against high-consensus silver labels (not human gold), overall and split by 50 km blocks seen in training (143 blocks, 305 plots, 75 positives) versus unseen blocks (46 blocks, 74 plots, 13 positives). Entries are F1 [10,000-replicate block-bootstrap 95\% CI within each domain].}
\label{tab:s2dom}
{\small
\begin{tabular}{lccc}
\toprule
Model & All (379 plots) & Known blocks (305 plots) & Unseen blocks (74 plots) \\
\midrule
__T8__
\bottomrule
\end{tabular}}
\end{table}

\begin{table}[htbp]
\centering
\caption{Exploratory paired F1 differences in S2 (model A minus model B, all 5 models compared pairwise at full budget) with 10,000-replicate block-bootstrap intervals within each block domain.}
\label{tab:s2pareados}
{\scriptsize
\begin{tabular}{lccc}
\toprule
Contrast (A $-$ B) & All 189 test blocks & Known 143 blocks & Unseen 46 blocks \\
\midrule
__T9__
\bottomrule
\end{tabular}}
\end{table}

\subsection{Secondary transfer on silver splits S1, S3, and S4}
Table~\ref{tab:silversec} reports secondary/provisional F1 on high-consensus silver labels for spatial (S1, five-fold block average), cross-biome (S3, mean over both directions), and leave-one-state-out (S4, mean over three states) splits. Point F1 at full budget ranges from 0.86 to 0.95 in S1, 0.80 to 0.92 in S3, and 0.69 to 0.90 in S4. TerraMind in S3 full budget (0.854) sits slightly below the from-scratch U-Net (0.860), and in S4 the fixed and fitted dNBR baselines (0.751 and 0.759) beat AlphaEarth logistic regression (0.690). The Ceará holdout in S4 has only 3 positives in 118 test examples, making state-level means dominated by few events. Because silver labels incorporate dNBR and product votes, dNBR baselines are advantaged by construction in every silver column.

\begin{table}[htbp]
\centering
\caption{Secondary/provisional F1 against high-consensus silver labels by split and training budget (nested, class-stratified subsets; seed 20261214; one training seed). Dashes indicate budgets not run in the original phase-3 script; dNBR rows show the phase-3 full-pool mean.}
\label{tab:silversec}
{\small
\begin{tabular}{llrrrrr}
\toprule
Split & Model & 25 & 50 & 100 & 200 & All \\
\midrule
__T10__
\bottomrule
\end{tabular}}
\end{table}

\subsection{Conformal calibration under extreme positive scarcity}
Table~\ref{tab:conformal} reports empirical coverage at nominal level 0.90 on the probability sample calibration/test partition, where the calibration set contains only \textbf{1 positive} among 173 valid units and the test set contains \textbf{10 positives} among 400 valid units. Marginal LAC coverage is close to nominal overall for the adapted models (0.8925 Clay, 0.9000 Prithvi, 0.9150 TerraMind; 0.9450 AlphaEarth), but masks strong biome heterogeneity: in Cerrado, unweighted LAC coverage is only 0.816--0.850 for the three GFMs (0.8164 Clay), against 0.974--0.985 in Caatinga. Mondrian by biome lifted Cerrado GFM coverage to 0.879--0.899, still slightly below 0.90 and non-conclusive with one calibration positive.

For the burned class, LAC coverage is 0.80 for the four other learned models and 1.00 for U-Net over just 10 test positives. Mondrian by class (quantiles estimated separately for each class, with only one positive calibration example) produced burned-class coverage ranging from 0.40 (AlphaEarth) to 0.70 (Clay) and 0.60 (TerraMind), well below the nominal 0.90. In a companion controlled-resampling analysis on silver folds (internal technical note, 28 December 2026; \(k \in \{1,\dots,23\}\) calibration positives, 30 seeds per cell, five S1 folds), the same pattern appeared in controlled form: class-conditional Mondrian mean burned coverage fell to 0.596 at \(k=1\) with seed variance roughly 5,100 times that of marginal LAC, approaching stable coverage (mean around 0.92) only at \(k \approx 15\)--\(23\), whereas marginal LAC kept stable overall coverage around 0.86--0.88. A Beta--Binomial tail adjustment tested in that note produced identical prediction sets to Mondrian on the grid tested. The practical conclusion is that marginal conformal coverage cannot be reported as a guarantee of conditional fire-class coverage when positive calibration counts are in single digits.

\begin{table}[htbp]
\centering
\caption{Unweighted empirical coverage at nominal 0.90 on the AI-reference conformal test split (400 plots; calibration has 173 valid plots and only 1 positive). Burned-class coverage is computed on 10 test positives and is not interpretable as a reliable class guarantee.}
\label{tab:conformal}
{\small
\begin{tabular}{llcccc}
\toprule
Model & Method & Overall & Caatinga & Cerrado & Burned class (n=10) \\
\midrule
__T11__
\bottomrule
\end{tabular}}
\end{table}

\subsection{Design-based burned area estimates and computational cost}
\label{sec:area}
Design-based cumulative burned area summed over 2019--2025 is estimated at 11.4 Mha (95\% bootstrap interval 3.8--20.8 Mha; analytical interval 3.0--19.8 Mha), or 2.7\% of the plot-year domain (Table~\ref{tab:area}). By biome, Cerrado accounts for 7.1 Mha (8 positives) and Caatinga for 4.3 Mha (3 positives, interval from 0 to 10.7 Mha); by state, PI 7.5 Mha (5 positives), MA 3.9 Mha (6 positives), and CE 0 Mha (0 positives among 134 valid plots). Before adjudication removed 6 of 17 initial AI positives, the estimate had been 16.0 Mha (7.4--26.0 Mha), a reduction of 4.6 Mha (29\%). Each of the disputed high-stratum plots carries a large expansion weight, so cumulative area is sensitive to a handful of interpretations. Area is summed across years (a pixel or plot burning in more than one year contributes in each year), and domains with 0--3 positives do not support precise area inference.

\begin{table}[htbp]
\centering
\caption{Design-based cumulative burned area (2019--2025, in million hectares) from the adjudicated AI reference (not human gold), with 2,000-replicate stratified bootstrap 95\% intervals.}
\label{tab:area}
{\small
\begin{tabular}{lcccc}
\toprule
Domain & Positive plots & Area (Mha) & 95\% bootstrap interval (Mha) \\
\midrule
__T12__
\bottomrule
\end{tabular}}
\end{table}

Table~\ref{tab:cost} reports measured training and inference times recorded in the saved inference JSON files. All training ran locally on Apple Silicon (Mac mini, MPS acceleration) without paid cloud compute, using TerraTorch 1.2.16, PEFT 0.22.0, PyTorch 2.15.0, and Python 3.12 (versions reported for the 26 December 2026 environment). LoRA reduced trainable parameters to 0.45--1.19 million compared with 24.49 million for a full U-Net trained from scratch, and full-budget LoRA training times on 900 plots ranged from about 98 seconds (TerraMind) to 255 seconds (Prithvi), although total embedding extraction and caching time upstream of the adapter run is not included in the adapter JSON timers.

\begin{table}[htbp]
\centering
\caption{Recorded model size and wall-clock times from the saved \texttt{predicoes\_ouro/*\_\_ball.json} metadata (full silver budget: 900 training plots; inference on 600 reference plots). Local MPS execution, zero cloud cost. U-Net total parameters (24.49 M) come from \texttt{eval/tabela\_custo.csv}; n/r indicates timer not recorded in the JSON.}
\label{tab:cost}
{\small
\begin{tabular}{lrrrr}
\toprule
Model & Trainable (M) & Total (M) & Train (s) & Infer. (ms/plot) \\
\midrule
__T13__
\bottomrule
\end{tabular}}
\end{table}

\section{Discussion}
Three findings organize the benchmark. First, high F1 against silver labels coexists with substantial apparent commission error against a probability sample interpreted by AI. Clay went from 0.966 F1 on silver temporal holdout plots to 0.472 on the AI-interpreted probability sample. This comparison cannot be reduced to either ``silver labels are wrong'' or ``GFMs fail in semi-arid biomes'': silver labels were constructed from consensus rules that include dNBR and operational maps, which reward matching the consensus logic, while the AI interpreter applied a conservative visual rule (requiring $\geq 50\%$ burned fraction in the 30 m plot, assigning 0 in borderline 25\% cases, and reverting six of its initial 17 positives during adjudication). Model commission of 0.69--0.92 on the AI sample can therefore reflect a combination of true over-detection on bare soil or deciduous senescence and a conservative reference label that undercounts partial burns. Only blind human photo-interpretation, with an explicit fractional-cover rule, can decompose these two sources.

Second, model ranking on the probability sample is far weaker than point F1 values suggest. Clay ranks first in all 16 four-label scenarios, but once spatial clustering by 50 km block is incorporated, its F1 advantage over TerraMind, Prithvi, and even AlphaEarth logistic regression has a pointwise 95\% interval crossing zero. Even the apparent label-efficiency optimum (Clay at 50 labels, TerraMind at 25, Prithvi at 100) changes with the budget and shows non-monotonic drops between subset sizes on a single seed. Publishing paired intervals --- including block-cluster intervals --- prevents a leaderboard with 0.472, 0.430, and 0.411 from being misread as evidence of a clear three-way hierarchy.

Third, spatial overlap and reference provenance must be reported together in transfer claims. The temporal split S2 separates calendar years (2019--2022 versus 2023--2025) but not space: 143 of 189 test blocks appear in training, and known blocks hold 85\% of test positives. When restricting to the 46 unseen blocks, the three LoRA-adapted GFMs happen to predict identically on those 74 plots. Reporting both block groups demonstrates that the high overall S2 scores are neither purely a product of memorizing identical plots nor evidence of strong geographic generalization: on genuinely unseen blocks, the sample is too small (13 positives) to separate the adapted GFMs, and silver-label circularity remains present in both domains.

For a first independent human validation, the priority is clear from the sensitivity analysis: blind human interpretation of the full probability sample --- or at minimum the four priority disputed plots and a random subset of strata --- preserving the probability weights, hiding model probabilities, pre-labels, strata, and prior AI labels, and recording inter-annotator agreement. Reviewing only the discordant cases without a random component would correct specific disagreements while leaving shared AI biases unmeasured in the 499 unreviewed plots. Operationally, conditional conformal statements for burned areas should be withheld unless at least 10--15 positive calibration examples exist in the relevant domain; below five calibration positives, only marginal intervals accompanied by empirical per-class coverage intervals should be reported.

\section{Limitations}
The primary reference is an adjudicated AI-interpreted sample rather than blind human ground truth. Interpretation relied on one AI assistant, with a second AI reviewing only 101 units selected toward difficult cases (low binary $\kappa=0.165$) and the same first AI adjudicating all 14 disagreements, reversing 6 of 17 initial positives toward 0. This rule can depress estimated fire prevalence and inflate apparent commission of maps, while 499 plots never received a second review. Only 11 burned units remain in the 573 interpretable plots (10 in the conformal test split and 1 in calibration), producing wide intervals, sensitivity of absolute F1 to four borderline plots (Clay 0.41--0.55), and uninformative class-conditional conformal guarantees.

Training used a single random seed per configuration on silver labels whose construction shares dNBR and operational products, creating circularity on silver evaluations and favoring dNBR baselines there. Operational product comparisons used different temporal windows (e.g., FireCCI51 only 2019--2022), and paired product-versus-model contrasts on matched windows were not newly computed. Block-cluster intervals used 50 km blocks (230 clusters on the probability sample) with pointwise, unadjusted percentiles; training-seed variance and cost of acquiring field labels were not modeled. Legacy Clay v1 was used instead of Clay v1.5 because of the installed TerraTorch version.

These limitations bound the scope of the accuracy claims to this frame, period, and interpretation procedure, but they do not invalidate the benchmark framework, its probability sampling design, or the paired uncertainty protocol proposed for human ground-truth validation.

\section{Conclusion}
In the Caatinga and Cerrado of Maranhão, Piauí, and Ceará (2019--2025), LoRA-adapted geospatial foundation models reached high scores against high-consensus silver labels (Clay 0.966 on S2), whereas against a design-weighted AI-interpreted probability reference Clay obtained 0.472, TerraMind 0.430, and Prithvi 0.411, with widespread commission disagreement and overlapping paired intervals. Block-cluster bootstrapping shows that model ordering on the probability reference is statistically unresolved even against AlphaEarth embeddings, and 46 genuinely unseen temporal test blocks yielded an exact three-way tie among the adapted GFMs. Operational products (FireCCI51 0.68, FireCCIS311 0.58, MCD64A1 0.57, MapBiomas Fogo 0.34) and cumulative area estimation (11.4 Mha, 95\% interval 3.8--20.8) likewise depend on the reference and coverage window. The results support publishing the benchmark as a transparent evaluation framework with fixed predictions and reproducible design-based estimators, while reserving strong claims of cross-biome generalization and conditional conformal reliability for an independent blind human reference.

\section*{Data, code, and provenance}
{\raggedright
All numbers in this draft come from verified local files of the repository \texttt{benchmark-caatinga-cerrado-gfm} and the archived 26 December 2026 S2 experiment. Primary tables come from \texttt{eval/referencia\_ia\_final/} (\texttt{fase3/}, \texttt{fase4/}, \texttt{fase5\_auditoria\_produtos/}, \texttt{fase5\_conformal/}, \texttt{area/}) and sensitivity ranges from \texttt{eval/sensibilidade\_limitrofes/}. Secondary silver split numbers come from \texttt{eval/fase4\_eficiencia\_rotulos/tabela\_f1\_modelo\_split\_orcamento.csv}, \texttt{eval/fase3\_baselines/metricas\_media\_por\_split.csv}, and the S2 temporal runs archived in \texttt{outputs/S2/}. New paired stratified and block-cluster contrasts were computed without model re-training or inference from the frozen files \texttt{data/interim/predicoes\_ouro/*.json} and \texttt{data/benchmark/splits/S1\_espacial\_blocos.csv.gz} by \texttt{manuscrito\_rascunho/v2\_kimi/contrastes\_gfm\_v2.py}; full 41-row and 30-row contrast tables, per-model block CIs, and a machine-readable summary are saved alongside this manuscript (\texttt{contrastes\_referencia\_ia\_pareados.csv}, \texttt{modelos\_referencia\_ia\_f1\_ci.csv}, \texttt{s2\_por\_dominio\_blocos.csv}, \texttt{s2\_contrastes\_por\_dominio\_blocos.csv}, \texttt{resumo\_gfm\_v2.json}). The conformal companion analysis is an unpublished internal technical note in \texttt{eval/fase5\_conformal/nota\_escassez\_positivos\_kimi/}. Per-unit AI labels and predictions are not redistributed publicly here because they act as pre-labels. AI assistance was used in AI-reference interpretation, analysis code, and drafting; human author verification and blind human ground-truth interpretation are still pending.
\par}

\begin{thebibliography}{99}
\small
\bibitem{stehman2014} Stehman, S. V. (2014). Estimating area and map accuracy for stratified random sampling when the strata are different from the map classes. \emph{International Journal of Remote Sensing}, 35(13), 4923--4939. \url{https://doi.org/10.1080/01431161.2014.930207}
\bibitem{olofsson2014} Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E., and Wulder, M. A. (2014). Good practices for estimating area and assessing accuracy of land change. \emph{Remote Sensing of Environment}, 148, 42--57.
\bibitem{prithvi2024} Szwarcman, D. et al. (2024). Prithvi-EO-2.0: A Versatile Multi-Temporal Foundation Model for Earth Observation Applications. \url{https://arxiv.org/abs/2412.02732}
\bibitem{terramind2025} Jakubik, J. et al. (2025). TerraMind: Large-Scale Generative Multimodality for Earth Observation. ICCV 2025. \url{https://arxiv.org/abs/2504.11171}
\bibitem{claymodel} Clay Foundation. Clay v1 model repository and weights. \url{https://huggingface.co/made-with-clay/Clay}
\bibitem{alphaearth2025} Brown et al. (2025). AlphaEarth Foundations: An embedding field model. \url{https://arxiv.org/abs/2507.22291}
\bibitem{hu2022lora} Hu, E. J. et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. \url{https://arxiv.org/abs/2106.09685}
\bibitem{lorafire2026} Low-Rank Adaptation of Geospatial Foundation Models for Wildfire Mapping Using Sentinel-2 Data (2026). \url{https://arxiv.org/abs/2605.04989}
\bibitem{pangaea2024} PANGAEA: A Global and Inclusive Benchmark for Geospatial Foundation Models (2024). \url{https://arxiv.org/abs/2412.04204}
\bibitem{alencar2022} Alencar et al. (2022). Long-Term Landsat-Based Monthly Burned Area Dataset for the Brazilian Biomes Using Deep Learning. \emph{Remote Sensing}, 14(11), 2510. \url{https://doi.org/10.3390/rs14112510}
\bibitem{mcd64cerrado2019} How well do global burned area products represent fire patterns in the Brazilian Savannas biome? An accuracy assessment of the MCD64 collections. \emph{International Journal of Applied Earth Observation and Geoinformation} (JAG), 2019. \url{https://www.sciencedirect.com/science/article/abs/pii/S0303243419300248}
\bibitem{roteta2019} Roteta et al. (2019). Development of a Sentinel-2 burned area algorithm: Generation of a small fire database for sub-Saharan Africa. \emph{Remote Sensing of Environment}, 222, 1--17. \url{https://doi.org/10.1016/j.rse.2018.12.011}
\bibitem{mapbiomasatbd} MapBiomas Fogo, Algorithm Theoretical Basis Document (ATBD), Collections 4 and 5.1. \url{https://brasil.mapbiomas.org/wp-content/uploads/sites/4/2025/06/ATBD-MapBiomas-Fogo-Colecao-4.pdf}
\bibitem{monitorfogo} MapBiomas Monitor do Fogo: method description (monthly Sentinel-2 10 m mapping within a 5 km buffer of INPE hotspots). \url{https://old-brasil.mapbiomas.org/en/metodo-mapbiomas-monitor-do-fogo/}
\bibitem{vovk2005} Vovk, V., Gammerman, A., and Shafer, G. (2005). \emph{Algorithmic Learning in a Random World}. Springer.
\bibitem{romano2020} Romano, Y., Sesia, M., and Candès, E. J. (2020). Classification with valid and adaptive coverage. \emph{Advances in Neural Information Processing Systems (NeurIPS)}, 33, 11205--11215.
\bibitem{angelopoulos2023} Angelopoulos, A. N., and Bates, S. (2023). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. \emph{Foundations and Trends in Machine Learning}, 16(4), 494--591.
\bibitem{barber2023} Barber, R. F., Candès, E. J., Ramdas, A., and Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. \emph{Annals of Statistics}, 51(2), 816--845.
\end{thebibliography}

\end{document}
"""

for tag, rows in [
    ("__T3__", t3_rows), ("__T4__", t4_rows), ("__T5__", t5_rows), ("__T6__", t6_rows),
    ("__T7__", t7_rows), ("__T8__", t8_rows), ("__T9__", t9_rows), ("__T10__", t10_rows),
    ("__T11__", t11_rows), ("__T12__", t12_rows), ("__T13__", t13_rows),
]:
    assert tag in tex, tag
    tex = tex.replace(tag, "\n".join(rows))

out_tex = HERE / "manuscrito_v2_completo.tex"
out_tex.write_text(tex, encoding="utf-8")
print("Wrote", out_tex, "bytes:", out_tex.stat().st_size)
print("Sections:", tex.count("\\section{"), "subsections:", tex.count("\\subsection{"), "tables:", tex.count("\\begin{table}"), "bibitems:", tex.count("\\bibitem"))
