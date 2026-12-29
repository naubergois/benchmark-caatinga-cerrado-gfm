#!/usr/bin/env python3
"""Paired and block-clustered contrasts for GFM Caatinga-Cerrado (card #552, innovation ia2bf4bc162).

Run from repository root with .venv/bin/python.
No model training or inference: uses only saved predictions and labels.
Part A: probability sample against adjudicated AI-interpreted reference (NOT human gold),
        573 valid units (11 positives), design weights w = N_h / n'_h, official 2,000-rep
        stratified bootstrap (reproducibility check) + 10,000-rep paired stratified and
        two-stage block-cluster bootstrap (50 km blocks, shared across all models).
Part B: temporal split S2 against high-consensus silver labels (secondary/provisional),
        379 test plots (88 positives), separated into known blocks (143 blocks seen in training)
        and unseen blocks (46 blocks absent from training), with paired block bootstrap.
"""
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import avaliar_referencia_amostral as ar  # noqa: E402

OUT = ROOT / "manuscrito_rascunho" / "v2_kimi"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = ["clay_lora", "terramind_lora", "prithvi_lora", "aef_logreg", "unet_scratch", "dnbr_fixo_027", "dnbr_limiar_tr"]
LABEL = {
    "clay_lora": "Clay v1 LoRA",
    "terramind_lora": "TerraMind LoRA",
    "prithvi_lora": "Prithvi-EO-2.0 LoRA",
    "aef_logreg": "AlphaEarth logreg",
    "unet_scratch": "U-Net (scratch)",
    "dnbr_fixo_027": "dNBR >= 0.27",
    "dnbr_limiar_tr": "dNBR fitted",
}


def f1_batch(y2d, m2d, w2d):
    tp = (w2d * y2d * m2d).sum(-1)
    fp = (w2d * (1 - y2d) * m2d).sum(-1)
    fn = (w2d * y2d * (1 - m2d)).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * tp / (2 * tp + fp + fn)


def ci95(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def make_block_replicates(strata, blocks, B=10000, seed=20261229):
    """Two-stage stratified block bootstrap with fixed n'_h units drawn per stratum.

    Within each stratum h, draw m_h blocks with replacement (m_h = number of distinct blocks
    in stratum h), pool the units belonging to the drawn blocks, then draw n'_h units with
    replacement from that pool. Returns (B, n) matrix of unit indices.
    """
    rng = np.random.default_rng(seed)
    n = len(strata)
    R = np.empty((B, n), dtype=np.int32)
    for h in np.unique(strata):
        pos = np.where(strata == h)[0]
        bvals = blocks[pos]
        uniq, inv = np.unique(bvals, return_inverse=True)
        # groups of positions (into pos) for each unique block
        groups = [pos[inv == k] for k in range(len(uniq))]
        m_h = len(groups)
        nh = len(pos)
        for b in range(B):
            chosen = rng.integers(0, m_h, size=m_h)
            pool = np.concatenate([groups[j] for j in chosen])
            draw = pool[rng.integers(0, len(pool), size=nh)]
            R[b, pos] = draw
    return R


def main():
    # ---------------- Part A: probability sample on AI reference ----------------
    labels, _ = ar.load_reference("ia", ROOT / "eval/referencia_ia_final/referencia_ia_final_600.csv")
    g = pd.read_csv(ar.REF / "sample_master.csv").merge(labels[["unit_id", "ref_queimado"]], on="unit_id", how="left", validate="1:1")
    g["y_ref"] = pd.to_numeric(g.ref_queimado, errors="coerce")
    v, _nr = ar.D.prepare(g)
    s1 = pd.read_csv(ROOT / "data/benchmark/splits/S1_espacial_blocos.csv.gz")
    bmap = s1[s1.papel == "ouro"].set_index("unit_id")["block"]
    v["block"] = v.unit_id.map(bmap)
    assert len(v) == 573 and v.y_ref.sum() == 11 and v.stratum.nunique() == 30
    assert v.block.notna().all()

    strata = v.stratum.to_numpy()
    blocks = v.block.to_numpy()
    y = v.y_ref.to_numpy(float)
    w = v.w.to_numpy(float)

    maps = ar.model_maps()
    keys = [(m, "all") for m in MODEL_ORDER] + [(m, b) for m in MODEL_ORDER[:5] for b in ["25", "50", "100", "200"]]
    # Verify official 2,000-rep stratified bootstrap reproduces published CIs for full-budget models
    R2000 = ar.D.replicates(strata, B=2000, seed=20261218)
    pub4 = pd.read_csv(ROOT / "eval/referencia_ia_final/fase4/metricas_modelos_por_orcamento.csv")
    pub3 = pd.read_csv(ROOT / "eval/referencia_ia_final/fase3/metricas_baselines.csv")
    pub = pd.concat([pub4, pub3], ignore_index=True)
    pub_all = pub[(pub.agrupamento == "geral") & (pub.orcamento.astype(str) == "all")]

    max_err = 0.0
    for m in MODEL_ORDER:
        pred, _, _ = maps[(m, "all")]
        x = v.unit_id.map(pred).to_numpy(float)
        row = pub_all[pub_all.modelo == m].iloc[0]
        est = ar.D._metrics_from_totals(*ar.D.totals(y, x, w))
        bt = f1_batch(y[R2000], x[R2000], w[R2000])
        lo, hi = np.nanpercentile(bt, [2.5, 97.5])
        err = max(abs(est["f1"] - row.f1), abs(lo - row.f1_ic95_lo), abs(hi - row.f1_ic95_hi))
        max_err = max(max_err, err)
    assert max_err < 6e-5, f"Published reproduction failed: max_err={max_err}"
    print(f"Official reproduction OK (max abs diff vs published CSV = {max_err:.2e})")

    # 10,000-rep paired stratified and block-cluster bootstraps (shared indices across models)
    R10 = ar.D.replicates(strata, B=10000, seed=20261228)
    Rblk = make_block_replicates(strata, blocks, B=10000, seed=20261229)
    print(f"Unique 50 km blocks among 573 valid units: {len(np.unique(blocks))}")

    scores = {}
    summary_rows = []
    for m, b in keys:
        pred, _, _ = maps[(m, b)]
        x = v.unit_id.map(pred).to_numpy(float)
        f_obs = float(ar.D._metrics_from_totals(*ar.D.totals(y, x, w))["f1"])
        f_st = f1_batch(y[R10], x[R10], w[R10])
        f_bl = f1_batch(y[Rblk], x[Rblk], w[Rblk])
        scores[(m, b)] = (f_obs, f_st, f_bl)
        st_lo, st_hi = ci95(f_st)
        bl_lo, bl_hi = ci95(f_bl)
        summary_rows.append(dict(modelo=m, orcamento=b, f1=f_obs, ci95_estrat_lo=st_lo, ci95_estrat_hi=st_hi,
                                 ci95_bloco_lo=bl_lo, ci95_bloco_hi=bl_hi, n_blocos_50km=len(np.unique(blocks))))
    pd.DataFrame(summary_rows).to_csv(OUT / "modelos_referencia_ia_f1_ci.csv", index=False)

    pairs = list(itertools.combinations([(m, "all") for m in MODEL_ORDER], 2))
    pairs += [((m, "all"), (m, b)) for m in MODEL_ORDER[:5] for b in ["25", "50", "100", "200"]]
    crows = []
    for a, b in pairs:
        fa, sa, ba = scores[a]
        fb, sb, bb = scores[b]
        d_st = sa - sb
        d_bl = ba - bb
        st_lo, st_hi = ci95(d_st)
        bl_lo, bl_hi = ci95(d_bl)
        crows.append(dict(modelo_A=a[0], orc_A=a[1], modelo_B=b[0], orc_B=b[1], delta_F1=fa - fb,
                          ci95_estrat10k_lo=st_lo, ci95_estrat10k_hi=st_hi,
                          ci95_bloco_lo=bl_lo, ci95_bloco_hi=bl_hi))
    cdf = pd.DataFrame(crows)
    cdf.to_csv(OUT / "contrastes_referencia_ia_pareados.csv", index=False)

    # ---------------- Part B: S2 temporal holdout on silver labels ----------------
    cache = pd.read_parquet(ROOT / "data/chips/fase4_cache.parquet", columns=["unit_id", "year", "rotulo_prata", "block"])
    s2 = pd.read_csv(ROOT / "data/benchmark/splits/S2_temporal.csv.gz").set_index("unit_id")
    train = cache[cache.unit_id.map(s2.papel_split) == "treino"]
    test = cache[cache.year >= 2023].reset_index(drop=True)
    yt = test.rotulo_prata.to_numpy(int)
    bt = test.block.to_numpy()
    known_mask = test.block.isin(set(train.block)).to_numpy()
    assert len(test) == 379 and yt.sum() == 88 and known_mask.sum() == 305 and yt[known_mask].sum() == 75

    runs = {}
    s2_dir = Path("/Users/naubergois/Documents/Codex/2026-12-26/c/outputs/S2/runs")
    for p in s2_dir.glob("*.json"):
        d = json.loads(p.read_text())
        runs[(d["modelo"], str(d["orcamento"]))] = d
    assert len(runs) == 25

    s2_models = ["clay_lora", "terramind_lora", "prithvi_lora", "aef_logreg", "unet_scratch"]
    domains = [
        ("all_379", np.ones(379, bool), 10000),
        ("known_blocks", known_mask, 10000),
        ("unseen_blocks", ~known_mask, 10000),
    ]

    def block_weights(mask, B, seed):
        ub, idx = np.unique(bt[mask], return_inverse=True)
        rng = np.random.default_rng(seed)
        counts = np.array([np.bincount(rng.choice(len(ub), len(ub), replace=True), minlength=len(ub)) for _ in range(B)], float)
        sub_pos = np.where(mask)[0]
        # map domain-local weights to full 379 length
        W = np.zeros((B, 379), float)
        for k in range(len(sub_pos)):
            W[:, sub_pos[k]] = counts[:, idx[k]]
        return W

    def f1_w(yy, pp, W):
        tp = W @ (pp * yy)
        fp = W @ (pp * (1 - yy))
        fn = W @ ((1 - pp) * yy)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 2 * tp / (2 * tp + fp + fn)

    # cross-check official 1000-rep CIs (seed 20261213) for all 25 runs
    W_off = block_weights(np.ones(379, bool), 1000, 20261213)
    max_s2_err = 0.0
    for key, d in runs.items():
        p = np.array(d["prob_teste"], float)
        assert len(p) == 379
        pred = (p >= 0.5).astype(float)
        assert int(pred @ yt) == d["tp"] and int(pred.sum()) == d["tp"] + d["fp"], f"alignment failed {key}"
        f_dist = f1_w(yt.astype(float), pred, W_off)
        lo, hi = np.percentile(f_dist, [2.5, 97.5])
        max_s2_err = max(max_s2_err, abs(lo - d["f1_ic95_lo"]), abs(hi - d["f1_ic95_hi"]))
    assert max_s2_err < 2e-5, f"S2 official CI reproduction failed: {max_s2_err}"
    print(f"S2 official block bootstrap reproduction OK (max err = {max_s2_err:.2e}); all 25 TP/FP/FN matched")

    s2_perf_rows = []
    s2_con_rows = []
    for dname, dmask, B in domains:
        W = block_weights(dmask, B, seed=20261228 + (0 if dname == "all_379" else (1 if dname == "known_blocks" else 2)))
        dom_scores = {}
        for m in s2_models:
            for b in (["all"] if dname != "all_379" else ["all", "25", "50", "100", "200"]):
                d = runs[(m, b)]
                pred = (np.array(d["prob_teste"], float) >= 0.5).astype(float)
                # unweighted metrics inside domain
                mm = pred[dmask]
                yy = yt[dmask]
                tp, fp, fn = int((mm * yy).sum()), int((mm * (1 - yy)).sum()), int(((1 - mm) * yy).sum())
                tn = int(((1 - mm) * (1 - yy)).sum())
                f_obs = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
                prec = tp / (tp + fp) if (tp + fp) else float("nan")
                rec = tp / (tp + fn) if (tp + fn) else float("nan")
                f_dist = f1_w(yt.astype(float), pred, W)
                lo, hi = ci95(f_dist)
                dom_scores[(m, b)] = (f_obs, f_dist)
                s2_perf_rows.append(dict(dominio=dname, modelo=m, orcamento=b, n=int(dmask.sum()), pos=int(yy.sum()),
                                         blocos=len(np.unique(bt[dmask])), f1=f_obs, ci95_bloco_lo=lo, ci95_bloco_hi=hi,
                                         precisao=prec, recall=rec, tp=tp, fp=fp, fn=fn, tn=tn))
        pairs_dom = list(itertools.combinations([(m, "all") for m in s2_models], 2))
        if dname == "all_379":
            pairs_dom += [((m, "all"), (m, "25")) for m in s2_models]
        for a, b in pairs_dom:
            fa, da = dom_scores[a]
            fb, db = dom_scores[b]
            lo, hi = ci95(da - db)
            s2_con_rows.append(dict(dominio=dname, modelo_A=a[0], orc_A=a[1], modelo_B=b[0], orc_B=b[1],
                                    delta_F1=fa - fb, ci95_bloco_lo=lo, ci95_bloco_hi=hi))
    pd.DataFrame(s2_perf_rows).to_csv(OUT / "s2_por_dominio_blocos.csv", index=False)
    pd.DataFrame(s2_con_rows).to_csv(OUT / "s2_contrastes_por_dominio_blocos.csv", index=False)

    # Compact JSON summary for manuscript tables
    ms_df = pd.DataFrame(summary_rows)
    ms_all = ms_df[ms_df.orcamento == "all"].set_index("modelo").to_dict("index")
    out_json = dict(
        ai_reference=dict(n_valid=573, pos=11, ni=27, n_blocks=int(len(np.unique(blocks))), repro_max_err=max_err,
                          models_all=ms_all),
        s2=dict(n_train=505, pos_train=83, n_test=379, pos_test=88, n_blocks_test=189, n_blocks_known=143,
                n_blocks_unseen=46, known=dict(n=305, pos=75), unseen=dict(n=74, pos=13), repro_max_err=max_s2_err),
    )
    (OUT / "resumo_gfm_v2.json").write_text(json.dumps(out_json, indent=2))
    print("\n--- Full-budget F1 on AI reference (strat 10k CI vs block-cluster CI) ---")
    for m in MODEL_ORDER:
        r = ms_all[m]
        print(f"{m:15s} F1={r['f1']:.4f}  estrat=[{r['ci95_estrat_lo']:.4f}, {r['ci95_estrat_hi']:.4f}]  bloco=[{r['ci95_bloco_lo']:.4f}, {r['ci95_bloco_hi']:.4f}]")
    print("\n--- Key paired contrasts on AI reference (Clay - other, all budget) ---")
    for r in crows:
        if r["modelo_A"] == "clay_lora" and r["orc_A"] == "all" and r["orc_B"] == "all":
            print(f"vs {r['modelo_B']:15s} d={r['delta_F1']:+.4f}  estrat=[{r['ci95_estrat10k_lo']:+.4f}, {r['ci95_estrat10k_hi']:+.4f}]  bloco=[{r['ci95_bloco_lo']:+.4f}, {r['ci95_bloco_hi']:+.4f}]")
    print("\n--- S2 by block domain (all budget) ---")
    for r in s2_perf_rows:
        if r["orcamento"] == "all":
            print(f"{r['dominio']:14s} {r['modelo']:15s} F1={r['f1']:.4f} [{r['ci95_bloco_lo']:.4f}; {r['ci95_bloco_hi']:.4f}] UA={r['precisao']:.3f} PA={r['recall']:.3f} FP={r['fp']} FN={r['fn']}")
    print("\n--- S2 paired deltas (all budget) ---")
    for r in s2_con_rows:
        if r["orc_A"] == "all" and r["orc_B"] == "all":
            print(f"{r['dominio']:14s} {r['modelo_A']:14s}-{r['modelo_B']:14s} d={r['delta_F1']:+.4f} [{r['ci95_bloco_lo']:+.4f}; {r['ci95_bloco_hi']:+.4f}]")


if __name__ == "__main__":
    main()
