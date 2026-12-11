"""Fase 5 (1/2) — calibração conformal split com MAPIE sobre as probabilidades de scripts/run_fase5_conformal.py.

AVISO: referência = prata de alto consenso (PROVISÓRIO, NÃO é ouro).
Método principal: mapie.classification.SplitConformalClassifier(prefit=True, conformity_score="lac"), níveis nominais
90% e 95%, calibrado no subconjunto de calibração (20% do treino do fold) e aplicado ao teste do fold.
O estimador "prefit" é um repasse das probabilidades já calculadas (ProbRepasse), então o MAPIE só faz a calibração.
Conferência: o quantil da implementação própria (src/bccgfm/eval/conformal.py) tem de dar os mesmos conjuntos.
Variante complementar (implementação própria): conformal condicional à classe (Mondrian por rótulo), um quantil para
queimado e outro para não queimado — mira cobertura nominal em CADA classe, importante com ~19% de positivos.
Métricas por modelo × split × fold × nível: cobertura empírica, cobertura por classe, tamanho médio do conjunto,
fração de conjuntos incertos ({0,1}), vazios e unitários; F1 da predição pontual (p >= 0,5) para referência.
Agregado por split: unidades de teste de todos os folds empilhadas, IC 95% da cobertura por bootstrap de blocos de 50 km
(1000 réplicas, seed 20261217), e média simples entre folds.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from bccgfm.eval.conformal import _qhat  # noqa: E402
from bccgfm.eval.metrics import f1_iou  # noqa: E402
import mapie  # noqa: E402
from mapie.classification import SplitConformalClassifier  # noqa: E402

OUT = ROOT / "eval" / "fase5_conformal"; RUNS = OUT / "runs"; NIV = [0.90, 0.95]; SEED = 20261217
REF = "prata_PROVISORIO"; NOME = {"clay_lora": "Clay v1 LoRA", "prithvi_lora": "Prithvi-EO-2.0 LoRA", "aef_logreg": "AlphaEarth logreg"}


class ProbRepasse(ClassifierMixin, BaseEstimator):
    """Classificador 'já treinado': a entrada X[:, 0] é a probabilidade de queimado calculada fora."""
    def fit(self, X=None, y=None):
        self.classes_ = np.array([0, 1]); return self

    def predict_proba(self, X):
        p = np.clip(np.asarray(X, float)[:, 0], 0, 1); return np.column_stack([1 - p, p])

    def predict(self, X):
        return (np.asarray(X, float)[:, 0] >= 0.5).astype(int)


def mapie_sets(pc, yc, pt):
    m = SplitConformalClassifier(estimator=ProbRepasse().fit(), confidence_level=NIV, conformity_score="lac", prefit=True)
    m.conformalize(pc.reshape(-1, 1), yc)
    _, s = m.predict_set(pt.reshape(-1, 1))  # (n, 2 classes, n_niveis)
    return {lv: s[:, :, i].astype(bool) for i, lv in enumerate(NIV)}


def own_sets(pc, yc, pt, lv, mondrian=False):
    sc = np.where(yc == 1, 1 - pc, pc)
    if not mondrian:
        q = _qhat(sc, 1 - lv); return np.stack([pt <= q, 1 - pt <= q], 1)
    q0, q1 = _qhat(sc[yc == 0], 1 - lv), _qhat(sc[yc == 1], 1 - lv)
    return np.stack([pt <= q0, 1 - pt <= q1], 1)


def set_metrics(S, y):
    cov = S[np.arange(len(y)), y]; size = S.sum(1)
    return dict(cobertura=cov.mean(), cobertura_queimado=cov[y == 1].mean() if (y == 1).any() else np.nan,
                cobertura_nao_queimado=cov[y == 0].mean() if (y == 0).any() else np.nan, tamanho_medio=size.mean(),
                frac_incertos=(size == 2).mean(), frac_vazios=(size == 0).mean(), frac_unitarios=(size == 1).mean()), cov


def boot_cov(cov, blocks, n=1000):
    rng = np.random.default_rng(SEED); ub = np.unique(blocks); ix = {b: np.where(blocks == b)[0] for b in ub}; st = []
    for _ in range(n):
        st.append(cov[np.concatenate([ix[b] for b in rng.choice(ub, len(ub))])].mean())
    return np.percentile(st, 2.5), np.percentile(st, 97.5)


def main():
    rows, pooled = [], {}
    mism = 0
    for f in sorted(RUNS.glob("*.json")):
        r = json.loads(f.read_text())
        pc, yc = np.array(r["prob_cal"]), np.array(r["y_cal"]); pt, yt = np.array(r["prob_teste"]), np.array(r["y_teste"])
        ms = mapie_sets(pc, yc, pt); f1 = f1_iou(yt, (pt >= 0.5).astype(int))["f1"]
        for lv in NIV:
            for metodo, S in (("mapie_split_lac", ms[lv]), ("mondrian_classe_proprio", own_sets(pc, yc, pt, lv, True))):
                if metodo == "mapie_split_lac":
                    mism += int((own_sets(pc, yc, pt, lv) != S).any(1).sum())
                m, cov = set_metrics(S, yt)
                rows.append(dict(referencia=REF, modelo=r["modelo"], split=r["split"], fold=r["fold"], metodo=metodo, nivel_nominal=lv,
                                 n_cal=r["n_cal"], pos_cal=r["pos_cal"], n_teste=r["n_teste"], pos_teste=r["pos_teste"], f1_pontual=f1,
                                 aviso_poucos_positivos=bool(r["pos_teste"] < 10), **m))
                k = (r["modelo"], r["split"], metodo, lv); P = pooled.setdefault(k, {"S": [], "y": [], "b": [], "f": []})
                P["S"].append(S); P["y"].append(yt); P["b"].append(np.array(r["bloco_teste"])); P["f"].append(r["fold"])
    R = pd.DataFrame(rows); R.to_csv(OUT / "conformal_por_fold.csv", index=False, float_format="%.4f")
    agg = []
    for (mo, sp, me, lv), P in pooled.items():
        S, y, b = np.vstack(P["S"]), np.concatenate(P["y"]), np.concatenate(P["b"])
        m, cov = set_metrics(S, y); lo, hi = boot_cov(cov.astype(float), b)
        fm = R[(R.modelo == mo) & (R.split == sp) & (R.metodo == me) & (R.nivel_nominal == lv)]
        agg.append(dict(referencia=REF, modelo=mo, split=sp, metodo=me, nivel_nominal=lv, n_folds=len(P["f"]), n_teste=len(y), pos_teste=int(y.sum()),
                        **m, cobertura_ic95_lo=lo, cobertura_ic95_hi=hi, cobertura_media_folds=fm.cobertura.mean(),
                        cobertura_min_fold=fm.cobertura.min(), tamanho_medio_media_folds=fm.tamanho_medio.mean(),
                        frac_incertos_media_folds=fm.frac_incertos.mean(), f1_pontual_media_folds=fm.f1_pontual.mean(),
                        atinge_nominal=bool(m["cobertura"] >= lv)))
    A = pd.DataFrame(agg).sort_values(["metodo", "split", "modelo", "nivel_nominal"])
    A.to_csv(OUT / "conformal_por_split.csv", index=False, float_format="%.4f")
    # figura
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    a = A[A.metodo == "mapie_split_lac"]; mods = ["clay_lora", "prithvi_lora", "aef_logreg"]; cores = {"clay_lora": "#1b9e77", "prithvi_lora": "#d95f02", "aef_logreg": "#7570b3"}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    for j, sp in enumerate(["S1", "S4"]):
        for i, mo in enumerate(mods):
            for k, lv in enumerate(NIV):
                rr = a[(a.modelo == mo) & (a.split == sp) & (a.nivel_nominal == lv)]
                if rr.empty: continue
                rr = rr.iloc[0]; x = j * 4 + i + (k - 0.5) * 0.35
                ax[0].errorbar(x, rr.cobertura, yerr=[[rr.cobertura - rr.cobertura_ic95_lo], [rr.cobertura_ic95_hi - rr.cobertura]], fmt="o" if k == 0 else "s",
                               color=cores[mo], label=f"{NOME[mo]}" if (j == 0 and k == 0) else None)
                ax[1].bar(x, rr.tamanho_medio, width=0.33, color=cores[mo], alpha=0.5 if k == 0 else 0.9)
                ax[2].bar(x, rr.cobertura_queimado, width=0.33, color=cores[mo], alpha=0.5 if k == 0 else 0.9)
    for axx, t in zip(ax, ["Cobertura empírica (IC 95% bloco 50 km)", "Tamanho médio do conjunto", "Cobertura na classe queimado"]):
        axx.set_xticks([1, 5]); axx.set_xticklabels(["S1 (blocos)", "S4 (UF fora)"]); axx.set_title(t, fontsize=10)
    for axx in (ax[0], ax[2]):
        axx.axhline(0.90, ls="--", c="gray", lw=1); axx.axhline(0.95, ls=":", c="k", lw=1); axx.set_ylim(0.6, 1.01)
    ax[0].legend(fontsize=8, loc="lower left"); ax[1].set_ylim(0.7, 1.1); ax[1].axhline(1.0, c="k", lw=0.8)
    fig.suptitle("Fase 5 — conformal split (MAPIE, LAC), nominal 90% (círculo/claro) e 95% (quadrado/escuro) — PROVISÓRIO: prata de alto consenso, NÃO é ouro", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "cobertura_conformal.png", dpi=150)
    tr = sum(json.loads(f.read_text())["tempo_treino_s"] for f in RUNS.glob("*.json"))
    resumo = {"referencia": REF, "aviso": "PROVISORIO: prata de alto consenso, NAO e ouro. Cobertura medida contra rotulos prata.",
              "mapie_versao": mapie.__version__, "metodo": "SplitConformalClassifier(prefit=True, conformity_score='lac'), niveis 0.90 e 0.95",
              "calibracao": "20% do treino de cada fold, estratificado por rotulo, seed 20261215 + soma dos codigos de split+fold; modelo re-treinado nos 80% restantes",
              "hiperparametros": "iguais a Fase 4 (orcamento todos; LoRA r=8 alpha=16; emin 10 emax 40 min-steps 120 bs 16; threads 2)",
              "conferencia_mapie_vs_proprio_unidades_divergentes": mism, "runs": len(list(RUNS.glob("*.json"))), "tempo_treino_total_s": round(tr, 1),
              "tabela": json.loads(a[["modelo", "split", "nivel_nominal", "n_teste", "pos_teste", "cobertura", "cobertura_ic95_lo", "cobertura_ic95_hi", "cobertura_queimado",
                                      "tamanho_medio", "frac_incertos", "frac_vazios", "f1_pontual_media_folds"]].to_json(orient="records")),
              "avisos": ["S4 fora_CE tem so 3 positivos no teste: cobertura por classe queimado nesse fold e quase anedotica.",
                         "Garantia conformal e marginal e supoe permutabilidade calibracao/teste; em S4 (UF fora) a calibracao vem de outras UFs, entao a permutabilidade nao vale e a cobertura pode falhar.",
                         "Rotulos prata sao de alto consenso (casos 'faceis'); a cobertura contra o ouro deve ser menor."]}
    (OUT / "resumo.json").write_text(json.dumps(resumo, indent=1, ensure_ascii=False, default=float))
    pd.set_option("display.width", 250)
    print(A[["metodo", "modelo", "split", "nivel_nominal", "n_teste", "cobertura", "cobertura_ic95_lo", "cobertura_ic95_hi", "cobertura_queimado", "tamanho_medio", "frac_incertos", "frac_vazios", "f1_pontual_media_folds"]].round(3).to_string())
    print("divergencias mapie x proprio:", mism)


if __name__ == "__main__":
    main()
