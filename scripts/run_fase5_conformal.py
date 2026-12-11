"""Fase 5 (1/2) — probabilidades para calibração conformal split (MAPIE) de Clay LoRA, Prithvi LoRA e AlphaEarth logreg.

AVISO: referência = rótulos PRATA de alto consenso (PROVISÓRIA, NÃO é ouro). Mesmas 900 unidades, splits e
hiperparâmetros da Fase 4 (orçamento "todos"; LoRA r=8, alpha=16; --emin 10 --emax 40 --min-steps 120 --bs 16).

Diferença em relação à Fase 4: dentro de cada fold, o conjunto de treino do split é dividido em
  treino próprio (80%) e CALIBRAÇÃO (20%), estratificado por rótulo, seed 20261215 + soma dos códigos do nome split+fold.
O modelo é re-treinado só no treino próprio e produz probabilidades para calibração e teste (o teste é o mesmo da Fase 4).
Os checkpoints da Fase 4 não foram guardados e o treino dela usou 100% do treino, por isso o re-treino.
Cada execução grava eval/fase5_conformal/runs/<modelo>__<split>__<fold>.json (retomável: pula o que já existe).
A calibração e as métricas ficam em scripts/aggregate_fase5_conformal.py (MAPIE SplitConformalClassifier, prefit).
"""
import argparse, gc, json, sys, time, traceback
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import run_fase4_eficiencia as F4  # noqa: E402  (carrega o cache de chips da Fase 4)

SEED_CAL, FRAC_CAL = 20261215, 0.20
OUT = ROOT / "eval" / "fase5_conformal"; RUNS = OUT / "runs"; RUNS.mkdir(parents=True, exist_ok=True)


def split_cal(tr_idx, split, fold):
    rng = np.random.default_rng(SEED_CAL + sum(map(ord, split + fold)))
    cal = []
    for c in (0, 1):
        g = rng.permutation(tr_idx[F4.y[tr_idx] == c]); cal.append(g[:int(round(FRAC_CAL * len(g)))])
    cal = np.sort(np.concatenate(cal)); prop = np.setdiff1d(tr_idx, cal)
    return prop, cal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="aef_logreg,clay_lora,prithvi_lora"); ap.add_argument("--splits", default="S1,S4")
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--emin", type=int, default=10); ap.add_argument("--emax", type=int, default=40); ap.add_argument("--min-steps", type=int, default=120)
    ap.add_argument("--unet-emax", type=int, default=100)
    ap.add_argument("--lr-lora", type=float, default=5e-4); ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    C, y = F4.C, F4.y
    for model in args.models.split(","):
        for split, fold, trm, tem in F4.tasks(args.splits.split(","), [0, 1, 2, 3, 4]):
            f = RUNS / f"{model}__{split}__{fold}.json"
            if f.exists():
                continue
            trm = trm & ~tem; tr_idx = np.where(trm)[0]; te_idx = np.where(tem)[0]
            prop, cal = split_cal(tr_idx, split, fold)
            ev = np.concatenate([cal, te_idx])
            try:
                if model == "aef_logreg": p, dt, info = F4.aef_fit_predict(prop, ev, args)
                else: p, dt, info = F4.gfm_fit_predict(model, prop, ev, args)
            except Exception:
                traceback.print_exc(); raise
            pc, pt = p[:len(cal)], p[len(cal):]
            rec = dict(referencia="prata_PROVISORIO", aviso="prata de alto consenso, NAO e ouro", modelo=model, split=split, fold=fold,
                       orcamento="all", frac_calibracao=FRAC_CAL, seed_calibracao=SEED_CAL, seed_treino=F4.SEED,
                       n_treino_proprio=int(len(prop)), pos_treino_proprio=int(y[prop].sum()),
                       n_cal=int(len(cal)), pos_cal=int(y[cal].sum()), n_teste=int(len(te_idx)), pos_teste=int(y[te_idx].sum()),
                       tempo_treino_s=dt, **info, args=vars(args),
                       unit_ids_cal=C.unit_id.to_numpy()[cal].tolist(), y_cal=y[cal].astype(int).tolist(), prob_cal=np.round(pc, 5).tolist(),
                       unit_ids_teste=C.unit_id.to_numpy()[te_idx].tolist(), y_teste=y[te_idx].astype(int).tolist(),
                       bloco_teste=C.block.to_numpy()[te_idx].tolist(), prob_teste=np.round(pt, 5).tolist())
            f.write_text(json.dumps(rec, default=float, ensure_ascii=False))
            del p; gc.collect()
            import torch
            if torch.backends.mps.is_available(): torch.mps.empty_cache()
            f1 = F4.f1_iou(y[te_idx], (pt >= 0.5).astype(int))["f1"]
            print(f"{time.strftime('%H:%M:%S')} {model} {split} {fold} ntr={len(prop)} ncal={len(cal)} F1@0.5={f1:.3f} t={dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
