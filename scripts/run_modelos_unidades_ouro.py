"""Predições dos modelos das Fases 3-4 nas 600 unidades da AMOSTRA OURO (independe da referência: ia ou ouro).

Treino: as 900 unidades prata de alto consenso com chip (todas; os chips prata não se sobrepõem aos chips ouro,
distância > 2,6 km). Mesmos hiperparâmetros das Fases 3-4 (LoRA r=8, alpha=16, backbone congelado; --emin 10 --emax 40
--min-steps 120 --bs 16 --threads 2; seeds 20261213 treino / 20261214 subamostra). Orçamentos opcionais (25..200, todos).
Modelos: dnbr_fixo_027, dnbr_limiar_tr (limiar de máx. F1 no treino prata), aef_logreg, unet_scratch,
prithvi_lora, terramind_lora, clay_lora.
Saída (NÃO versionada: contém predições sobre as unidades ouro, equivalentes a pré-rótulos — não mostrar a um intérprete):
  data/interim/predicoes_ouro/<modelo>__b<orc>.json  (retomável; um processo por modelo via scripts/referencia_modelos_chain.sh)
Cache das unidades ouro: data/chips/ouro_cache.npz (X 20x64x64, dNBR do plot, AlphaEarth 64-d).
"""
import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import run_fase4_eficiencia as F4  # noqa: E402  (cache prata da Fase 4: X, A, y, C)
from bccgfm.paths import CHIPS, DATA, INTERIM  # noqa: E402

OUTP = INTERIM / "predicoes_ouro"; OUTP.mkdir(parents=True, exist_ok=True)
GC = CHIPS / "ouro_cache.npz"; SC = CHIPS / "prata_dnbr_plot.npy"
IB8A, IB12 = F4.B.index("B8A"), F4.B.index("B12")


def load_s2(uid, lg):
    import rasterio
    fr, val = [], []
    for tag in ("pre", "post"):
        with rasterio.open(CHIPS / "benchmark" / uid / f"s2_{tag}.tif") as s:
            a = s.read().astype("float32")
        off = float(lg[f"s2_{tag}"].get("boa_offset", 0)); fr.append((a[:10] - off) / 10000.0)
        val.append((a[10] > 0) & np.isin(a[10], [4, 5, 6, 7, 11]))
    return fr, val


def dnbr_plot(fr, val):
    nb = lambda r: (r[IB8A] - r[IB12]) / (r[IB8A] + r[IB12] + 1e-6)
    dn = nb(fr[0]) - nb(fr[1]); pv = val[0][127:130, 127:130] & val[1][127:130, 127:130]
    return float(dn[127:130, 127:130][pv].mean()) if pv.any() else np.nan


def build_caches():
    import rasterio
    from bccgfm.acquisition.alphaearth import dequantize
    if not SC.exists():
        d = []
        for uid in F4.C.unit_id:
            lg = json.loads((INTERIM / "chips_log" / f"{uid}.json").read_text()); d.append(dnbr_plot(*load_s2(uid, lg)))
        np.save(SC, np.array(d, "float32"))
    G = pd.read_csv(DATA / "reference" / "benchmark" / "sample_master.csv")
    have = GC.exists() and np.isfinite(np.load(GC)["A"]).all(axis=1).sum() == len(G)
    if have:
        return
    X, D, A = [], [], []
    for r in G.itertuples():
        lg = json.loads((INTERIM / "chips_log" / f"{r.unit_id}.json").read_text()); fr, val = load_s2(r.unit_id, lg)
        X.append(np.nan_to_num(np.clip(np.concatenate([f[:, 95:159, 95:159] for f in fr]), -0.1, 1.5)).astype("float32"))
        D.append(dnbr_plot(fr, val))
        f = CHIPS / "benchmark" / r.unit_id / f"aef_{int(r.year)}.tif"; a = np.full(64, np.nan)
        if f.exists():
            try:
                with rasterio.open(f) as s:
                    q = s.read(window=((127, 130), (127, 130)))
                qa = q.reshape(64, -1).astype("float32"); m = (qa != -128).all(axis=0)
                if m.any(): a = dequantize(qa[:, m]).mean(axis=1)
            except Exception:  # noqa: BLE001
                pass
        A.append(a)
    A = np.vstack(A).astype("float32")
    ef = INTERIM / "aef_ouro_gee.parquet"  # AlphaEarth via Earth Engine (idêntico à Source Cooperative: dif. máx. 8e-8 em 56 unidades)
    if ef.exists():
        E = pd.read_parquet(ef).set_index("unit_id").reindex(G.unit_id)[[f"A{i:02d}" for i in range(64)]].to_numpy("float32")
        miss = ~np.isfinite(A).all(axis=1); A[miss] = E[miss]
    np.savez(GC, X=np.stack(X), D=np.array(D, "float32"), A=A, ids=G.unit_id.to_numpy())
    print("cache ouro:", len(G), "AlphaEarth válido:", int(np.isfinite(A).all(axis=1).sum()), flush=True)


def best_thr(x, y):
    cand = np.round(np.arange(0.05, 0.60, 0.01), 2)
    f = [F4.f1_iou(y, (np.nan_to_num(x, nan=-9) >= t).astype(int))["f1"] for t in cand]
    return float(cand[int(np.nanargmax(np.nan_to_num(f, nan=-1)))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="dnbr,aef_logreg,unet_scratch,terramind_lora,clay_lora,prithvi_lora")
    ap.add_argument("--budgets", default="all"); ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--emin", type=int, default=10); ap.add_argument("--emax", type=int, default=40); ap.add_argument("--min-steps", type=int, default=120)
    ap.add_argument("--unet-emax", type=int, default=100)
    ap.add_argument("--lr-lora", type=float, default=5e-4); ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    build_caches()
    if args.cache_only:
        return
    Z = np.load(GC, allow_pickle=True); ids = Z["ids"].tolist(); ns = len(F4.y)
    tr_all = np.arange(ns); te = np.arange(ns, ns + len(ids))
    F4.X = np.concatenate([F4.X, Z["X"]]); F4.A = np.concatenate([F4.A, Z["A"]]); F4.y = np.concatenate([F4.y, np.zeros(len(ids), int)])
    for model in args.models.split(","):
        for b in [x if x == "all" else int(x) for x in args.budgets.split(",")]:
            f = OUTP / f"{model}__b{b}.json"
            if f.exists():
                continue
            tr = F4.subsample(tr_all, b, "OURO", "todos"); info = {}; t0 = time.time()
            if model == "dnbr":
                ds = np.load(SC); thr = best_thr(ds[tr], F4.y[tr]); p = Z["D"].astype(float)
                rec_extra = {"limiar_treino": thr, "limiar_fixo": 0.27, "score": "dNBR do plot (3x3, pixels válidos SCL)"}
                dt = time.time() - t0
            else:
                if model == "aef_logreg":
                    if not np.isfinite(Z["A"]).all(axis=1).all():
                        print("AlphaEarth ouro incompleto; pulei aef_logreg", flush=True); continue
                    p, dt, info = F4.aef_fit_predict(tr, te, args)
                elif model == "unet_scratch": p, dt, info = F4.unet_fit_predict(tr, te, args)
                else: p, dt, info = F4.gfm_fit_predict(model, tr, te, args)
                rec_extra = {}
            rec = dict(aviso="predicoes nas unidades ouro; NAO mostrar a interprete (equivale a pre-rotulo)", modelo=model, orcamento=str(b),
                       n_treino=int(len(tr)), pos_treino=int(F4.y[tr].sum()), treino="900 unidades prata de alto consenso com chip",
                       tempo_treino_s=dt, **info, **rec_extra, args=vars(args), unit_ids=ids, prob=np.round(np.asarray(p, float), 5).tolist())
            f.write_text(json.dumps(rec, default=float, ensure_ascii=False))
            gc.collect()
            try:
                import torch
                if torch.backends.mps.is_available(): torch.mps.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            print(f"{time.strftime('%H:%M:%S')} {model} b={b} n={len(tr)} t={dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
