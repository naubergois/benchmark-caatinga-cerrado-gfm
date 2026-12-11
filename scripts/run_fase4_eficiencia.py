"""Fase 4 — curvas de eficiência de rótulo: GFMs com LoRA (backbone congelado) vs AlphaEarth logreg vs U-Net do zero.

AVISO: avaliação contra rótulos PRATA de alto consenso (PROVISÓRIA), NÃO contra a amostra OURO (que aguarda a
interpretação cega do Nauber). Mesmos conjuntos de teste da Fase 3 (900 unidades prata com chip, seed 20261212).

Modelos (entrada bitemporal S2 L2A pré/pós, recorte 64x64 centrado no plot):
  prithvi_lora    Prithvi-EO-2.0-300M (terratorch_prithvi_eo_v2_300), num_frames=2 nativo; bandas B02,B03,B04,B8A,B11,B12;
                  normalização oficial HLS BurnScars (reflectância 0-1)
  terramind_lora  TerraMind-1.0-base (S2L2A, 10 bandas), siamês pré/pós (pesos compartilhados); padronização z do treino
  clay_lora       Clay v1 base (Clay-legacy, timm_clay_v1_base; v1.5 não existe no terratorch instalado), 10 bandas
                  com comprimentos de onda, siamês pré/pós; padronização z do treino
  Para os 3: backbone CONGELADO + LoRA (peft) r=8, alpha=16, dropout 0,05 nas camadas lineares de atenção;
  cabeça leve: tokens da última camada -> [centro_pós, centro_pós−centro_pré, média_pós−média_pré] -> LayerNorm -> Linear.
  "centro" = média dos tokens 2x2 centrais (invariante a flips/rot90). BCE com pos_weight = neg/pos.
  aef_logreg      AlphaEarth 64-d + regressão logística balanceada (igual à Fase 3)
  unet_scratch    U-Net ResNet34 do zero, 20 bandas (igual à Fase 3)
Orçamentos: 25, 50, 100, 200 e todos; subamostra estratificada queimada/não queimada, aninhada, seed 20261214,
mínimo de 5 positivos. Épocas: min(EMAX, max(EMIN, ceil(MIN_STEPS/passos_por_época))) — orçamentos pequenos têm mais épocas.
IC 95%: bootstrap por bloco de 50 km (src/bccgfm/eval/metrics.py, 1000 réplicas).
Cada execução grava eval/fase4_eficiencia_rotulos/runs/<modelo>__<split>__<fold>__b<orc>.json (retomável).
"""
import argparse, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from bccgfm.eval.metrics import bootstrap_ci, f1_iou  # noqa: E402
from bccgfm.paths import CHIPS, DATA, INTERIM  # noqa: E402

SEED_SUB, SEED = 20261214, 20261213
OUT = Path(os.environ.get("BCC_OUT4", ROOT / "eval" / "fase4_eficiencia_rotulos")); RUNS = OUT / "runs"; RUNS.mkdir(parents=True, exist_ok=True)
CACHE = CHIPS / "fase4_cache.npz"; SP = DATA / "benchmark" / "splits"
B = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
PRI_IDX = [B.index(b) for b in ["B02", "B03", "B04", "B8A", "B11", "B12"]]
PRI_MU = np.array([0.0333497, 0.0570119, 0.0588975, 0.2323245, 0.1972855, 0.1194491], "float32")
PRI_SD = np.array([0.0226914, 0.0268076, 0.0400411, 0.0779173, 0.0870874, 0.0724198], "float32")


def build_cache():
    import rasterio
    from bccgfm.acquisition.alphaearth import dequantize
    M = pd.read_parquet(SP / "manifest_unidades.parquet")
    logs = {p.stem: json.loads(p.read_text()) for p in (INTERIM / "chips_log").glob("S*.json")}
    ok = [k for k, v in logs.items() if v.get("status") == "ok"]
    C = M[(M.papel == "prata") & M.unit_id.isin(ok) & (M.rotulo_prata >= 0)].copy().reset_index(drop=True)
    X, A = [], []
    for r in C.itertuples():
        d = CHIPS / "benchmark" / r.unit_id; lg = logs[r.unit_id]; fr = []
        for tag in ("pre", "post"):
            with rasterio.open(d / f"s2_{tag}.tif") as s:
                a = s.read().astype("float32")
            off = float(lg[f"s2_{tag}"].get("boa_offset", 0)); fr.append((a[:10, 95:159, 95:159] - off) / 10000.0)
        X.append(np.nan_to_num(np.clip(np.concatenate(fr), -0.1, 1.5)).astype("float32"))
        with rasterio.open(d / f"aef_{int(r.year)}.tif") as s:
            q = s.read(window=((127, 130), (127, 130)))
        qa = q.reshape(64, -1).astype("float32"); m = (qa != -128).all(axis=0)
        A.append(dequantize(qa[:, m]).mean(axis=1) if m.any() else np.full(64, np.nan))
    np.savez(CACHE, X=np.stack(X), A=np.vstack(A).astype("float32"), y=C.rotulo_prata.astype(int).to_numpy())
    C.to_parquet(CACHE.with_suffix(".parquet"))


if not CACHE.exists():
    build_cache()
Z = np.load(CACHE); X, A, y = Z["X"], Z["A"], Z["y"]; C = pd.read_parquet(CACHE.with_suffix(".parquet"))
S1 = pd.read_csv(SP / "S1_espacial_blocos.csv.gz"); S3 = pd.read_csv(SP / "S3_inter_bioma.csv.gz"); S4 = pd.read_csv(SP / "S4_leave_one_state_out.csv.gz")


def tasks(splits, s1_folds):
    if "S1" in splits:
        for k in s1_folds:
            r = S1.set_index("unit_id")[f"fold{k}"]
            yield "S1", f"fold{k}", C.unit_id.map(r).eq("treino").to_numpy(), (C.S1_fold == k).to_numpy()
    if "S4" in splits:
        for uf in ("MA", "PI", "CE"):
            r = S4.set_index("unit_id")[f"fora_{uf}"]
            yield "S4", f"fora_{uf}", C.unit_id.map(r).eq("treino").to_numpy(), (C.state == uf).to_numpy()
    if "S3" in splits:
        for src, dst in (("Cerrado", "Caatinga"), ("Caatinga", "Cerrado")):
            r = S3.set_index("unit_id")[f"{src}_para_{dst}"]
            yield "S3", f"{src}_para_{dst}", C.unit_id.map(r).eq("treino").to_numpy(), (C.biome == dst).to_numpy()


def subsample(tr_idx, budget, split, fold):
    """Subamostra aninhada e estratificada (mesma permutação para todos os orçamentos e modelos)."""
    if budget == "all" or budget >= len(tr_idx):
        return tr_idx
    rng = np.random.default_rng(SEED_SUB + sum(map(ord, split + fold)))
    pos = rng.permutation(tr_idx[y[tr_idx] == 1]); neg = rng.permutation(tr_idx[y[tr_idx] == 0])
    npos = min(len(pos), max(5, round(budget * len(pos) / len(tr_idx)))); nneg = budget - npos
    return np.sort(np.concatenate([pos[:npos], neg[:nneg]]))


def n_epochs(n, bs, emin, emax, min_steps):
    return int(min(emax, max(emin, math.ceil(min_steps / math.ceil(n / bs)))))


# ---------------- modelos
def make_gfm(name):
    import torch
    from terratorch.registry import BACKBONE_REGISTRY as R
    if name == "prithvi_lora":
        bb = R.build("terratorch_prithvi_eo_v2_300", pretrained=True, bands=["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"], num_frames=2)
        D, grid, cls, joint = 1024, 4, 1, True
    elif name == "terramind_lora":
        bb = R.build("terratorch_terramind_v1_base", pretrained=True, modalities=["S2L2A"],
                     bands={"S2L2A": ["BLUE", "GREEN", "RED", "RED_EDGE_1", "RED_EDGE_2", "RED_EDGE_3", "NIR_BROAD", "NIR_NARROW", "SWIR_1", "SWIR_2"]})
        D, grid, cls, joint = 768, 4, 0, False
    elif name == "clay_lora":
        bb = R.build("timm_clay_v1_base", pretrained=True, img_size=64,
                     bands=["blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "swir16", "swir22"])
        D, grid, cls, joint = 768, 8, 1, False
    else:
        raise ValueError(name)
    return bb, D, grid, cls, joint


def lora_wrap(bb, r=8):
    import torch
    from peft import LoraConfig, inject_adapter_in_model
    names = [n for n, m in bb.named_modules() if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in ("qkv", "proj", "to_qkv", "to_out")
             and "patch_embed" not in n and not n.startswith(("decoder", "encoder_embeddings"))]
    if not names:
        names = [n for n, m in bb.named_modules() if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in ("fc1", "fc2")]
    for p in bb.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=names)
    bb = inject_adapter_in_model(cfg, bb)
    for n, p in bb.named_parameters():
        p.requires_grad_("lora_" in n)
    return bb, len(names)


class GFMNet:
    pass


def gfm_fit_predict(name, tr, te, args):
    import torch, torch.nn as nn
    torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(args.threads)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    bb, D, grid, cls, joint = make_gfm(name); bb, n_lora_mod = lora_wrap(bb, args.rank)
    bb = bb.to(dev)
    head = nn.Sequential(nn.LayerNorm(3 * D), nn.Dropout(0.1), nn.Linear(3 * D, 1)).to(dev)
    if name == "prithvi_lora":
        Xs = X[:, PRI_IDX + [10 + i for i in PRI_IDX]]
        mu = np.tile(PRI_MU, 2)[None, :, None, None]; sd = np.tile(PRI_SD, 2)[None, :, None, None]
    else:
        Xs = X; mu = X[tr].mean(axis=(0, 2, 3), keepdims=True); sd = X[tr].std(axis=(0, 2, 3), keepdims=True) + 1e-6
        mu = (mu[:, :10] + mu[:, 10:]) / 2; sd = (sd[:, :10] + sd[:, 10:]) / 2; mu = np.concatenate([mu, mu], 1); sd = np.concatenate([sd, sd], 1)
    Xs = torch.from_numpy(((Xs - mu) / sd).astype("float32")); nb = Xs.shape[1] // 2
    c0, c1 = grid // 2 - 1, grid // 2 + 1

    def feats(xb):
        if joint:  # Prithvi: (B, C, T, H, W)
            t = bb(torch.stack([xb[:, :nb], xb[:, nb:]], 2))[-1][:, cls:]
            t = t.reshape(len(xb), 2, grid, grid, -1); tp, tq = t[:, 0], t[:, 1]
        else:
            def one(x):
                o = bb({"S2L2A": x}) if name == "terramind_lora" else bb(x)
                return o[-1][:, cls:].reshape(len(x), grid, grid, -1)
            tt = one(torch.cat([xb[:, :nb], xb[:, nb:]], 0)); tp, tq = tt[:len(xb)], tt[len(xb):]
        cp = tp[:, c0:c1, c0:c1].mean((1, 2)); cq = tq[:, c0:c1, c0:c1].mean((1, 2))
        return torch.cat([cq, cq - cp, tq.mean((1, 2)) - tp.mean((1, 2))], 1)

    ytr = torch.from_numpy(y[tr]).float(); n = len(tr); BS = args.bs
    pw = torch.tensor([(n - ytr.sum()) / max(ytr.sum(), 1)], device=dev)
    lora_p = [p for p in bb.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora_p, "lr": args.lr_lora}, {"params": head.parameters(), "lr": args.lr_head}], weight_decay=1e-4)
    EP = n_epochs(n, BS, args.emin, args.emax, args.min_steps); t0 = time.time()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP * math.ceil(n / BS))
    Xtr = Xs[tr]
    for ep in range(EP):
        bb.train(); head.train(); perm = torch.randperm(n)
        for i in range(0, n, BS):
            b = perm[i:i + BS]; xb = Xtr[b]
            if np.random.rand() < 0.5: xb = xb.flip(-1)
            if np.random.rand() < 0.5: xb = xb.flip(-2)
            xb = torch.rot90(xb, np.random.randint(4), (-2, -1)).to(dev)
            loss = nn.functional.binary_cross_entropy_with_logits(head(feats(xb)).squeeze(1), ytr[b].to(dev), pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    t_train = time.time() - t0; bb.eval(); head.eval(); P = []
    with torch.no_grad():
        Xte = Xs[te]
        for i in range(0, len(Xte), 32):
            P.append(torch.sigmoid(head(feats(Xte[i:i + 32].to(dev))).squeeze(1)).cpu().numpy())
    ntrain = sum(p.numel() for p in lora_p) + sum(p.numel() for p in head.parameters())
    info = dict(epocas=EP, batch=BS, params_treinaveis_M=ntrain / 1e6, params_total_M=(sum(p.numel() for p in bb.parameters()) + sum(p.numel() for p in head.parameters())) / 1e6,
                lora_modulos=n_lora_mod, lora_r=args.rank, tempo_inferencia_s=time.time() - t0 - t_train)
    del bb, head, opt
    if dev == "mps":
        torch.mps.empty_cache()
    return np.concatenate(P), t_train, info


def unet_fit_predict(tr, te, args):
    import segmentation_models_pytorch as smp, torch
    torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(args.threads)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = smp.Unet("resnet34", encoder_weights=None, in_channels=20, classes=1).to(dev)
    Xtr = torch.from_numpy(X[tr]); ytr = torch.from_numpy(y[tr]).float()
    mu = Xtr.mean(dim=(0, 2, 3), keepdim=True); sd = Xtr.std(dim=(0, 2, 3), keepdim=True) + 1e-6
    pw = torch.tensor([(len(ytr) - ytr.sum()) / max(ytr.sum(), 1)], device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    mask = torch.zeros(1, 1, 64, 64); mask[..., 32:35, 32:35] = 1
    BS = 32; EP = n_epochs(len(tr), BS, 25, args.unet_emax, args.min_steps); t0 = time.time()
    for ep in range(EP):
        net.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]; xb = (Xtr[b] - mu) / sd; mb = mask.expand(len(b), 1, 64, 64).clone()
            if np.random.rand() < 0.5: xb, mb = xb.flip(-1), mb.flip(-1)
            if np.random.rand() < 0.5: xb, mb = xb.flip(-2), mb.flip(-2)
            k = np.random.randint(4); xb, mb = torch.rot90(xb, k, (-2, -1)), torch.rot90(mb, k, (-2, -1))
            xb, mb = xb.to(dev), mb.to(dev)
            lp = (net(xb) * mb).sum(dim=(1, 2, 3)) / mb.sum(dim=(1, 2, 3))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lp, ytr[b].to(dev), pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
    t_train = time.time() - t0; net.eval(); P = []
    with torch.no_grad():
        Xte = torch.from_numpy(X[te])
        for i in range(0, len(Xte), 64):
            P.append(torch.sigmoid(net(((Xte[i:i + 64] - mu) / sd).to(dev))[..., 32:35, 32:35].mean(dim=(1, 2, 3))).cpu().numpy())
    return np.concatenate(P), t_train, dict(epocas=EP, batch=BS, params_treinaveis_M=sum(p.numel() for p in net.parameters()) / 1e6)


def aef_fit_predict(tr, te, args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    fa = np.isfinite(A).all(axis=1); trf = tr[fa[tr]]; t0 = time.time()
    sc = StandardScaler().fit(A[trf])
    lr = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED).fit(sc.transform(A[trf]), y[trf])
    p = np.zeros(len(te)); m = fa[te]; p[m] = lr.predict_proba(sc.transform(A[te][m]))[:, 1]
    return p, time.time() - t0, dict(sem_aef_no_teste=int((~m).sum()))


def metrics(yt, yp, blocks):
    m = f1_iou(yt, yp); tp, fp, fn, tn = m["tp"], m["fp"], m["fn"], m["tn"]
    rec = tp / (tp + fn) if tp + fn else np.nan; spec = tn / (tn + fp) if tn + fp else np.nan; n = tp + fp + fn + tn
    po = (tp + tn) / n; pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    ci = bootstrap_ci(yt, yp, groups=blocks, n=1000, seed=SEED)
    return dict(f1=m["f1"], iou=m["iou"], precisao=tp / (tp + fp) if tp + fp else np.nan, recall=rec,
                acc_bal=(rec + spec) / 2 if np.isfinite(rec) and np.isfinite(spec) else np.nan,
                kappa=(po - pe) / (1 - pe) if pe < 1 else np.nan, tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                f1_ic95_lo=ci["f1"][0], f1_ic95_hi=ci["f1"][1], iou_ic95_lo=ci["iou"][0], iou_ic95_hi=ci["iou"][1],
                omissao_ic95=list(ci["omission"]), comissao_ic95=list(ci["commission"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="aef_logreg,unet_scratch,prithvi_lora,terramind_lora,clay_lora")
    ap.add_argument("--splits", default="S1,S4"); ap.add_argument("--s1-folds", default="0,1,2,3,4")
    ap.add_argument("--budgets", default="25,50,100,200,all")
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--emin", type=int, default=6); ap.add_argument("--emax", type=int, default=40); ap.add_argument("--min-steps", type=int, default=120)
    ap.add_argument("--unet-emax", type=int, default=100)
    ap.add_argument("--lr-lora", type=float, default=5e-4); ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    budgets = [b if b == "all" else int(b) for b in args.budgets.split(",")]
    s1f = [int(k) for k in args.s1_folds.split(",")]
    erros = json.loads((OUT / "erros_carga.json").read_text()) if (OUT / "erros_carga.json").exists() else {}
    for model in args.models.split(","):
        for split, fold, trm, tem in tasks(args.splits.split(","), s1f):
            trm = trm & ~tem; tr_idx = np.where(trm)[0]; te_idx = np.where(tem)[0]
            for b in budgets:
                f = RUNS / f"{model}__{split}__{fold}__b{b}.json"
                if f.exists() or model in erros:
                    continue
                tr = subsample(tr_idx, b, split, fold)
                if args.dry:
                    print(model, split, fold, b, len(tr), int(y[tr].sum()), len(te_idx)); continue
                try:
                    if model == "aef_logreg": p, dt, info = aef_fit_predict(tr, te_idx, args)
                    elif model == "unet_scratch": p, dt, info = unet_fit_predict(tr, te_idx, args)
                    else: p, dt, info = gfm_fit_predict(model, tr, te_idx, args)
                except Exception as e:
                    traceback.print_exc()
                    if model.endswith("_lora") and not list(RUNS.glob(f"{model}__*")):
                        erros[model] = f"{type(e).__name__}: {e}"[:1000]
                        (OUT / "erros_carga.json").write_text(json.dumps(erros, indent=1, ensure_ascii=False)); break
                    raise
                yt = y[te_idx]; yp = (p >= 0.5).astype(int)
                rec = dict(referencia="PRATA_ALTO_CONSENSO_PROVISORIA_nao_e_ouro", modelo=model, split=split, fold=fold,
                           orcamento=str(b), n_treino=int(len(tr)), pos_treino=int(y[tr].sum()), n_teste=int(len(te_idx)),
                           pos_teste=int(yt.sum()), tempo_treino_s=dt, seed=SEED, seed_subamostra=SEED_SUB,
                           **metrics(yt, yp, C.block.to_numpy()[te_idx]), **info, args=vars(args),
                           unit_ids_treino=C.unit_id.to_numpy()[tr].tolist(), prob_teste=np.round(p, 4).tolist())
                f.write_text(json.dumps(rec, default=float, ensure_ascii=False))
                del p; import gc, torch; gc.collect()
                if torch.backends.mps.is_available(): torch.mps.empty_cache()
                print(f"{time.strftime('%H:%M:%S')} {model} {split} {fold} b={b} n={len(tr)} F1={rec['f1']:.3f} t={dt:.0f}s ep={info.get('epocas')}", flush=True)


if __name__ == "__main__":
    main()
