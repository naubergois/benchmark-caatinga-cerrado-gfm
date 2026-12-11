"""Fase 3 — baselines do protocolo nos splits S1-S4, avaliadas PROVISORIAMENTE contra rótulos PRATA de alto consenso.

AVISO: a referência do protocolo é a amostra OURO (PROTOCOLO §4-§5). Enquanto a interpretação ouro não existe,
este script treina e avalia em PRATA de alto consenso, respeitando a geometria de cada split (blocos/anos/biomas/UFs).
Esses números NÃO são resultados do benchmark: são um teste do pipeline. O rótulo prata é circular para o dNBR,
porque o consenso exige v_dnbr (EE, dNBR >= 0,20) concordante; ver o LEIA-ME.

Baselines:
  dnbr_fixo_027   dNBR do plot (chip S2 PC, média 3x3) >= 0,27 (Key & Benson; queima moderada)
  dnbr_limiar_tr  dNBR do plot com limiar escolhido no treino (máx. F1)
  aef_logreg      AlphaEarth 64-d do ano (média do plot 3x3, dequantizada) + regressão logística balanceada
  unet_scratch    U-Net (encoder ResNet34, sem pesos pré-treinados) bitemporal (pré+pós, 20 bandas), recorte 64x64,
                  perda BCE só nos 3x3 pixels do plot (rótulo da unidade), pos_weight balanceado; 1 semente
Teste em cada split = prata de consenso COM chip no domínio de teste do split (S1: fold k; S2: 2023-2025;
S3: bioma de destino; S4: UF deixada de fora). Treino = prata marcada "treino" no manifesto do split (com chip).
IC 95%: bootstrap por bloco de 50 km (1000 réplicas).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bccgfm.acquisition.alphaearth import dequantize  # noqa: E402
from bccgfm.paths import CHIPS, DATA, INTERIM  # noqa: E402

SEED = 20261213
OUT = Path(__import__("os").environ.get("BCC_OUT", ROOT / "eval" / "fase3_baselines")); OUT.mkdir(parents=True, exist_ok=True)
SP = DATA / "benchmark" / "splits"
M = pd.read_parquet(SP / "manifest_unidades.parquet")
S1 = pd.read_csv(SP / "S1_espacial_blocos.csv.gz"); S2 = pd.read_csv(SP / "S2_temporal.csv.gz")
S3 = pd.read_csv(SP / "S3_inter_bioma.csv.gz"); S4 = pd.read_csv(SP / "S4_leave_one_state_out.csv.gz")
B = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
IB8A, IB12 = B.index("B8A"), B.index("B12")


def load_unit(uid, year):
    d = CHIPS / "benchmark" / uid
    lg = json.loads((INTERIM / "chips_log" / f"{uid}.json").read_text())
    arrs = []
    for tag in ("pre", "post"):
        with rasterio.open(d / f"s2_{tag}.tif") as s:
            a = s.read().astype("float32")
        off = float(lg[f"s2_{tag}"].get("boa_offset", 0))
        refl = (a[:10] - off) / 10000.0
        valid = (a[10] > 0) & np.isin(a[10], [4, 5, 6, 7, 11])
        arrs.append((refl, valid))
    with rasterio.open(d / f"aef_{int(year)}.tif") as s:
        q = s.read(window=((127, 130), (127, 130)))
    return arrs, q


def nbr(r):
    return (r[IB8A] - r[IB12]) / (r[IB8A] + r[IB12] + 1e-6)


# ---------- unidades com chip
logs = {p.stem: json.loads(p.read_text()) for p in (INTERIM / "chips_log").glob("S*.json")}
ok_ids = [k for k, v in logs.items() if v.get("status") == "ok"]
C = M[(M.papel == "prata") & M.unit_id.isin(ok_ids) & (M.rotulo_prata >= 0)].copy().reset_index(drop=True)
X_img, dnbr_plot, aef = [], [], []
for r in C.itertuples():
    (pre, vpre), (post, vpost), = [x for x in load_unit(r.unit_id, r.year)[0]]
    q = load_unit(r.unit_id, r.year)[1]
    dn = nbr(pre) - nbr(post)
    pv = vpre[127:130, 127:130] & vpost[127:130, 127:130]
    dnbr_plot.append(float(dn[127:130, 127:130][pv].mean()) if pv.any() else np.nan)
    qa = q.reshape(64, -1).astype("float32"); m = (qa != -128).all(axis=0)
    aef.append(dequantize(qa[:, m]).mean(axis=1) if m.any() else np.full(64, np.nan))
    crop = np.concatenate([pre[:, 95:159, 95:159], post[:, 95:159, 95:159]])
    crop = np.nan_to_num(np.clip(crop, -0.1, 1.5))
    X_img.append(crop.astype("float32"))
C["dnbr_plot"] = dnbr_plot
A = np.vstack(aef); X_img = np.stack(X_img); y = C.rotulo_prata.astype(int).to_numpy()
print("unidades prata de consenso com chip:", len(C), "queimadas:", int(y.sum()), flush=True)


def tasks():
    for k in range(5):
        r = S1.set_index("unit_id")[f"fold{k}"]
        tr = C.unit_id.map(r).eq("treino").to_numpy(); te = (C.S1_fold == k).to_numpy()
        yield "S1", f"fold{k}", tr, te, None
    r = S2.set_index("unit_id").papel_split
    yield "S2", "2019-2022_para_2023-2025", C.unit_id.map(r).eq("treino").to_numpy(), (C.year >= 2023).to_numpy(), C.unit_id.map(r).eq("validacao").to_numpy()
    for src, dst in (("Cerrado", "Caatinga"), ("Caatinga", "Cerrado")):
        r = S3.set_index("unit_id")[f"{src}_para_{dst}"]
        yield "S3", f"{src}_para_{dst}", C.unit_id.map(r).eq("treino").to_numpy(), (C.biome == dst).to_numpy(), None
    for uf in ("MA", "PI", "CE"):
        r = S4.set_index("unit_id")[f"fora_{uf}"]
        yield "S4", f"fora_{uf}", C.unit_id.map(r).eq("treino").to_numpy(), (C.state == uf).to_numpy(), None


def metr(yt, yp):
    tp = int(((yt == 1) & (yp == 1)).sum()); fp = int(((yt == 0) & (yp == 1)).sum()); fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum()); n = tp + fp + fn + tn
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    rec = tp / (tp + fn) if (tp + fn) else np.nan; spec = tn / (tn + fp) if (tn + fp) else np.nan
    po = (tp + tn) / n if n else np.nan
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2 if n else np.nan
    kap = (po - pe) / (1 - pe) if n and pe < 1 else np.nan
    return dict(f1=f1, iou=tp / (tp + fp + fn) if (tp + fp + fn) else np.nan,
                precisao=tp / (tp + fp) if (tp + fp) else np.nan, recall=rec,
                acc_bal=(rec + spec) / 2 if np.isfinite(rec) and np.isfinite(spec) else np.nan,
                kappa=kap, oa=po, tp=tp, fp=fp, fn=fn, tn=tn)


CI_KEYS = ["f1", "iou", "precisao", "recall", "acc_bal", "kappa"]


def boot(yt, yp, blocks, n=1000):
    rng = np.random.default_rng(SEED); ub = np.unique(blocks); ix = {b: np.where(blocks == b)[0] for b in ub}; v = []
    for _ in range(n):
        p = np.concatenate([ix[b] for b in rng.choice(ub, len(ub))])
        m = metr(yt[p], yp[p]); v.append([m[k] for k in CI_KEYS])
    v = np.array(v, float); out = {}
    for i, k in enumerate(CI_KEYS):
        col = v[:, i]; col = col[np.isfinite(col)]
        out[f"{k}_ic95_lo"] = float(np.percentile(col, 2.5)) if len(col) else np.nan
        out[f"{k}_ic95_hi"] = float(np.percentile(col, 97.5)) if len(col) else np.nan
    out["n_blocos_teste"] = int(len(ub))
    return out


def best_thr(x, yt):
    cand = np.round(np.arange(0.05, 0.60, 0.01), 2); fs = []
    for t in cand:
        fs.append(metr(yt, (x >= t).astype(int))["f1"])
    fs = np.nan_to_num(np.array(fs, float), nan=-1)
    return float(cand[int(np.argmax(fs))])


def unet_fit_predict(tr, te, va):
    import segmentation_models_pytorch as smp
    import torch
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = smp.Unet("resnet34", encoder_weights=None, in_channels=20, classes=1).to(dev)
    Xtr = torch.from_numpy(X_img[tr]); ytr = torch.from_numpy(y[tr]).float()
    mu = Xtr.mean(dim=(0, 2, 3), keepdim=True); sd = Xtr.std(dim=(0, 2, 3), keepdim=True) + 1e-6
    pw = torch.tensor([(len(ytr) - ytr.sum()) / max(ytr.sum(), 1)], device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    mask = torch.zeros(1, 1, 64, 64); mask[..., 32:35, 32:35] = 1
    EP, BS = int(__import__("os").environ.get("BCC_EP", 25)), 32; t0 = time.time()
    for ep in range(EP):
        net.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]; xb = (Xtr[b] - mu) / sd; mb = mask.expand(len(b), 1, 64, 64).clone()
            if np.random.rand() < 0.5: xb, mb = xb.flip(-1), mb.flip(-1)
            if np.random.rand() < 0.5: xb, mb = xb.flip(-2), mb.flip(-2)
            k = np.random.randint(4); xb, mb = torch.rot90(xb, k, (-2, -1)), torch.rot90(mb, k, (-2, -1))
            xb, mb = xb.to(dev), mb.to(dev)
            logit = net(xb)
            lp = (logit * mb).sum(dim=(1, 2, 3)) / mb.sum(dim=(1, 2, 3))  # logit médio do plot
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lp, ytr[b].to(dev), pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); P = []
    with torch.no_grad():
        Xte = torch.from_numpy(X_img[te])
        for i in range(0, len(Xte), 64):
            lg = net(((Xte[i:i + 64] - mu) / sd).to(dev))[..., 32:35, 32:35].mean(dim=(1, 2, 3))
            P.append(torch.sigmoid(lg).cpu().numpy())
    params = sum(p.numel() for p in net.parameters()) / 1e6
    return (np.concatenate(P) if P else np.array([])), time.time() - t0, params


rows = []; cost = {"unet_tempo_treino_s": 0.0, "aef_logreg_tempo_treino_s": 0.0}; T_INI = time.time()
for split, fold, tr, te, va in tasks():
    tr = tr & ~te
    yt = y[te]; blocks = C.block.to_numpy()[te]
    base = dict(split=split, fold=fold, n_treino=int(tr.sum()), pos_treino=int(y[tr].sum()), n_teste=int(te.sum()),
                pos_teste=int(yt.sum()))
    preds = {}; tempos = {}
    dn_te = C.dnbr_plot.to_numpy()[te]; dn_tr = C.dnbr_plot.to_numpy()[tr]
    preds["dnbr_fixo_027"] = (np.nan_to_num(dn_te, nan=-9) >= 0.27).astype(int)
    thr = best_thr(np.nan_to_num(dn_tr, nan=-9), y[tr]) if tr.sum() else 0.27
    preds["dnbr_limiar_tr"] = (np.nan_to_num(dn_te, nan=-9) >= thr).astype(int)
    fa = np.isfinite(A).all(axis=1)
    if tr.sum() and len(set(y[tr & fa])) > 1:
        t_lr = time.time()
        sc = StandardScaler().fit(A[tr & fa])
        lr = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0, random_state=SEED).fit(sc.transform(A[tr & fa]), y[tr & fa])
        pa = np.zeros(te.sum(), int); m = fa[te]
        pa[m] = (lr.predict_proba(sc.transform(A[te][m]))[:, 1] >= 0.5).astype(int)
        preds["aef_logreg"] = pa; tempos["aef_logreg"] = time.time() - t_lr
        cost["aef_logreg_tempo_treino_s"] += tempos["aef_logreg"]
    if tr.sum() and y[tr].sum() > 0 and te.sum():
        p, dt, params = unet_fit_predict(tr, te, va); cost["unet_tempo_treino_s"] += dt; cost["unet_params_M"] = params
        tempos["unet_scratch"] = dt
        preds["unet_scratch"] = (p >= 0.5).astype(int)
    for name, yp in preds.items():
        if te.sum() == 0:
            continue
        mm = metr(yt, yp)
        ci = boot(yt, yp, blocks)
        rows.append({**base, "baseline": name, "limiar": thr if name == "dnbr_limiar_tr" else None, **mm, **ci,
                     "tempo_treino_s": round(tempos.get(name, 0.0), 2),
                     "aviso_poucos_positivos": bool(yt.sum() < 10)})
    print(split, fold, base, flush=True)

R = pd.DataFrame(rows)
R.insert(0, "referencia", "PRATA_ALTO_CONSENSO_PROVISORIA_nao_e_ouro")
R.to_csv(OUT / "metricas_por_split.csv", index=False)
# circularidade: dNBR do EE (fonte do voto) contra o próprio rótulo prata, em todo o consenso
allc = M[(M.papel == "prata") & (M.rotulo_prata >= 0)]
pr = pd.read_parquet(DATA / "reference" / "benchmark" / "prerotulos_prata.parquet")[["unit_id", "dnbr"]]
allc = allc.merge(pr, on="unit_id")
circ = metr(allc.rotulo_prata.astype(int).to_numpy(), (allc.dnbr >= 0.20).astype(int).to_numpy())
summ = {"referencia": "PRATA de alto consenso (provisória); NÃO é a amostra ouro", "seed": SEED,
        "unidades_com_chip_consenso": int(len(C)), "queimadas": int(y.sum()),
        "dnbr_ee_020_vs_prata_todo_consenso (circular)": circ, **cost,
        "tempo_total_s": time.time() - T_INI,
        "config": {"unet": {"arquitetura": "smp.Unet resnet34, encoder_weights=None", "in_channels": 20, "recorte": 64,
                            "epocas": int(__import__("os").environ.get("BCC_EP", 25)), "batch": 32, "otimizador": "AdamW lr=1e-3 wd=1e-4",
                            "perda": "BCE no logit medio do plot 3x3, pos_weight=neg/pos", "aug": "flips + rot90", "limiar": 0.5},
                   "aef_logreg": {"features": "AlphaEarth 64-d dequantizado, media 3x3", "modelo": "LogisticRegression(class_weight=balanced, C=1, max_iter=2000)", "limiar": 0.5},
                   "dnbr_fixo_027": {"limiar": 0.27}, "dnbr_limiar_tr": {"grade": "0.05..0.59 passo 0.01, max F1 no treino"},
                   "bootstrap": {"tipo": "por bloco de 50 km", "replicas": 1000, "seed": SEED}},
        "avisos": ["Referencia = PRATA de alto consenso, NAO a amostra ouro (aguarda interpretacao do Nauber).",
                   "dNBR fixo/limiar sao circulares contra a prata: o dNBR e um dos votos do consenso.",
                   "Desbalanceamento forte: poucas queimadas; testes com <10 positivos marcados em aviso_poucos_positivos.",
                   "Unidades sem AlphaEarth valido recebem predicao 0 no aef_logreg."]}
(OUT / "resumo.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=float))
print(R.groupby(["split", "baseline"])[["f1", "iou", "precisao", "recall", "acc_bal", "kappa"]].mean().round(3).to_string())
