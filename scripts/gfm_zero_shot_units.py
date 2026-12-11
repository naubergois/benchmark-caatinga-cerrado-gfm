"""Pré-rótulo ZERO-SHOT (Prithvi-EO-2.0-300M-BurnScars, MPS) nas unidades do POOL PRATA que têm chip.

Só inferência (nada de treino). Entrada: chip S2 pós (B02,B03,B04,B8A,B11,B12) com o offset correto da cena
(+1000 só no baseline >= 04.00). p_gfm = média da prob. de "queimado" no plot 3x3. As unidades OURO não são
pré-rotuladas aqui (H1 é avaliado na Fase 3). Saída: data/interim/units/gfm_zero_shot.parquet (+ tempo médio).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.models.prithvi_zero_shot import build, device, preprocess  # noqa: E402
from bccgfm.paths import CHIPS, INTERIM  # noqa: E402

B6 = ["B02", "B03", "B04", "B8A", "B11", "B12"]
logs = [json.loads(p.read_text()) for p in (INTERIM / "chips_log").glob("S*.json")]
logs = [m for m in logs if m.get("status") == "ok"]
out_f = INTERIM / "units" / "gfm_zero_shot.parquet"
done = set(pd.read_parquet(out_f).unit_id) if out_f.exists() else set()
todo = [m for m in logs if m["unit_id"] not in done]
print(len(logs), "chips prata;", len(todo), "a inferir", flush=True)
m = build()[0].to(device()); dev = device()
rows = [] if not out_f.exists() else pd.read_parquet(out_f).to_dict("records")
t0 = time.time()
for i, meta in enumerate(todo, 1):
    p = CHIPS / "benchmark" / meta["unit_id"] / "s2_post.tif"
    with rasterio.open(p) as s:
        nm = list(s.descriptions); arr = s.read(); off = float(s.tags().get("boa_offset", 0))
    x = preprocess(np.stack([arr[nm.index(b)] for b in B6]), offset=off).to(dev)
    with torch.no_grad():
        o = m(x); lg = o.output if hasattr(o, "output") else o
        pr = torch.softmax(lg, 1)[0, 1].float().cpu().numpy()
    valid = arr[nm.index("B8A")][127:130, 127:130] > 0
    rows.append({"unit_id": meta["unit_id"], "p_gfm": float(pr[127:130, 127:130][valid].mean()) if valid.any() else np.nan,
                 "frac_chip_gt05": float((pr > 0.5).mean())})
    if i % 100 == 0:
        pd.DataFrame(rows).to_parquet(out_f, index=False); print(i, f"{(time.time() - t0) / i:.2f} s/chip", flush=True)
pd.DataFrame(rows).to_parquet(out_f, index=False)
print("ok", len(rows), f"{(time.time() - t0) / max(1, len(todo)):.2f} s/chip ({dev})")
