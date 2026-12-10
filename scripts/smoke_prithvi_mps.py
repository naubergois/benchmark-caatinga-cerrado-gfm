"""Smoke test: 1 forward pass do Prithvi-EO-2.0-300M-BurnScars num chip do piloto, no MPS do M4. Sem treino."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.models import prithvi_zero_shot as pz  # noqa: E402
from bccgfm.paths import PILOT, ROOT  # noqa: E402

man = pd.read_csv(PILOT / "manifest_pilot.csv")
row = man.sort_values("dnbr_gt_0p27_frac_diag", ascending=False).iloc[0]
f = ROOT / json.loads(row.files)["s2_post"]
with rasterio.open(f) as src:
    names = list(src.descriptions); a = src.read()
dn6 = np.stack([a[names.index(b)] for b in ["B02", "B03", "B04", "B8A", "B11", "B12"]])
t0 = time.time(); m, missing, unexpected = pz.build(); t_load = time.time() - t0
dev = pz.device(); m = m.to(dev)
x = pz.preprocess(dn6).to(dev)
with torch.no_grad():
    t0 = time.time(); out = m(x); logits = out.output if hasattr(out, "output") else out
    p = torch.softmax(logits, 1)[0, 1].float().cpu().numpy(); t_fwd = time.time() - t0
res = {"chip": row.chip_id, "device": str(dev), "input": list(x.shape), "output": list(logits.shape),
       "params_M": round(sum(q.numel() for q in m.parameters()) / 1e6, 1), "missing_keys": len(missing),
       "unexpected_keys": len(unexpected), "t_load_s": round(t_load, 1), "t_forward_s": round(t_fwd, 2),
       "frac_p_gt_0.5": float((p > 0.5).mean()), "dnbr_gt_0.27_frac_diag": float(row.dnbr_gt_0p27_frac_diag),
       "mps_available": torch.backends.mps.is_available()}
print(json.dumps(res, indent=1))
(PILOT / "smoke_prithvi_mps.json").write_text(json.dumps(res, indent=1))
