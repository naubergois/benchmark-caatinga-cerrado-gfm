"""Fase 4 — sonda: carrega os GFMs no terratorch (pesos HF) e faz um forward em 64x64."""
import json, time, traceback, inspect
import torch
from terratorch.registry import BACKBONE_REGISTRY as R
out = {}
def tryb(name, kw, x):
    t = time.time()
    try:
        m = R.build(name, pretrained=True, **kw)
        n = sum(p.numel() for p in m.parameters()) / 1e6
        with torch.no_grad():
            f = m(x) if not isinstance(x, dict) else m(x)
        shp = [tuple(t_.shape) for t_ in f] if isinstance(f, (list, tuple)) else str(type(f))
        out[name] = dict(ok=True, params_M=round(n, 1), kw=str(kw), shapes=str(shp[-1:] if isinstance(shp, list) else shp), n_out=len(f) if isinstance(f,(list,tuple)) else 1, s=round(time.time()-t,1))
        print(name, out[name], flush=True)
        print([n_ for n_, _ in m.named_modules()][:3], [n_ for n_, mm in m.named_modules() if isinstance(mm, torch.nn.Linear)][:8], flush=True)
    except Exception as e:
        out[name] = dict(ok=False, kw=str(kw), erro=f"{type(e).__name__}: {e}"[:800]); print(name, out[name], flush=True); traceback.print_exc()
tryb("terratorch_prithvi_eo_v2_300", dict(bands=["BLUE","GREEN","RED","NIR_NARROW","SWIR_1","SWIR_2"], num_frames=2), torch.randn(1, 6, 2, 64, 64))
tryb("terratorch_terramind_v1_base", dict(modalities=["S2L2A"], bands={"S2L2A": ["BLUE","GREEN","RED","RED_EDGE_1","RED_EDGE_2","RED_EDGE_3","NIR_BROAD","NIR_NARROW","SWIR_1","SWIR_2"]}), {"S2L2A": torch.randn(1, 10, 64, 64)})
tryb("timm_clay_v1_base", dict(), torch.randn(1, 10, 64, 64))
json.dump(out, open("logs/fase4_probe.json", "w"), indent=1)
