"""Prithvi-EO-2.0-300M-BurnScars (HF: ibm-nasa-geospatial) como pré-rotulador ZERO-SHOT via TerraTorch.

Ajustado no HLS Burn Scars (EUA); no semiárido é exatamente o que H1 testa. Entrada: 6 bandas HLS-like
(B02,B03,B04,B8A,B11,B12) em reflectância 0-1 (S2 L2A: (DN - 1000)/10000 para baseline >= 04.00),
normalizadas com as médias/desvios do config oficial do modelo.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..reference.prelabel import register_zero_shot

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = ROOT / "models" / "weights" / "prithvi_eo2_300m_burnscars" / "Prithvi_EO_V2_300M_BurnScars.pt"
MEANS = [0.033349706741586264, 0.05701185520536176, 0.05889748132001316, 0.2323245113436119, 0.1972854853760658, 0.11944914225186566]
STDS = [0.02269135568823774, 0.026807560223070237, 0.04004109844362779, 0.07791732423672691, 0.08708738838140137, 0.07241979477437814]
_MODEL = {}


def device():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def build(weights: Path = WEIGHTS):
    from terratorch.models import EncoderDecoderFactory
    m = EncoderDecoderFactory().build_model(
        task="segmentation", backbone="prithvi_eo_v2_300", backbone_pretrained=False,
        backbone_bands=["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"],
        necks=[{"name": "SelectIndices", "indices": [5, 11, 17, 23]}, {"name": "ReshapeTokensToImage"},
               {"name": "LearnedInterpolateToPyramidal"}],
        decoder="UNetDecoder", decoder_channels=[512, 256, 128, 64], num_classes=2)
    sd = torch.load(weights, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    return m.eval(), missing, unexpected


def preprocess(dn6: np.ndarray, offset: float = 1000.0) -> torch.Tensor:
    x = (dn6.astype("float32") - offset) / 10000.0
    x = np.clip(x, 0, 1)
    x = (x - np.array(MEANS, "float32")[:, None, None]) / np.array(STDS, "float32")[:, None, None]
    return torch.from_numpy(x)[None]


@register_zero_shot("prithvi_eo2_burnscars")
def predict_prob(dn6: np.ndarray) -> np.ndarray:
    if "m" not in _MODEL:
        _MODEL["m"] = build()[0].to(device())
    with torch.no_grad():
        out = _MODEL["m"](preprocess(dn6).to(device()))
        logits = out.output if hasattr(out, "output") else out
        return torch.softmax(logits, 1)[0, 1].float().cpu().numpy()
