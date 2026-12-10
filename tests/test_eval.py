import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.eval import StratifiedConformal, ece, f1_iou, stratified_area_estimate  # noqa: E402
from bccgfm.eval.agreement import cohen_kappa  # noqa: E402
from bccgfm.reference.review_queue import build_queue, blind_reinterpretation  # noqa: E402
from bccgfm.reference.sampling import allocate, draw  # noqa: E402


def test_f1_iou():
    r = f1_iou([1, 1, 0, 0], [1, 0, 1, 0])
    assert abs(r["f1"] - 0.5) < 1e-9 and abs(r["iou"] - 1 / 3) < 1e-9


def test_olofsson_recovers_true_area():
    rng = np.random.default_rng(0)
    # população: estrato A (mapa=1, 80% queimado), B (mapa=0, 5% queimado)
    NA, NB = 2_000, 98_000
    pop = pd.DataFrame({"stratum": ["A"] * NA + ["B"] * NB, "map": [1] * NA + [0] * NB})
    pop["ref"] = np.r_[rng.random(NA) < 0.8, rng.random(NB) < 0.05].astype(int)
    s = pd.concat([pop[pop.stratum == "A"].sample(200, random_state=1), pop[pop.stratum == "B"].sample(300, random_state=1)])
    est = stratified_area_estimate(s, {"A": NA * 0.09, "B": NB * 0.09})
    true = pop.ref.sum() * 0.09
    assert abs(est["area_queimada_ha"] - true) < 3 * est["area_queimada_ic95_ha"]
    assert est["erro_omissao"] > 0.5   # mapa só cobre o estrato A -> omissão alta


def test_ece_and_conformal():
    rng = np.random.default_rng(1)
    p = rng.random(20000); y = (rng.random(20000) < p).astype(int)
    assert ece(p, y) < 0.02
    cp = StratifiedConformal(0.1).fit(p[:10000], y[:10000])
    cov = cp.coverage(cp.predict_sets(p[10000:]), y[10000:])["global"]
    assert 0.88 < cov < 0.92


def test_kappa():
    assert cohen_kappa([0, 1, 0, 1], [0, 1, 0, 1]) == 1.0


def test_sampling_and_queue():
    rng = np.random.default_rng(2)
    fr = pd.DataFrame({"stratum": rng.choice(["a", "b", "c"], 5000, p=[0.9, 0.08, 0.02]), "lon": 0.0, "lat": 0.0})
    n = allocate(fr.stratum.value_counts().to_dict(), 450, 40)
    assert sum(n.values()) <= 450 and min(n.values()) >= 40
    s, N_h, n_h = draw(fr, 450, 40)
    assert np.isclose((s.weight).sum(), len(fr))       # soma dos pesos = tamanho da população
    pool = pd.DataFrame({"p_dnbr": rng.random(1000), "p_gfm": rng.random(1000),
                         "v_dnbr": rng.integers(0, 2, 1000), "v_mcd64a1": rng.integers(0, 2, 1000)})
    pool.loc[:300, ["p_dnbr", "p_gfm", "v_dnbr", "v_mcd64a1"]] = [0.99, 0.98, 1, 1]
    d, q = build_queue(pool, audit_frac=0.1, budget=200)
    assert (d.motivo == "prata").sum() > 0 and (q.motivo == "auditoria_prata").sum() > 0 and len(q) <= 200
    r, key = blind_reinterpretation(s)
    assert abs(len(r) - 0.15 * len(s)) <= 1 and set(key.columns) == {"reint_id", "unit_id"}
