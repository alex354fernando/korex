"""Intervalos de confianza del 95 % por bootstrap percentil (C7).

Remuestrea con reemplazo las predicciones fuera de pliegue agrupadas de la
validación cruzada anidada (artifacts/evaluation.joblib) y devuelve los
percentiles 2,5 y 97,5 de cada métrica.

Uso:  python scripts/bootstrap_ci.py [--n-boot 2000] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def pooled(ev: dict, scenario: str, K: int = 5):
    n = len(ev["y"])
    P, pred = np.zeros((n, K)), np.zeros(n, dtype=int)
    for r in ev["records"][scenario]["records"]:
        P[r["test_idx"]] = np.asarray(r["proba"])
        pred[r["test_idx"]] = np.asarray(r["pred"])
    return P, pred


def screening(y, P, k):
    """P(TFGe < 60) con k = 2 (G3–G5) y P(TFGe < 30) con k = 3 (G4–G5)."""
    t, p = y >= k, P[:, k:].sum(1)
    pos = p >= 0.5
    return {"auc": roc_auc_score(t, p), "sens": (pos & t).sum() / t.sum(), "spec": (~pos & ~t).sum() / (~t).sum()}


def metrics(y, PA, pa, PB):
    out = {"A_f1_macro": f1_score(y, pa, average="macro")}
    for k, name in ((2, "lt60"), (3, "lt30")):
        for m, v in screening(y, PB, k).items():
            out[f"B_{m}_{name}"] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    ev = joblib.load(ROOT / "artifacts" / "evaluation.joblib")
    y = np.asarray(ev["y"])
    (PA, pa), (PB, _) = pooled(ev, "A"), pooled(ev, "B")
    point = metrics(y, PA, pa, PB)
    rng = np.random.default_rng(args.seed)
    boots = {k: [] for k in point}
    for _ in range(args.n_boot):
        i = rng.integers(0, len(y), len(y))
        for k, v in metrics(y[i], PA[i], pa[i], PB[i]).items():
            boots[k].append(v)
    res = {k: {"estimate": float(point[k]),
               "ci95": [float(np.percentile(boots[k], 2.5)), float(np.percentile(boots[k], 97.5))]}
           for k in point}
    res["_config"] = {"n_boot": args.n_boot, "seed": args.seed, "n": int(len(y))}
    (ROOT / "artifacts" / "bootstrap_ci.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k, v in res.items():
        if not k.startswith("_"):
            print(f"{k:16s} {v['estimate']:.3f}  IC95 % [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")


if __name__ == "__main__":
    main()
