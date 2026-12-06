"""Cycle 2 E021: Cycle 1 + Cycle 2 Multi-Family Super-Ensemble (spec §4.5).

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Reference baseline: Cycle 1 Final E016_bayes_global
                     Gate A Clean 0.6560 (Full 0.6447) / Gate B Clean 0.6521 (Full 0.6389)

 [1] Load aligned Gate A (2024 Holdout) & Gate B (2023-2024 Purged 12-Fold CV) OOFs:
       - Cycle 1 (read-only from artifacts/): E014 (LGB L1), E015 (XGB CUDA), E011 (C->A),
         E012 (LGB), E013 (Bayes PP -> implicit bayes_delta).
       - Cycle 2 (from runs/cycle2/oofs/): all completed E017*, E018*, E019*, E020* OOFs.
 [2] Strict leak-free weight selection (2023 CV ONLY):
       - Use ONLY 2023-01..2023-12 rows of Gate B CV (zero 2024 data!).
       - Coordinate ascent on simplex weights (step 0.05) + optional damped Bayes shift alpha
         maximizing Clean official Score (with tiny tie-break on Full Score).
       - Regularization: prune any component with weight < 0.05 and re-optimize.
 [3] Blind Evaluation (1-shot on 2024 Gate A Holdout + full Gate B CV):
       - Report Gate A (Full / Clean / NoI026) and Gate B (Full / Clean / NoI026),
         per-group scores, pairwise error correlations, and deltas vs E016.
 [4] Save runs/cycle2/metrics/cycle2_ensemble.json and
       runs/cycle2/oofs/oof_E021_super_{holdout,cv}.parquet.

 Run:
   python -m src.cycle2_ensemble
=====================================================================================
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, CAPACITY_KWH, ROOT_DIR, TARGET_COLS
from src.metrics import evaluate_group, format_metrics_summary
from src.validate import _evaluate_with_dual_outage, load_preprocessed

CYCLE2_DIR = ROOT_DIR / "runs" / "cycle2"
METRICS_DIR = CYCLE2_DIR / "metrics"
OOFS_DIR = CYCLE2_DIR / "oofs"
OUT_JSON = METRICS_DIR / "cycle2_ensemble.json"

CYCLE1_OOF_SPECS: Dict[str, Tuple[str, str]] = {
    "c1_lgb_e014": ("oof_E014_eres_f346_holdout.parquet", "oof_E014_eres_f346_cv.parquet"),
    "c1_xgb_e015": ("oof_E015_eres_cuda_xgb_holdout.parquet", "oof_E015_eres_cuda_xgb_cv.parquet"),
    "c1_c2a_e011": ("oof_E011_c_to_a_holdout.parquet", "oof_E011_c_to_a_cv.parquet"),
    "c1_lgb_e012": ("oof_E012_eres_pooled_holdout.parquet", "oof_E012_eres_pooled_cv.parquet"),
    "c1_bayes_e013": ("oof_E013_bayes_pp_holdout.parquet", "oof_E013_bayes_pp_cv.parquet"),
}


def discover_cycle2_oofs() -> Dict[str, Tuple[Path, Path]]:
    """Find all completed Cycle 2 OOF pairs (both holdout and cv present)."""
    out: Dict[str, Tuple[Path, Path]] = {}
    if not OOFS_DIR.exists():
        return out
    for hp in sorted(OOFS_DIR.glob("oof_*_holdout.parquet")):
        key = hp.name[len("oof_") : -len("_holdout.parquet")]
        if key.startswith("E021"):
            continue
        cp = OOFS_DIR / f"oof_{key}_cv.parquet"
        if cp.exists():
            out[key] = (hp, cp)
    return out


def load_aligned_oofs(
    split_idx: int,
    outage_flags: pd.DataFrame,
    c2_specs: Dict[str, Tuple[Path, Path]],
) -> Tuple[pd.DataFrame, List[str]]:
    base = None
    model_cols: List[str] = []

    all_items: List[Tuple[str, Path]] = []
    for name, pair in CYCLE1_OOF_SPECS.items():
        all_items.append((name, ARTIFACTS_DIR / pair[split_idx]))
    for name, pair in c2_specs.items():
        all_items.append((name, pair[split_idx]))

    for name, path in all_items:
        df = pd.read_parquet(path)
        df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
        if base is None:
            base = df[["forecast_kst_dtm", "group_id", "target_kwh"]].copy()
        base = base.merge(
            df[["forecast_kst_dtm", "group_id", "pred_kwh"]].rename(columns={"pred_kwh": name}),
            on=["forecast_kst_dtm", "group_id"],
            how="inner",
            validate="one_to_one",
        )
        if name not in ("c1_lgb_e012", "c1_bayes_e013"):
            model_cols.append(name)

    assert base is not None
    out = base.merge(
        outage_flags[["forecast_kst_dtm", "group_id", "is_partial_outage", "is_i026_2024q4_g3"]],
        on=["forecast_kst_dtm", "group_id"],
        how="left",
        validate="one_to_one",
    )
    out["bayes_delta"] = out["c1_bayes_e013"] - out["c1_lgb_e012"]
    return out, model_cols


def _eval_blend(g_data: Dict[str, Dict[str, np.ndarray]], w: np.ndarray, alpha: float) -> Tuple[float, float]:
    sc_cln, sc_full = [], []
    for g, d in g_data.items():
        p_cln = np.clip(d["X_cln"] @ w + alpha * d["bd_cln"], 0.0, d["cap"])
        p_full = np.clip(d["X_full"] @ w + alpha * d["bd_full"], 0.0, d["cap"])
        sc_cln.append(evaluate_group(d["yt_cln"], p_cln, d["cap"])["score"])
        sc_full.append(evaluate_group(d["yt_full"], p_full, d["cap"])["score"])
    return float(np.mean(sc_cln)), float(np.mean(sc_full))


def _prep_group_arrays(df: pd.DataFrame, models: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
    g_data = {}
    for g in TARGET_COLS:
        sg = df[df["group_id"] == g]
        sg_cln = sg[sg["is_partial_outage"] == 0]
        g_data[g] = {
            "yt_full": sg["target_kwh"].to_numpy(dtype=np.float64),
            "X_full": sg[models].to_numpy(dtype=np.float64),
            "bd_full": sg["bayes_delta"].to_numpy(dtype=np.float64),
            "yt_cln": sg_cln["target_kwh"].to_numpy(dtype=np.float64),
            "X_cln": sg_cln[models].to_numpy(dtype=np.float64),
            "bd_cln": sg_cln["bayes_delta"].to_numpy(dtype=np.float64),
            "cap": CAPACITY_KWH[g],
        }
    return g_data


def coordinate_ascent_simplex(
    df_fit: pd.DataFrame,
    models: List[str],
    alphas: Tuple[float, ...] = (0.0, 0.10, 0.20, 0.30, 0.40, 0.50),
    step: float = 0.05,
    min_weight: float = 0.05,
) -> Tuple[Dict[str, float], float, float]:
    """Simplex coordinate ascent (step 0.05) + prune < min_weight + re-optimize."""
    g_data = _prep_group_arrays(df_fit, models)
    m = len(models)

    def _obj(w_vec: np.ndarray, a_val: float) -> float:
        c, f = _eval_blend(g_data, w_vec, a_val)
        return 0.70 * c + 0.30 * f

    # Start from best single model
    best_i = max(range(m), key=lambda i: _obj(np.eye(m)[i], 0.0))
    w = np.eye(m)[best_i].copy()
    best_a = 0.0
    best_val = _obj(w, best_a)

    # Coordinate ascent over pairwise transfers of `step`
    for _round in range(60):
        improved = False
        # Try alpha updates
        for a in alphas:
            v = _obj(w, a)
            if v > best_val + 1e-7:
                best_val, best_a, improved = v, a, True
        # Try pairwise weight transfers (i -> j)
        for i in range(m):
            if w[i] < step - 1e-9:
                continue
            for j in range(m):
                if i == j:
                    continue
                cand = w.copy()
                cand[i] -= step
                cand[j] += step
                v = _obj(cand, best_a)
                if v > best_val + 1e-7:
                    w, best_val, improved = cand, v, True
        if not improved:
            break

    # Prune tiny weights < min_weight and re-normalize
    active = [i for i in range(m) if w[i] >= min_weight - 1e-9]
    if len(active) < m and len(active) >= 1:
        sub_models = [models[i] for i in active]
        sub_w_dict, best_a, best_val = coordinate_ascent_simplex(
            df_fit, sub_models, alphas=alphas, step=step, min_weight=0.0
        )
        return sub_w_dict, best_a, best_val

    w_dict = {models[i]: round(float(w[i]), 4) for i in range(m) if w[i] > 1e-9}
    return w_dict, float(best_a), float(best_val)


def apply_weights(df: pd.DataFrame, w_dict: Dict[str, float], alpha: float) -> np.ndarray:
    pred = np.zeros(len(df), dtype=np.float64)
    for col, wt in w_dict.items():
        pred += wt * df[col].to_numpy(dtype=np.float64)
    pred += alpha * df["bayes_delta"].to_numpy(dtype=np.float64)
    caps = df["group_id"].map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    return np.clip(pred, 0.0, caps)


def _eval_pred(df: pd.DataFrame, pred_arr: np.ndarray, outage_flags: pd.DataFrame) -> Dict[str, object]:
    tmp = df[["forecast_kst_dtm", "group_id", "target_kwh"]].copy()
    tmp["pred_kwh"] = pred_arr
    return _evaluate_with_dual_outage(tmp, outage_flags)


def main() -> None:
    t0 = time.perf_counter()
    _, _, outage_flags = load_preprocessed()
    c2_specs = discover_cycle2_oofs()
    print(f"[E021] Discovered {len(c2_specs)} Cycle 2 OOFs: {list(c2_specs.keys())}")

    df_a, model_cols = load_aligned_oofs(0, outage_flags, c2_specs)
    df_b, _ = load_aligned_oofs(1, outage_flags, c2_specs)
    print(f"[E021] Aligned rows: Gate A={len(df_a)}, Gate B={len(df_b)}, candidate models={len(model_cols)}")

    # Individual model table
    indiv = {}
    print("\n" + "=" * 116)
    print(f"{'Model':30s} | {'A Full':7s} | {'A Clean':7s} | {'A FICR':7s} | {'B Full':7s} | {'B Clean':7s} | {'B FICR':7s} | G1/G2/G3 A-Clean")
    print("-" * 116)
    for col in model_cols:
        ga = _eval_pred(df_a, df_a[col].to_numpy(), outage_flags)
        gb = _eval_pred(df_b, df_b[col].to_numpy(), outage_flags)
        indiv[col] = {"gate_a": ga, "gate_b": gb}
        ac = ga["excl_partial_outage"]
        bc = gb["excl_partial_outage"]
        g123 = "/".join(f"{ac['per_group'][g]['score']:.4f}" for g in TARGET_COLS)
        print(
            f"{col:30s} | {ga['full']['overall']['score']:7.4f} | {ac['overall']['score']:7.4f} | "
            f"{ac['overall']['ficr']:7.4f} | {gb['full']['overall']['score']:7.4f} | "
            f"{bc['overall']['score']:7.4f} | {bc['overall']['ficr']:7.4f} | {g123}"
        )

    # Error correlation matrix on Gate A Clean
    cln_a = df_a[df_a["is_partial_outage"] == 0].copy()
    err_df = pd.DataFrame({col: cln_a[col] - cln_a["target_kwh"] for col in model_cols})
    corr_mat = err_df.corr().round(4).to_dict()

    # Leak-free 2023-only selection
    df_b_2023 = df_b[df_b["forecast_kst_dtm"] < "2024-01-01"].copy()
    print(f"\n[E021] Fitting simplex weights strictly on 2023 CV ({len(df_b_2023)} rows)...")

    # Candidate A: pure blend (alpha = 0.0, no C1 bayes shift)
    w_pure, a_pure, _ = coordinate_ascent_simplex(df_b_2023, model_cols, alphas=(0.0,), step=0.05)
    # Candidate B: blend + optional C1 damped bayes shift
    w_with_b, a_with_b, _ = coordinate_ascent_simplex(
        df_b_2023, model_cols, alphas=(0.0, 0.10, 0.20, 0.30, 0.40, 0.50), step=0.05
    )

    candidates = {
        "E021_super_pure_2023fit": (w_pure, a_pure),
        "E021_super_bayes_2023fit": (w_with_b, a_with_b),
    }

    results = {}
    print("\n" + "=" * 116)
    print("E021 SUPER-ENSEMBLE CANDIDATES (2023 CV selection -> 2024 Gate A BLIND evaluation)")
    print("=" * 116)
    for cname, (wd, av) in candidates.items():
        pa = apply_weights(df_a, wd, av)
        pb = apply_weights(df_b, wd, av)
        ga = _eval_pred(df_a, pa, outage_flags)
        gb = _eval_pred(df_b, pb, outage_flags)
        results[cname] = {"weights": wd, "bayes_alpha": av, "gate_a": ga, "gate_b": gb}
        ac = ga["excl_partial_outage"]
        bc = gb["excl_partial_outage"]
        g123 = "/".join(f"{ac['per_group'][g]['score']:.4f}" for g in TARGET_COLS)
        print(
            f"{cname:30s} | A Full={ga['full']['overall']['score']:.4f} Clean={ac['overall']['score']:.4f} "
            f"(FICR={ac['overall']['ficr']:.4f}) | B Full={gb['full']['overall']['score']:.4f} "
            f"Clean={bc['overall']['score']:.4f} (FICR={bc['overall']['ficr']:.4f}) | {g123}"
        )
        print(f"   weights={wd}, bayes_alpha={av}")

    # Pick winner strictly on 2023 CV objective (blind to 2024!)
    def _score_2023(wd, av):
        p23 = apply_weights(df_b_2023, wd, av)
        m23 = _eval_pred(df_b_2023, p23, outage_flags)
        return 0.70 * m23["excl_partial_outage"]["overall"]["score"] + 0.30 * m23["full"]["overall"]["score"]

    winner_name = max(candidates.keys(), key=lambda k: _score_2023(*candidates[k]))
    win_w, win_a = candidates[winner_name]
    print(f"\n[E021 WINNER (selected strictly on 2023 CV)]: {winner_name}")
    print(format_metrics_summary(results[winner_name]["gate_a"]["excl_partial_outage"], f"{winner_name} Gate A Clean"))
    print(format_metrics_summary(results[winner_name]["gate_b"]["excl_partial_outage"], f"{winner_name} Gate B Clean"))

    # Save winner OOFs
    OOFS_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, df_s in [("holdout", df_a), ("cv", df_b)]:
        out_df = df_s[["forecast_kst_dtm", "group_id", "target_kwh"]].copy()
        out_df["pred_kwh"] = apply_weights(df_s, win_w, win_a)
        out_df.to_parquet(OOFS_DIR / f"oof_E021_super_{split_name}.parquet", index=False)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "winner": winner_name,
        "winner_weights": win_w,
        "winner_bayes_alpha": win_a,
        "candidates": results,
        "individual_models": indiv,
        "error_corr_gate_a_clean": corr_mat,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    tmp = OUT_JSON.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(OUT_JSON)
    print(f"[E021] Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
