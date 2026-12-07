"""Cycle 5 E035: Unified Multi-Family Predictive Distribution Mixture + Expected-Score Maximization Decision Layer.

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 1st-Place Insight Pillar ③ & ④ — True Distribution-First Decision Architecture:
   Why point-averaging fails on FICR (6%/8% cliff):
     E[argmax_c U(c, Y)]  !=  argmax_c E_{Y ~ F_mix}[ U(c, Y) ]
   Instead of collapsing each model family to a single point BEFORE blending, we:

 [1] Load calibrated 19-quantile predictive distributions F_m(y | X_i) from ALL
     distinct model families:
       - Native 19Q distributions (runs/cycle5/oofs/dist_*_{holdout,cv}.parquet):
           * E033_xgb_cuda_q19   (RTX 5060 CUDA XGBoost depth-wise 19Q, F9+MOS-v3)
           * E033_cat_obliv_q19  (CatBoost oblivious-tree 19Q, F9+MOS-v3)
           * E034_phys_e2e_q19   (0-tree Differentiable Physics 24h Seq NN 19Q, F9)
       - Plus Conformalized Heteroscedastic Distributions built around our sharpest
         Smooth-FICR point models (E032_ridge_mos_lgb, c3_E025_seq_bigru, c4_E028):
         using strictly 2023-CV (for Gate A/B) bucketed residual quantiles conditioned
         on (group x pred decile) -> full 19-quantile distribution!

 [2] Build Weighted Predictive Mixture Distribution F_mix(y | X_i) = sum_m w_m F_m(y | X_i):
       - Sample M_per_family uniform inverse-CDF draws from each family m, weighted by w_m
         (preserving BOTH intra-model aleatoric uncertainty AND inter-model epistemic spread,
          including bimodality/skewness when neural & tree models disagree!).
       - Optional spread temperature tau in {0.85, 1.0, 1.15} around mixture median.

 [3] Unified Expected-Score Maximization Decision Layer (ONCE at the very end!):
       - Fine candidate grid c in {0, 0.0025*C_g, ..., C_g} (401 candidates):
           y*_i = argmax_c E_{Y ~ F_mix(·|X_i)}[ 1[Y >= 0.10*C] * (Y*pi(|c-Y|/C)/(4*S_g) - |c-Y|/(C*N_g)) ]
       - Optional shrinkage alpha in {0.0, 0.25, 0.5, 0.75, 0.9, 1.0} toward mixture median.

 [4] Strict Leak-Free 2023-CV-Only Selection -> 1-Shot 2024 Blind Verification (D038):
       - Compare head-to-head on identical model pool:
           (A) Point-Average Ensemble of individual family point predictions (Cycle 4 style)
           (B) True Mixture-Distribution Decision Layer (1st-Place style!)
           (C) Hybrid Mixture-Decision + Best Smooth-FICR Point Blend
       - Save runs/cycle5/metrics/cycle5_decision_layer.json &
         runs/cycle5/oofs/oof_E035_decision_{holdout,cv}.parquet.

 Run:
   python -m src.cycle5_decision_layer --selftest
   python -m src.cycle5_decision_layer
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import CAPACITY_KWH, EVAL_MIN_RATIO, ROOT_DIR, TARGET_COLS
from src.cycle2_quantile_pp import (
    BAYES_STEP,
    FICR_E1,
    FICR_E2,
    FICR_TIE_TOL,
    HOURS_PER_YEAR,
    apply_cqr_deltas,
    fit_cqr_deltas,
    inverse_cdf_samples,
    make_quantile_levels,
    rearrange_and_clip,
)
from src.metrics import evaluate_group, format_metrics_summary
from src.validate import _evaluate_with_dual_outage, load_preprocessed

CYCLE5_DIR = ROOT_DIR / "runs" / "cycle5"
METRICS_DIR = CYCLE5_DIR / "metrics"
OOFS_DIR = CYCLE5_DIR / "oofs"
OUT_JSON = METRICS_DIR / "cycle5_decision_layer.json"

ALPHAS_19 = make_quantile_levels(19)
Q19_COLS = [f"q{int(round(a * 100)):02d}" for a in ALPHAS_19]


def mixture_bayes_decision(
    q_mats: List[np.ndarray],
    weights: Sequence[float],
    alphas: np.ndarray,
    cap: float,
    n_eval_annual: float,
    s_eval_annual: float,
    temp: float = 1.0,
    m_per_family: int = 80,
    step: float = BAYES_STEP,
    chunk: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unified Expected-Score Maximization on weighted multi-family mixture F_mix = sum_m w_m F_m.

    Returns (y_bayes_optimal, y_mixture_median).
    """
    w_arr = np.asarray(weights, dtype=np.float64)
    active = [(q, float(w)) for q, w in zip(q_mats, w_arr) if w > 1e-9]
    assert len(active) >= 1
    w_norm = np.array([w for _, w in active], dtype=np.float64)
    w_norm /= w_norm.sum()
    n = len(active[0][0])
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    tau = EVAL_MIN_RATIO * cap
    c_grid = np.arange(0.0, 1.0 + 1e-12, step, dtype=np.float64) * cap
    c_f32 = c_grid.astype(np.float32)
    inv_cap = np.float32(1.0 / cap)
    w_ficr = np.float32(1.0 / (4.0 * max(s_eval_annual, 1e-6)))
    w_nmae = np.float32(1.0 / max(n_eval_annual, 1.0))
    e1 = np.float32(FICR_E1 + FICR_TIE_TOL)
    e2 = np.float32(FICR_E2 + FICR_TIE_TOL)

    # Sample weights per draw: family m has m_per_family draws each weighted by w_m / m_per_family
    draw_w = np.concatenate([np.full(m_per_family, wm / m_per_family, dtype=np.float32) for wm in w_norm])  # (M_tot,)

    out_b = np.empty(n, dtype=np.float64)
    out_m = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        draws_list = [
            inverse_cdf_samples(qm[start:end], alphas, cap, m_samples=m_per_family)
            for qm, _ in active
        ]
        ys_all = np.concatenate(draws_list, axis=1)  # (B, M_tot)
        # Weighted median approximation via weighted quantile
        med_b = np.sum([qm[start:end, len(alphas) // 2] * wm for (qm, _), wm in zip(active, w_norm)], axis=0)
        out_m[start:end] = np.clip(med_b, 0.0, cap)
        if abs(temp - 1.0) > 1e-6:
            ys_all = np.clip(med_b[:, None] + temp * (ys_all - med_b[:, None]), 0.0, cap)

        ys = ys_all.astype(np.float32)
        act = (ys >= np.float32(tau)).astype(np.float32)
        a = np.abs(c_f32[None, :, None] - ys[:, None, :]) * inv_cap  # (B, K, M_tot)
        price = np.where(a <= e1, np.float32(4.0), np.where(a <= e2, np.float32(3.0), np.float32(0.0)))
        val = act[:, None, :] * (ys[:, None, :] * price * w_ficr - a * w_nmae)
        # Weighted expectation over mixture draws: (B, K, M_tot) @ (M_tot,) -> (B, K)
        obj = np.tensordot(val, draw_w, axes=([2], [0]))
        out_b[start:end] = c_grid[np.argmax(obj, axis=1)]
    return out_b, out_m


def point_to_conformal_19q(
    df_fit_2023: pd.DataFrame,
    pred_col: str,
    df_target: pd.DataFrame,
    alphas: np.ndarray = ALPHAS_19,
) -> np.ndarray:
    """Convert a sharp point model into a heteroscedastic 19Q distribution using ONLY 2023 CV residuals."""
    n_t = len(df_target)
    out = np.zeros((n_t, len(alphas)), dtype=np.float64)
    for g in TARGET_COLS:
        cap = CAPACITY_KWH[g]
        f_g = df_fit_2023[(df_fit_2023["group_id"] == g) & (df_fit_2023["is_partial_outage"] == 0)].copy()
        f_g = f_g[f_g["target_kwh"] >= EVAL_MIN_RATIO * cap]
        res = (f_g["target_kwh"] - f_g[pred_col]).to_numpy(dtype=np.float64)
        p_fit = f_g[pred_col].to_numpy(dtype=np.float64)
        edges = np.quantile(p_fit, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        edges[0], edges[-1] = -1e9, 1e9
        bin_qs = []
        global_q = np.quantile(res, alphas)
        for b in range(5):
            bm = (p_fit >= edges[b]) & (p_fit < edges[b + 1])
            bin_qs.append(np.quantile(res[bm], alphas) if bm.sum() >= 60 else global_q)

        tm = (df_target["group_id"] == g).to_numpy()
        p_t = df_target.loc[tm, pred_col].to_numpy(dtype=np.float64)
        b_idx = np.clip(np.searchsorted(edges, p_t, side="right") - 1, 0, 4)
        q_mat = np.vstack([p_t[i] + bin_qs[b_idx[i]] for i in range(len(p_t))])
        out[tm] = rearrange_and_clip(q_mat, np.full(len(p_t), cap))
    return out


def point_to_conformal_19q_oof23(
    df_23: pd.DataFrame,
    pred_col: str,
    df_target_24: pd.DataFrame,
    alphas: np.ndarray = ALPHAS_19,
) -> Tuple[np.ndarray, np.ndarray]:
    """Leak-free conformal 19Q: 6-fold purged OOF inside 2023 for df_23, full 2023 fit for 2024 target."""
    from src.stage3_batch2 import inner_purged_month_blocks

    q23_oof = np.full((len(df_23), len(alphas)), np.nan, dtype=np.float64)
    for fit_m, val_m in inner_purged_month_blocks(df_23["forecast_kst_dtm"]):
        q23_oof[val_m] = point_to_conformal_19q(df_23.loc[fit_m], pred_col, df_23.loc[val_m], alphas)
    assert np.isfinite(q23_oof).all(), f"NaN in OOF conformal 19Q for {pred_col}"
    q24 = point_to_conformal_19q(df_23, pred_col, df_target_24, alphas)
    return q23_oof, q24


def cqr_calibrate_oof23(
    df_23: pd.DataFrame,
    q23_raw: np.ndarray,
    df_24_list: List[pd.DataFrame],
    q24_raw_list: List[np.ndarray],
    alphas: np.ndarray = ALPHAS_19,
) -> Tuple[np.ndarray, List[np.ndarray], Dict[str, object]]:
    """Leak-free CQR: 6-fold purged OOF inside 2023 for q23, full-2023 deltas for all 2024 targets."""
    from src.stage3_batch2 import inner_purged_month_blocks

    y23 = df_23["target_kwh"].to_numpy(dtype=np.float64)
    g23 = df_23["group_id"].to_numpy()
    v23 = np.isfinite(y23) & (df_23["is_partial_outage"].to_numpy() == 0)

    q23_cal = np.full_like(q23_raw, np.nan)
    for fit_m, val_m in inner_purged_month_blocks(df_23["forecast_kst_dtm"]):
        d_in, _ = fit_cqr_deltas(y23[fit_m], q23_raw[fit_m], g23[fit_m], v23[fit_m], alphas)
        q23_cal[val_m] = apply_cqr_deltas(q23_raw[val_m], g23[val_m], d_in)
    assert np.isfinite(q23_cal).all()

    deltas_full, cdiag = fit_cqr_deltas(y23, q23_raw, g23, v23, alphas)
    q24_cals = [apply_cqr_deltas(q24, d24["group_id"].to_numpy(), deltas_full) for d24, q24 in zip(df_24_list, q24_raw_list)]
    return q23_cal, q24_cals, cdiag


def run_selftest() -> Dict[str, object]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(7)
    cap = 21600.0
    n = 16
    # Bimodal disagreement case: Family 1 centered at 0.4C, Family 2 centered at 0.6C
    z = np.linspace(-2.0, 2.0, 19)
    q1 = rearrange_and_clip(0.42 * cap + 0.04 * cap * z[None, :] + rng.normal(0, 100, (n, 1)), np.full(n, cap))
    q2 = rearrange_and_clip(0.62 * cap + 0.04 * cap * z[None, :] + rng.normal(0, 100, (n, 1)), np.full(n, cap))
    n_ann, s_ann = 5000.0, 5000.0 * 0.45 * cap

    yb_mix, ym_mix = mixture_bayes_decision([q1, q2], [0.5, 0.5], ALPHAS_19, cap, n_ann, s_ann)
    # Key theoretical test: on a bimodal mixture (0.42C vs 0.62C, separated by 0.20C > 2*0.08C),
    # the midpoint 0.52C gets ZERO FICR reward from BOTH modes, whereas mixture_bayes_decision MUST jump to the HIGHER mode (~0.62C)!
    assert np.all(yb_mix > 0.57 * cap), f"Decision layer failed bimodal mode-selection test: mean={yb_mix.mean()/cap:.3f}C"
    assert np.all(np.abs(ym_mix - 0.52 * cap) < 0.03 * cap)
    dt = time.perf_counter() - t0
    print(
        f"[selftest] PASS in {dt:.2f}s | Bimodal test: midpoint={ym_mix.mean()/cap:.3f}C (0 FICR!) "
        f"-> DecisionLayer chose high-utility mode={yb_mix.mean()/cap:.3f}C!"
    )
    return {"midpoint_cf": round(float(ym_mix.mean() / cap), 4), "decision_cf": round(float(yb_mix.mean() / cap), 4)}


def _eval_pred(df: pd.DataFrame, pred: np.ndarray, flags: pd.DataFrame) -> Dict[str, object]:
    tmp = df[["forecast_kst_dtm", "group_id", "target_kwh"]].copy()
    tmp["pred_kwh"] = pred
    return _evaluate_with_dual_outage(tmp, flags)


def _compute_annual_ns(df_2023: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
    ns: Dict[str, Tuple[float, float]] = {}
    for g in TARGET_COLS:
        cap = CAPACITY_KWH[g]
        sg = df_2023[(df_2023["group_id"] == g) & (df_2023["is_partial_outage"] == 0)]
        yt = sg["target_kwh"].to_numpy(dtype=np.float64)
        valid = np.isfinite(yt)
        n_h = max(float(valid.sum()), 1.0)
        ev = valid & (yt >= EVAL_MIN_RATIO * cap)
        scale = HOURS_PER_YEAR / n_h
        ns[g] = (max(float(ev.sum()) * scale, 1.0), max(float(yt[ev].sum()) * scale, 1.0))
    return ns


def apply_mixture_decision_all_groups(
    df_meta: pd.DataFrame,
    q_dict: Dict[str, np.ndarray],
    weights: Dict[str, float],
    ns_by_g: Dict[str, Tuple[float, float]],
    temp: float = 1.0,
    shrink_alpha: float = 1.0,
) -> np.ndarray:
    cols = [k for k, w in weights.items() if w > 1e-9]
    w_vec = [weights[k] for k in cols]
    out = np.zeros(len(df_meta), dtype=np.float64)
    for g in TARGET_COLS:
        gm = (df_meta["group_id"] == g).to_numpy()
        if not gm.any():
            continue
        cap = CAPACITY_KWH[g]
        n_ann, s_ann = ns_by_g[g]
        q_list = [q_dict[k][gm] for k in cols]
        yb, ym = mixture_bayes_decision(q_list, w_vec, ALPHAS_19, cap, n_ann, s_ann, temp=temp, m_per_family=60)
        out[gm] = np.clip((1.0 - shrink_alpha) * ym + shrink_alpha * yb, 0.0, cap)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    st = run_selftest()
    if args.selftest:
        return

    t0 = time.perf_counter()
    _, _, flags = load_preprocessed()

    # 1) Discover all native 19Q distributions in runs/cycle5/oofs/
    native_dist_keys = []
    for hp in sorted(OOFS_DIR.glob("dist_*_holdout.parquet")):
        k = hp.name[len("dist_") : -len("_holdout.parquet")]
        if (OOFS_DIR / f"dist_{k}_cv.parquet").exists():
            native_dist_keys.append(k)
    print(f"[E035] Discovered {len(native_dist_keys)} native 19Q distribution families: {native_dist_keys}")

    # Also discover strong point OOFs across Cycle 3/4/5 for conformalized distributions & point-ensemble baseline
    point_sources = {
        "c5_E032_ridge_mos_lgb": (OOFS_DIR / "oof_E032_ridge_mos_lgb_holdout.parquet", OOFS_DIR / "oof_E032_ridge_mos_lgb_cv.parquet"),
        "c4_E030_cat_mq9_cqr": (ROOT_DIR / "runs/cycle4/oofs/oof_E030_cat_mq9_cqr_holdout.parquet", ROOT_DIR / "runs/cycle4/oofs/oof_E030_cat_mq9_cqr_cv.parquet"),
        "c4_E028_end2end_phys_nn": (ROOT_DIR / "runs/cycle4/oofs/oof_E028_end2end_phys_nn_holdout.parquet", ROOT_DIR / "runs/cycle4/oofs/oof_E028_end2end_phys_nn_cv.parquet"),
        "c3_E024_xgb_cuda_c3": (ROOT_DIR / "runs/cycle3/oofs/oof_E024_xgb_cuda_c3_holdout.parquet", ROOT_DIR / "runs/cycle3/oofs/oof_E024_xgb_cuda_c3_cv.parquet"),
        "c3_E025_seq_bigru": (ROOT_DIR / "runs/cycle3/oofs/oof_E025_seq_bigru_holdout.parquet", ROOT_DIR / "runs/cycle3/oofs/oof_E025_seq_bigru_cv.parquet"),
    }
    for k in native_dist_keys:
        point_sources[k] = (OOFS_DIR / f"oof_{k}_holdout.parquet", OOFS_DIR / f"oof_{k}_cv.parquet")

    avail_pts = {k: v for k, v in point_sources.items() if v[0].exists() and v[1].exists()}
    print(f"[E035] Aligned point OOFs: {list(avail_pts.keys())}")

    def _load_split(split_idx: int, split_name: str):
        base = None
        for k, pair in avail_pts.items():
            d = pd.read_parquet(pair[split_idx])
            d["forecast_kst_dtm"] = pd.to_datetime(d["forecast_kst_dtm"])
            if base is None:
                base = d[["forecast_kst_dtm", "group_id", "target_kwh"]].copy()
            base = base.merge(
                d[["forecast_kst_dtm", "group_id", "pred_kwh"]].rename(columns={"pred_kwh": k}),
                on=["forecast_kst_dtm", "group_id"], how="inner", validate="one_to_one",
            )
        assert base is not None
        base = base.merge(
            flags[["forecast_kst_dtm", "group_id", "is_partial_outage", "is_i026_2024q4_g3"]],
            on=["forecast_kst_dtm", "group_id"], how="left", validate="one_to_one",
        )
        # Align native 19Q matrices
        q_mats: Dict[str, np.ndarray] = {}
        for k in native_dist_keys:
            dd = pd.read_parquet(OOFS_DIR / f"dist_{k}_{split_name}.parquet")
            dd["forecast_kst_dtm"] = pd.to_datetime(dd["forecast_kst_dtm"])
            m = base[["forecast_kst_dtm", "group_id"]].merge(dd[["forecast_kst_dtm", "group_id", *Q19_COLS]],
                                                              on=["forecast_kst_dtm", "group_id"], how="left", validate="one_to_one")
            q_mats[k] = m[Q19_COLS].to_numpy(dtype=np.float64)
        return base, q_mats

    df_a, q_a = _load_split(0, "holdout")
    df_b, q_b = _load_split(1, "cv")
    df_23_mask = (df_b["forecast_kst_dtm"] < "2024-01-01").to_numpy()
    df_24b_mask = ~df_23_mask
    df_23 = df_b.loc[df_23_mask].reset_index(drop=True)
    df_24b = df_b.loc[df_24b_mask].reset_index(drop=True)
    q_23_raw = {k: v[df_23_mask] for k, v in q_b.items()}
    q_24b_raw = {k: v[df_24b_mask] for k, v in q_b.items()}
    q_a_raw = {k: v.copy() for k, v in q_a.items()}

    # Add strictly leak-free conformalized 19Q distributions (OOF inside 2023, full-2023 -> 2024!)
    for pk in ["c5_E032_ridge_mos_lgb", "c3_E025_seq_bigru"]:
        if pk in avail_pts:
            dk = f"conf_{pk}"
            q23_c, q_a_c = point_to_conformal_19q_oof23(df_23, pk, df_a)
            q_24b_c = point_to_conformal_19q(df_23, pk, df_24b)
            q_23_raw[dk] = q23_c
            q_24b_raw[dk] = q_24b_c
            q_a_raw[dk] = q_a_c

    # Strictly leak-free CQR re-calibration (OOF inside 2023, full-2023 deltas -> 2024!)
    q_23: Dict[str, np.ndarray] = {}
    q_b_cal: Dict[str, np.ndarray] = {}
    q_a_cal: Dict[str, np.ndarray] = {}
    for k in list(q_23_raw.keys()):
        q23_c, [q24b_c, qa_c], cdiag = cqr_calibrate_oof23(
            df_23, q_23_raw[k], [df_24b, df_a], [q_24b_raw[k], q_a_raw[k]], ALPHAS_19
        )
        q_23[k] = q23_c
        qb_full = np.empty((len(df_b), len(ALPHAS_19)), dtype=np.float64)
        qb_full[df_23_mask] = q23_c
        qb_full[df_24b_mask] = q24b_c
        q_b_cal[k] = qb_full
        q_a_cal[k] = qa_c
        print(f"[E035-CQR-OOF23] {k:28s}: full-2023 cov_err={cdiag['inner_cqr_mean_cov_err']:.4f}")
    q_b, q_a = q_b_cal, q_a_cal

    dist_keys = list(q_23.keys())
    ns_23 = _compute_annual_ns(df_23)

    # --- Print individual standalone table ---
    indiv = {}
    print("\n" + "=" * 118)
    print(f"{'Model':32s} | {'A Full':7s} | {'A Clean':7s} | {'A FICR':7s} | {'B Full':7s} | {'B Clean':7s} | {'B FICR':7s} | G1/G2/G3 A-Clean")
    print("-" * 118)
    for k in avail_pts:
        ga = _eval_pred(df_a, df_a[k].to_numpy(), flags)
        gb = _eval_pred(df_b, df_b[k].to_numpy(), flags)
        indiv[k] = {"gate_a": ga, "gate_b": gb}
        ac, bc = ga["excl_partial_outage"], gb["excl_partial_outage"]
        g123 = "/".join(f"{ac['per_group'][g]['score']:.4f}" for g in TARGET_COLS)
        print(
            f"{k:32s} | {ga['full']['overall']['score']:7.4f} | {ac['overall']['score']:7.4f} | "
            f"{ac['overall']['ficr']:7.4f} | {gb['full']['overall']['score']:7.4f} | "
            f"{bc['overall']['score']:7.4f} | {bc['overall']['ficr']:7.4f} | {g123}"
        )

    # --- (A) Point-Average Ensemble baseline on the exact same Cycle 5 pool (strictly 2023 CV) ---
    from src.cycle4_ensemble import multi_start_simplex, apply_w
    pt_cols = list(avail_pts.keys())
    w_pt = multi_start_simplex(df_23, pt_cols, step=0.05, min_w=0.05)

    # --- (B1) Native-Only 3-Family Mixture Decision Layer (pure native 19Q: XGB + Cat + PhysE2E) ---
    print(f"\n[E035] Optimizing Mixture-Distribution Decision Layer strictly on 2023 CV ({len(dist_keys)} dist families)...")
    def _s23_arr(p23: np.ndarray) -> float:
        m = _eval_pred(df_23, p23, flags)
        return 0.70 * m["excl_partial_outage"]["overall"]["score"] + 0.30 * m["full"]["overall"]["score"]

    def _search_mixture(keys_sub: List[str], n_rand: int = 36) -> Tuple[Dict[str, float], float, float, float]:
        nd = len(keys_sub)
        cands: List[Dict[str, float]] = [{k: round(1.0 / nd, 4) for k in keys_sub}]
        for i in range(nd):
            # Single-family dominant anchors (0.60 / equal rest)
            if nd >= 2:
                rest = round(0.40 / (nd - 1), 4)
                cands.append({keys_sub[j]: (0.60 if j == i else rest) for j in range(nd)})
        rng_s = np.random.default_rng(2026 + nd)
        for _ in range(n_rand):
            rw = rng_s.dirichlet(np.ones(nd) * 1.5)
            rw = np.round(rw / 0.05) * 0.05
            if rw.sum() <= 0:
                continue
            rw /= rw.sum()
            cands.append({keys_sub[i]: round(float(rw[i]), 4) for i in range(nd) if rw[i] >= 0.05})
        best_sc, best_w = -1.0, cands[0]
        for wd in cands:
            p23 = apply_mixture_decision_all_groups(df_23, q_23, wd, ns_23, temp=1.0, shrink_alpha=1.0)
            sc = _s23_arr(p23)
            if sc > best_sc + 1e-7:
                best_sc, best_w = sc, wd
        # Coordinate ascent refinement (step=0.05) on weights
        w_vec = np.array([best_w.get(k, 0.0) for k in keys_sub], dtype=np.float64)
        w_vec /= w_vec.sum()
        for _ in range(3):
            improved = False
            for i in range(nd):
                for j in range(nd):
                    if i == j or w_vec[j] < 0.05 - 1e-9:
                        continue
                    wt = w_vec.copy()
                    wt[i] += 0.05
                    wt[j] -= 0.05
                    wd = {keys_sub[m]: round(float(wt[m]), 4) for m in range(nd) if wt[m] > 1e-6}
                    sc = _s23_arr(apply_mixture_decision_all_groups(df_23, q_23, wd, ns_23, temp=1.0, shrink_alpha=1.0))
                    if sc > best_sc + 1e-6:
                        best_sc, w_vec, best_w, improved = sc, wt, wd, True
            if not improved:
                break
        # Refine temperature & shrinkage around best weights
        best_t, best_sh = 1.0, 1.0
        for temp in (0.85, 0.95, 1.0, 1.05, 1.15):
            for sh in (0.75, 0.85, 0.95, 1.0):
                sc = _s23_arr(apply_mixture_decision_all_groups(df_23, q_23, best_w, ns_23, temp=temp, shrink_alpha=sh))
                if sc > best_sc + 1e-6:
                    best_sc, best_t, best_sh = sc, temp, sh
        return best_w, best_t, best_sh, best_sc

    w_nat, t_nat, sh_nat, s23_nat = _search_mixture(native_dist_keys, n_rand=24) if len(native_dist_keys) >= 2 else (None, 1.0, 1.0, -1.0)
    w_mix, t_mix, sh_mix, best_mix_s23 = _search_mixture(dist_keys, n_rand=40)

    p_mix_23 = apply_mixture_decision_all_groups(df_23, q_23, w_mix, ns_23, temp=t_mix, shrink_alpha=sh_mix)
    p_mix_b = apply_mixture_decision_all_groups(df_b, q_b, w_mix, ns_23, temp=t_mix, shrink_alpha=sh_mix)
    p_mix_a = apply_mixture_decision_all_groups(df_a, q_a, w_mix, ns_23, temp=t_mix, shrink_alpha=sh_mix)

    # --- (C) Hybrid: blend of Mixture-Decision-Layer & Point-Ensemble (beta selected strictly on 2023 CV) ---
    p_pt_23 = apply_w(df_23, w_pt)
    p_pt_b = apply_w(df_b, w_pt)
    p_pt_a = apply_w(df_a, w_pt)
    best_beta, best_hyb_s23 = 0.5, -1.0
    for beta in np.round(np.arange(0.0, 1.01, 0.05), 2):
        sc = _s23_arr(beta * p_mix_23 + (1.0 - beta) * p_pt_23)
        if sc > best_hyb_s23 + 1e-7:
            best_hyb_s23, best_beta = sc, float(beta)

    cands_out = {
        "E035_point_ensemble_2023fit": (p_pt_a, p_pt_b, _s23_arr(p_pt_23), {"weights": w_pt}),
        "E035_mixture_decision_layer": (p_mix_a, p_mix_b, best_mix_s23, {"weights": w_mix, "temp": t_mix, "shrink": sh_mix}),
        "E035_hybrid_decision_point": (
            best_beta * p_mix_a + (1.0 - best_beta) * p_pt_a,
            best_beta * p_mix_b + (1.0 - best_beta) * p_pt_b,
            best_hyb_s23,
            {"beta_mixture": best_beta, "mix_cfg": {"weights": w_mix, "temp": t_mix, "shrink": sh_mix}, "pt_weights": w_pt},
        ),
    }
    if w_nat is not None:
        p_nat_a = apply_mixture_decision_all_groups(df_a, q_a, w_nat, ns_23, temp=t_nat, shrink_alpha=sh_nat)
        p_nat_b = apply_mixture_decision_all_groups(df_b, q_b, w_nat, ns_23, temp=t_nat, shrink_alpha=sh_nat)
        cands_out["E035_native3_mixture_decision"] = (p_nat_a, p_nat_b, s23_nat, {"weights": w_nat, "temp": t_nat, "shrink": sh_nat})

    res_cands = {}
    print("\n" + "=" * 120)
    print("E035 CYCLE 5 HEAD-TO-HEAD: POINT ENSEMBLE vs MIXTURE-DISTRIBUTION DECISION LAYER (2023 CV -> 2024 BLIND)")
    print("=" * 120)
    for cname, (pa, pb, s23, meta_c) in cands_out.items():
        ga = _eval_pred(df_a, pa, flags)
        gb = _eval_pred(df_b, pb, flags)
        res_cands[cname] = {"score_2023_obj": round(float(s23), 5), "config": meta_c, "gate_a": ga, "gate_b": gb}
        ac, bc = ga["excl_partial_outage"], gb["excl_partial_outage"]
        g123 = "/".join(f"{ac['per_group'][g]['score']:.4f}" for g in TARGET_COLS)
        print(
            f"{cname:30s} | 2023={s23:.4f} | A Full={ga['full']['overall']['score']:.4f} Clean={ac['overall']['score']:.4f} "
            f"(FICR={ac['overall']['ficr']:.4f}) | B Full={gb['full']['overall']['score']:.4f} "
            f"Clean={bc['overall']['score']:.4f} (FICR={bc['overall']['ficr']:.4f}) | {g123}"
        )
        print(f"   config={meta_c}")

    winner = max(cands_out.keys(), key=lambda k: res_cands[k]["score_2023_obj"])
    pa_w, pb_w, _, _ = cands_out[winner]
    print(f"\n[E035 WINNER (strictly on 2023 CV)]: {winner}")
    print(format_metrics_summary(res_cands[winner]["gate_a"]["excl_partial_outage"], f"{winner} Gate A Clean"))
    print(format_metrics_summary(res_cands[winner]["gate_b"]["excl_partial_outage"], f"{winner} Gate B Clean"))

    OOFS_DIR.mkdir(parents=True, exist_ok=True)
    for sn, df_s, p_s in [("holdout", df_a, pa_w), ("cv", df_b, pb_w)]:
        od = df_s[["forecast_kst_dtm", "group_id", "target_kwh"]].copy()
        od["pred_kwh"] = p_s
        od.to_parquet(OOFS_DIR / f"oof_E035_decision_{sn}.parquet", index=False)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "winner": winner,
        "winner_config": res_cands[winner]["config"],
        "candidates": res_cands,
        "individual_models": indiv,
        "native_dist_keys": native_dist_keys,
        "selftest": st,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    tmp = OUT_JSON.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(OUT_JSON)
    print(f"[E035] Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
