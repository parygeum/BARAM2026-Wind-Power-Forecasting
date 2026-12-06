"""Cycle 2 E018: Conditional Quantile Distribution (CQR) -> Sample-wise Expected Score Maximization (spec §4.2).

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Reference baseline: E014_eres_f346 + E013-style residual-pool Bayes PP
 Single change (D009): Replace pooled residual-bucket distribution with sample-specific
                       conditional quantile distribution (LightGBM quantile + CQR +
                       inverse-CDF expected Score maximization).

 [A] Stage 1 — Conditional Quantiles (E-res-pooled)
       alpha_k = k / (Q + 1) for k = 1..Q (Q=19 -> 0.05..0.95; Q=9 -> 0.10..0.90)
       LightGBM objective="quantile", alpha=alpha_k, init_score=base_kwh,
       same features / D024/D025/D028 filters / w_g=(N_max/N_g)^0.5 as E014.
       Non-crossing rearrangement: sort(q_k) per sample + clip [0, C_g].

 [B] Stage 2a — Conformalized Quantile Regression (CQR, strictly inside outer train fold)
       Inner 6-fold purged(+-48h) month-block OOF of quantile models on outer train fold.
       Per group (fallback pooled if n < 200) on non-outage, finite y >= 0.10*C rows:
         delta_k = Quantile_{alpha_k}(y - q_in_k)
       Calibrated quantiles: q_tilde = sort(clip(q + delta_k, 0, C_g)).
       Diagnostics: inner PIT empirical coverage error mean(|alpha_hat - alpha_k|).

 [C] Stage 2b — Sample-wise Expected Score Maximization
       Piecewise-linear inverse CDF from anchored points (0, 0), (q_tilde_k, alpha_k), (C_g, 1).
       Uniform grid u_m = (m + 0.5) / M (M = 200) -> y_{i,m} = F_i^{-1}(u_m).
       Candidate grid c in {0, 0.0025*C_g, ..., C_g} (401 points):
         y_i^B = argmax_c (1/M) sum_m 1[y_{i,m} >= tau_g] * (y_{i,m} * pi(|c-y_{i,m}|/C_g)/(4*S_g)
                                                              - |c-y_{i,m}|/(C_g*N_g))
       Shrinkage: clip((1 - a_g)*y_med + a_g*y^B, 0, C_g), a_g in {0, .1, ..., 1} chosen per group
       on inner OOF official Score (ties -> smaller a_g).

 [D] Leakage boundary
       All quantile models, CQR deltas, N_g/S_g, and shrinkage a_g are fit ONLY on outer train_df.
       val_df never has target_kwh/capacity_factor; no early stopping.

 Run:
   python -m src.cycle2_quantile_pp --selftest
   python -m src.cycle2_quantile_pp --smoke
   python -m src.cycle2_quantile_pp --quantiles 9 --seeds 42 --n-estimators 360
   python -m src.cycle2_quantile_pp --quantiles 19 --seeds 42 --n-estimators 360
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, CAPACITY_KWH, EVAL_MIN_RATIO, ROOT_DIR, TARGET_COLS
from src.metrics import evaluate_group

CYCLE2_DIR = ROOT_DIR / "runs" / "cycle2"
METRICS_DIR = CYCLE2_DIR / "metrics"
OOFS_DIR = CYCLE2_DIR / "oofs"
RESULT_JSON_PATH = METRICS_DIR / "cycle2_experiments.json"
STAGE4_JSON_PATH = ARTIFACTS_DIR / "stage4_experiments.json"
REF_KEY = "E014_eres_f346"

BAYES_STEP = 0.0025
BAYES_M = 200
BAYES_CHUNK = 64
FICR_E1, FICR_E2 = 0.06, 0.08
FICR_TIE_TOL = 1e-9
ALPHA_SHRINK_GRID: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0)
HOURS_PER_YEAR = 8760.0


def make_quantile_levels(n_quantiles: int) -> np.ndarray:
    if n_quantiles == 19:
        return np.round(np.arange(0.05, 0.96, 0.05), 4)
    if n_quantiles == 9:
        return np.round(np.arange(0.10, 0.91, 0.10), 4)
    return np.linspace(1.0 / (n_quantiles + 1), n_quantiles / (n_quantiles + 1), n_quantiles)


def rearrange_and_clip(q_mat: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """Chernozhukov non-crossing rearrangement + [0, C_g] clipping."""
    q = np.sort(np.asarray(q_mat, dtype=np.float64), axis=1)
    return np.clip(q, 0.0, cap[:, None])


def inverse_cdf_samples(q_mat: np.ndarray, alphas: np.ndarray, cap: float, m_samples: int = BAYES_M) -> np.ndarray:
    """Vectorized piecewise-linear inverse CDF sampling on u_m = (m+0.5)/M.

    Returns array of shape (N, M) in [0, cap].
    """
    n, n_q = q_mat.shape
    u = (np.arange(m_samples, dtype=np.float64) + 0.5) / m_samples
    # Anchored x (probability) and y (value): (0, 0), (alpha_k, q_k), (1, cap)
    p_knots = np.concatenate([[0.0], alphas, [1.0]])
    y_knots = np.concatenate(
        [np.zeros((n, 1), dtype=np.float64), q_mat, np.full((n, 1), cap, dtype=np.float64)],
        axis=1,
    )
    # Locate segment index j such that p_knots[j] <= u < p_knots[j+1]
    idx = np.clip(np.searchsorted(p_knots, u, side="right") - 1, 0, len(p_knots) - 2)
    p0 = p_knots[idx]
    p1 = p_knots[idx + 1]
    w = (u - p0) / np.maximum(p1 - p0, 1e-12)  # (M,)
    y0 = y_knots[:, idx]       # (N, M)
    y1 = y_knots[:, idx + 1]   # (N, M)
    return y0 + (y1 - y0) * w[None, :]


def bayes_optimal_from_quantiles(
    q_mat: np.ndarray,
    alphas: np.ndarray,
    cap: float,
    n_eval_annual: float,
    s_eval_annual: float,
    step: float = BAYES_STEP,
    m_samples: int = BAYES_M,
    chunk: int = BAYES_CHUNK,
) -> np.ndarray:
    """Sample-wise expected official Score maximization from conditional quantiles."""
    n = len(q_mat)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    tau = EVAL_MIN_RATIO * cap
    c_grid = np.arange(0.0, 1.0 + 1e-12, step, dtype=np.float64) * cap  # (K,)
    c_f32 = c_grid.astype(np.float32)
    inv_cap = np.float32(1.0 / cap)
    w_ficr = np.float32(1.0 / (4.0 * max(s_eval_annual, 1e-6)))
    w_nmae = np.float32(1.0 / max(n_eval_annual, 1.0))
    e1 = np.float32(FICR_E1 + FICR_TIE_TOL)
    e2 = np.float32(FICR_E2 + FICR_TIE_TOL)

    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        ys = inverse_cdf_samples(q_mat[start:end], alphas, cap, m_samples=m_samples).astype(np.float32)  # (B, M)
        active = (ys >= np.float32(tau)).astype(np.float32)  # (B, M)
        # (B, K, M)
        a = np.abs(c_f32[None, :, None] - ys[:, None, :]) * inv_cap
        price = np.where(a <= e1, np.float32(4.0), np.where(a <= e2, np.float32(3.0), np.float32(0.0)))
        val = active[:, None, :] * (ys[:, None, :] * price * w_ficr - a * w_nmae)
        obj = val.mean(axis=2)  # (B, K)
        best_idx = np.argmax(obj, axis=1)
        out[start:end] = c_grid[best_idx]
    return out


def _brute_force_bayes_single(
    q_row: np.ndarray,
    alphas: np.ndarray,
    cap: float,
    n_eval_annual: float,
    s_eval_annual: float,
    step: float = BAYES_STEP,
    m_samples: int = BAYES_M,
) -> float:
    ys = inverse_cdf_samples(q_row[None, :], alphas, cap, m_samples=m_samples)[0]
    tau = EVAL_MIN_RATIO * cap
    c_grid = np.arange(0.0, 1.0 + 1e-12, step, dtype=np.float64) * cap
    best_c, best_v = 0.0, -1e18
    for c in c_grid:
        s = 0.0
        for y in ys:
            if y >= tau:
                a = abs(c - y) / cap
                p = 4.0 if a <= FICR_E1 + FICR_TIE_TOL else (3.0 if a <= FICR_E2 + FICR_TIE_TOL else 0.0)
                s += y * p / (4.0 * s_eval_annual) - a / n_eval_annual
        s /= m_samples
        if s > best_v:
            best_v, best_c = s, c
    return best_c


def fit_cqr_deltas(
    y_true: np.ndarray,
    q_in: np.ndarray,
    group_ids: np.ndarray,
    valid_mask: np.ndarray,
    alphas: np.ndarray,
    min_group_n: int = 200,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Compute per-group CQR additive offsets delta_k = Quantile_{alpha_k}(y - q_in_k)."""
    cap_arr = np.array([CAPACITY_KWH[g] for g in group_ids], dtype=np.float64)
    eval_valid = valid_mask & (y_true >= EVAL_MIN_RATIO * cap_arr)
    resid_all = y_true[eval_valid, None] - q_in[eval_valid]
    pooled_delta = np.array([float(np.quantile(resid_all[:, k], alphas[k])) for k in range(len(alphas))])
    deltas: Dict[str, np.ndarray] = {}
    cov_errs: List[float] = []
    for g in TARGET_COLS:
        gm = eval_valid & (group_ids == g)
        if int(gm.sum()) >= min_group_n:
            r = y_true[gm, None] - q_in[gm]
            d = np.array([float(np.quantile(r[:, k], alphas[k])) for k in range(len(alphas))])
        else:
            d = pooled_delta.copy()
        deltas[g] = d
        if int(gm.sum()) > 0:
            q_cal = rearrange_and_clip(q_in[gm] + d[None, :], np.full(int(gm.sum()), CAPACITY_KWH[g]))
            emp_cov = (y_true[gm, None] <= q_cal).mean(axis=0)
            cov_errs.append(float(np.mean(np.abs(emp_cov - alphas))))
    diag = {"inner_cqr_mean_cov_err": float(np.mean(cov_errs)) if cov_errs else float("nan")}
    return deltas, diag


def apply_cqr_deltas(q_mat: np.ndarray, group_ids: np.ndarray, deltas: Dict[str, np.ndarray]) -> np.ndarray:
    out = np.empty_like(q_mat, dtype=np.float64)
    cap_arr = np.array([CAPACITY_KWH[g] for g in group_ids], dtype=np.float64)
    for g in TARGET_COLS:
        m = group_ids == g
        if m.any():
            out[m] = q_mat[m] + deltas[g][None, :]
    return rearrange_and_clip(out, cap_arr)


def run_selftest() -> Dict[str, object]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    alphas = make_quantile_levels(19)
    cap = 21600.0
    # Synthetic skewed distributions
    q_raw = np.sort(rng.uniform(0.15 * cap, 0.90 * cap, size=(8, len(alphas))), axis=1)
    q_raw[0, 5], q_raw[0, 4] = q_raw[0, 4], q_raw[0, 5]  # inject crossing
    q_fix = rearrange_and_clip(q_raw, np.full(len(q_raw), cap))
    assert np.all(np.diff(q_fix, axis=1) >= -1e-12), "rearrangement failed"

    n_ann, s_ann = 5000.0, 5000.0 * 0.45 * cap
    fast = bayes_optimal_from_quantiles(q_fix, alphas, cap, n_ann, s_ann)
    brute = np.array([_brute_force_bayes_single(q_fix[i], alphas, cap, n_ann, s_ann) for i in range(len(q_fix))])
    max_diff = float(np.max(np.abs(fast - brute)))
    # Allow 1 grid step tolerance only for exact float32 tie-breaking, else 0
    assert max_diff <= BAYES_STEP * cap + 1e-6, f"fast vs brute mismatch: {max_diff}"

    # CQR test: biased & slightly under-dispersed synthetic quantile predictions
    n_syn = 1200
    gids = np.repeat(TARGET_COLS, [400, 400, 400])
    caps = np.array([CAPACITY_KWH[g] for g in gids])
    y_syn = rng.uniform(0.25, 0.75, size=n_syn) * caps
    from scipy.stats import norm
    z_q = norm.ppf(alphas)
    q_in = y_syn[:, None] - 400.0 + 0.7 * 1200.0 * z_q[None, :] + rng.normal(0.0, 1200.0, size=(n_syn, 1))
    q_in = rearrange_and_clip(q_in, caps)
    deltas, cdiag = fit_cqr_deltas(y_syn, q_in, gids, np.ones(n_syn, dtype=bool), alphas)
    assert cdiag["inner_cqr_mean_cov_err"] < 0.03, f"CQR coverage error too high: {cdiag}"
    dt = time.perf_counter() - t0
    print(f"[selftest] PASS in {dt:.2f}s | fast_vs_brute max_diff={max_diff:.2f} kWh | CQR cov_err={cdiag['inner_cqr_mean_cov_err']:.4f}")
    return {"max_diff_kwh": max_diff, **cdiag}


def _fit_predict_quantiles(
    fit_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    feats2: List[str],
    alphas: np.ndarray,
    seeds: Sequence[int],
    n_estimators: int,
) -> np.ndarray:
    from src.stage3_batch2 import _as_init_score, _cat_feature_arg, _group_weights, _lgb_params, _with_categoricals

    X_tr = _with_categoricals(fit_df, feats2)
    X_va = _with_categoricals(pred_df, feats2)
    y = fit_df["target_kwh"].to_numpy(dtype=np.float64)
    gid = fit_df["group_id"].to_numpy()
    w = _group_weights(gid)
    base_tr = _as_init_score(fit_df["base_kwh"])
    base_va = _as_init_score(pred_df["base_kwh"])
    cap_va = np.array([CAPACITY_KWH[g] for g in pred_df["group_id"].to_numpy()], dtype=np.float64)
    cat_arg = _cat_feature_arg(X_tr)

    q_acc = np.zeros((len(pred_df), len(alphas)), dtype=np.float64)
    for seed in seeds:
        base_p = _lgb_params(seed, objective="quantile")
        base_p["n_estimators"] = int(n_estimators)
        base_p["n_jobs"] = -1
        for k, a in enumerate(alphas):
            p = dict(base_p, alpha=float(a))
            model = lgb.LGBMRegressor(**p)
            model.fit(X_tr, y, sample_weight=w, init_score=base_tr, categorical_feature=cat_arg)
            q_acc[:, k] += base_va + model.predict(X_va)
    q_acc /= float(len(seeds))
    return rearrange_and_clip(q_acc, cap_va)


def make_fp_e018(ctx, use_physics: bool, alphas: np.ndarray, n_estimators: int):
    from src.stage3_batch2 import _finalize, _outage_mask, inner_purged_month_blocks
    from src.stage3_experiments import _filter_train_fold
    from src.stage4_experiments import EresSpec, _eres_prepare

    spec = EresSpec(use_physics=use_physics, add_f346=True, backend="lgb")
    mid_idx = int(np.argmin(np.abs(alphas - 0.5)))
    fold_diag = ctx.diag.setdefault("qpp", [])

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        fd = _eres_prepare(ctx, train_df, val_df, spec)
        b = ctx.bctx
        tr_all = fd.tr_all

        # 1) Inner 6-fold purged OOF quantile matrix (1 seed for speed)
        q_in = np.full((len(tr_all), len(alphas)), np.nan, dtype=np.float64)
        for fit_m, val_m in inner_purged_month_blocks(tr_all["forecast_kst_dtm"]):
            fit_rows = _filter_train_fold(tr_all.loc[fit_m], b.outage_flags, truncate=True)
            pred_rows = tr_all.loc[val_m]
            q_in[val_m] = _fit_predict_quantiles(fit_rows, pred_rows, fd.feats2, alphas, ctx.seeds[:1], n_estimators)
        assert np.isfinite(q_in).all(), "inner quantile OOF incomplete"

        y_tr_all = tr_all["target_kwh"].to_numpy(dtype=np.float64)
        gid_tr_all = tr_all["group_id"].to_numpy()
        valid_tr = np.isfinite(y_tr_all) & ~_outage_mask(tr_all, b.outage_flags)

        # 2) CQR calibration on outer train fold
        deltas, cqr_diag = fit_cqr_deltas(y_tr_all, q_in, gid_tr_all, valid_tr, alphas)
        q_in_cal = apply_cqr_deltas(q_in, gid_tr_all, deltas)

        # 3) Annualized N_g, S_g from outer train fold (non-outage labelled)
        ns_by_g: Dict[str, Tuple[float, float]] = {}
        y_bayes_in = np.zeros(len(tr_all), dtype=np.float64)
        alpha_by_g: Dict[str, float] = {}
        for g in TARGET_COLS:
            gm_all = gid_tr_all == g
            gm_val = valid_tr & gm_all
            cap = CAPACITY_KWH[g]
            n_hours = max(float(gm_val.sum()), 1.0)
            eval_m = gm_val & (y_tr_all >= EVAL_MIN_RATIO * cap)
            scale = HOURS_PER_YEAR / n_hours
            n_ann = max(float(eval_m.sum()) * scale, 1.0)
            s_ann = max(float(y_tr_all[eval_m].sum()) * scale, 1.0)
            ns_by_g[g] = (n_ann, s_ann)

            y_bayes_in[gm_all] = bayes_optimal_from_quantiles(q_in_cal[gm_all], alphas, cap, n_ann, s_ann)
            # Shrinkage alpha_g selected on inner OOF official group Score
            y_med_in = q_in_cal[gm_val, mid_idx]
            y_b_in = y_bayes_in[gm_val]
            y_true_g = y_tr_all[gm_val]
            best_a, best_sc = 0.0, -1e9
            for a in ALPHA_SHRINK_GRID:
                cand = np.clip((1.0 - a) * y_med_in + a * y_b_in, 0.0, cap)
                sc = float(evaluate_group(y_true_g, cand, cap)["score"])
                if sc > best_sc + 1e-10:
                    best_sc, best_a = sc, float(a)
            alpha_by_g[g] = best_a

        # 4) Outer quantile fit on fd.tr -> predict fd.va -> CQR -> Bayes -> Shrinkage
        q_va_raw = _fit_predict_quantiles(fd.tr, fd.va, fd.feats2, alphas, ctx.seeds, n_estimators)
        gid_va = fd.va["group_id"].to_numpy()
        q_va_cal = apply_cqr_deltas(q_va_raw, gid_va, deltas)

        out = np.zeros(len(fd.va), dtype=np.float64)
        for g in TARGET_COLS:
            gm = gid_va == g
            if not gm.any():
                continue
            cap = CAPACITY_KWH[g]
            n_ann, s_ann = ns_by_g[g]
            y_b = bayes_optimal_from_quantiles(q_va_cal[gm], alphas, cap, n_ann, s_ann)
            y_m = q_va_cal[gm, mid_idx]
            a_g = alpha_by_g[g]
            out[gm] = np.clip((1.0 - a_g) * y_m + a_g * y_b, 0.0, cap)

        rec = {
            "n_val": int(len(out)),
            "n_quantiles": int(len(alphas)),
            "alpha_by_g": alpha_by_g,
            **cqr_diag,
        }
        fold_diag.append(rec)
        print(
            f"[E018] fold#{len(fold_diag)} Q={len(alphas)} CQR_cov_err={cqr_diag['inner_cqr_mean_cov_err']:.4f} "
            f"alpha_g={alpha_by_g}",
            flush=True,
        )
        return _finalize(out, fd.va)

    return fit_predict


def _load_json(path) -> Dict[str, object]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("meta", {})
        data.setdefault("experiments", {})
        return data
    return {"meta": {}, "experiments": {}}


def _save_result(key: str, rec: Dict[str, object], meta: Dict[str, object]) -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_json(RESULT_JSON_PATH)
    data["experiments"][key] = rec
    data["meta"].setdefault("E018", {}).update(meta)
    tmp = RESULT_JSON_PATH.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(RESULT_JSON_PATH)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--quantiles", type=int, default=9)
    ap.add_argument("--seeds", type=str, default="42")
    ap.add_argument("--n-estimators", type=int, default=360)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    st = run_selftest()
    if args.selftest:
        return

    from src.stage3_batch2 import CLEAN, run_gate_a_only
    from src.stage4_experiments import _build_stage4_context
    from src.validate import run_dual_gate_experiment

    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    n_q = 9 if args.smoke else args.quantiles
    n_est = 150 if args.smoke else args.n_estimators
    alphas = make_quantile_levels(n_q)
    key = f"E018_qpp_q{n_q}"

    if not args.smoke and not args.force:
        existing = _load_json(RESULT_JSON_PATH)["experiments"]
        if key in existing:
            print(f"[skip] {key} already in {RESULT_JSON_PATH} (use --force to rerun)")
            return

    ctx = _build_stage4_context(seeds[:1] if args.smoke else seeds, rebuild_base=False)
    use_physics = True
    fp = make_fp_e018(ctx, use_physics=use_physics, alphas=alphas, n_estimators=n_est)

    t0 = time.perf_counter()
    if args.smoke:
        ga = run_gate_a_only(ctx.bctx.base, ctx.bctx.outage_flags, fp, f"{key} [SMOKE]")
        print(
            f"[SMOKE done] {key} in {time.perf_counter()-t0:.1f}s | "
            f"Gate A Full={ga['full']['overall']['score']:.4f} "
            f"Clean={ga[CLEAN]['overall']['score']:.4f}"
        )
        return

    res = run_dual_gate_experiment(ctx.bctx.base, ctx.bctx.outage_flags, fp, key)
    dt = time.perf_counter() - t0
    OOFS_DIR.mkdir(parents=True, exist_ok=True)
    res["holdout_pred"].to_parquet(OOFS_DIR / f"oof_{key}_holdout.parquet", index=False)
    res["cv_oof"].to_parquet(OOFS_DIR / f"oof_{key}_cv.parquet", index=False)

    rec = {
        "name": key,
        "gate_a": res["gate_a"],
        "gate_b": res["gate_b"],
        "elapsed_sec": round(dt, 1),
        "config": {"quantiles": n_q, "seeds": list(seeds), "n_estimators": n_est},
        "diag": ctx.diag.get("qpp", []),
    }
    _save_result(key, rec, {"selftest": st, "last_key": key})
    print(
        f"[DONE] {key} ({dt:.1f}s) | Gate A Full={res['gate_a']['full']['overall']['score']:.4f} "
        f"Clean={res['gate_a'][CLEAN]['overall']['score']:.4f} | "
        f"Gate B Full={res['gate_b']['full']['overall']['score']:.4f} "
        f"Clean={res['gate_b'][CLEAN]['overall']['score']:.4f}"
    )


if __name__ == "__main__":
    main()
