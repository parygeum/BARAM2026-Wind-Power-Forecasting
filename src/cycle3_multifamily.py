"""Cycle 3 E024: Smooth-FICR Multi-Family Expansion — RTX 5060 CUDA XGBoost Smooth-FICR & F5/F7 CQR Quantile PP.

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Reference baselines:
   - Cycle 2 E019_smooth_ficr (LightGBM): Gate A Clean 0.6654 / Gate B Clean 0.6527
   - Cycle 2 E018_qpp_q9 (CQR Quantile):  Gate A Clean 0.6588 / Gate B Clean 0.6547
   - Cycle 1 E015_eres_cuda_xgb (XGB L1): Gate A Clean 0.6438 / Gate B Clean 0.6377

 [A] E024_xgb_cuda_sficr (RTX 5060 CUDA XGBoost Direct Smooth-FICR + F5[/F7]):
       - Native xgboost.train(device="cuda", tree_method="hist", enable_categorical=True)
         with custom Smooth-FICR + Huber objective (Gauss-Newton PSD Hessian + temperature
         annealing s: 0.02 -> 0.01 -> 0.005 across round thirds).
       - Optional Full-Support soft lower-tail anchor (--alpha-low > 0): keeps non-outage
         y < 0.10*C rows with wF=0, wN=alpha_low * wN_base to eliminate D028 upward bias.
       - Automatic base_margin verification in --selftest & every fold; CUDA failure falls
         back cleanly to CPU hist with logging (D030).

 [B] E024_qpp_f57 (CQR 9-Quantile Bayes PP upgraded with F5[/F7] + Stage-1 v2):
       - Reuses src.cycle2_quantile_pp CQR + 200-pt inverse-CDF expected Score maximizer
         on the enriched Cycle 3 feature & Stage-1 pipeline.

 [C] Outputs (strictly inside runs/cycle3/):
       runs/cycle3/metrics/cycle3_experiments.json (atomic merge-write)
       runs/cycle3/oofs/oof_{key}_{holdout,cv}.parquet

 Run:
   python -m src.cycle3_multifamily --selftest
   python -m src.cycle3_multifamily --smoke
   python -m src.cycle3_multifamily --only E024_xgb_cuda_sficr --seeds 42,2024,2026 --use-c3
   python -m src.cycle3_multifamily --only E024_qpp_f57 --seeds 42 --use-c3
=====================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import CAPACITY_KWH, EVAL_MIN_RATIO, ROOT_DIR, TARGET_COLS
from src.smooth_ficr import (
    DELTA,
    EPS,
    ETA,
    LAMBDA_DEFAULT,
    OBJ_SCALE,
    S_SCHEDULE,
    phi_and_derivs,
    temperature,
)

CYCLE3_DIR = ROOT_DIR / "runs" / "cycle3"
METRICS_DIR = CYCLE3_DIR / "metrics"
OOFS_DIR = CYCLE3_DIR / "oofs"
RESULT_JSON_PATH = METRICS_DIR / "cycle3_experiments.json"
DEFAULT_SEEDS: Tuple[int, ...] = (42, 2024, 2026)


def compute_fullsupport_omegas(
    y: np.ndarray,
    group_ids: np.ndarray,
    w: np.ndarray,
    alpha_low: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Smooth-FICR (wN, wF) supporting optional y < 0.10*C soft lower-tail anchors."""
    y = np.asarray(y, dtype=np.float64)
    gid = np.asarray(group_ids)
    w = np.asarray(w, dtype=np.float64)
    caps = pd.Series(gid).map(CAPACITY_KWH).to_numpy(dtype=np.float64)
    ev = y >= EVAL_MIN_RATIO * caps

    wN = np.zeros_like(y, dtype=np.float64)
    wF = np.zeros_like(y, dtype=np.float64)
    for g in TARGET_COLS:
        m = gid == g
        if not m.any():
            continue
        m_ev = m & ev
        N = max(float(m_ev.sum()), 1.0)
        S = max(float(y[m_ev].sum()), 1.0)
        wN[m_ev] = 1.0 / N
        wF[m_ev] = y[m_ev] / (4.0 * S)
        if alpha_low > 0.0:
            m_lo = m & (~ev)
            wN[m_lo] = float(alpha_low) / N
            wF[m_lo] = 0.0

    # Rescale using eval-row means so alpha_low doesn't distort main tier balance
    mean_n = max(float(wN[ev].mean()) if ev.any() else float(wN.mean()), 1e-12)
    mean_f = max(float(wF[ev].mean()) if ev.any() else 1.0, 1e-12)
    wN = (wN / mean_n) * w
    wF = (wF / mean_f) * w
    return wN, wF


class XgbSmoothFicrObj:
    """XGBoost custom objective (preds, dtrain) -> (grad, hess) with annealed Smooth-FICR + GN Hessian."""

    def __init__(
        self,
        y: np.ndarray,
        group_ids: np.ndarray,
        w: np.ndarray,
        base_margin: np.ndarray,
        lam: float,
        n_rounds: int,
        alpha_low: float = 0.0,
        schedule: Sequence[float] = S_SCHEDULE,
    ) -> None:
        self.y = np.ascontiguousarray(y, dtype=np.float64)
        self.C = pd.Series(group_ids).map(CAPACITY_KWH).to_numpy(dtype=np.float64)
        self.wN, self.wF = compute_fullsupport_omegas(self.y, group_ids, w, alpha_low=alpha_low)
        self.base = np.ascontiguousarray(base_margin, dtype=np.float64)
        self.lam = float(lam)
        self.n_rounds = int(n_rounds)
        self.schedule = tuple(schedule)
        self.calls = 0
        self.init_max_dev: Optional[float] = None

    def __call__(self, preds: np.ndarray, dtrain: xgb.DMatrix) -> Tuple[np.ndarray, np.ndarray]:
        p = np.asarray(preds, dtype=np.float64).ravel()
        if self.calls == 0:
            self.init_max_dev = float(np.max(np.abs(p - self.base)))
            assert self.init_max_dev <= 1e-2, f"XGB base_margin not in preds[0]: dev={self.init_max_dev}"
        s = temperature(self.calls, self.n_rounds, self.schedule)
        self.calls += 1

        e = (p - self.y) / self.C
        a = np.sqrt(e * e + EPS * EPS)
        _, d1, _ = phi_and_derivs(a, s)

        ae = np.abs(e)
        dh = np.clip(e, -DELTA, DELTA)
        d2h = np.where(ae <= DELTA, 1.0, ETA)

        g = (0.5 * self.lam * self.wN * dh + 0.5 * (1.0 - self.lam) * self.wF * d1 * (e / a)) / self.C
        h = (0.5 * self.lam * self.wN * d2h + 0.5 * (1.0 - self.lam) * self.wF * (d1 / a)) / (self.C * self.C)

        grad = (g * OBJ_SCALE).astype(np.float32)
        hess = np.maximum(h * OBJ_SCALE, 1e-4).astype(np.float32)
        return grad, hess


def fit_predict_xgb_sficr(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    gid_tr: np.ndarray,
    w_tr: np.ndarray,
    base_tr: np.ndarray,
    X_va: pd.DataFrame,
    base_va: np.ndarray,
    seeds: Sequence[int],
    lam: float = LAMBDA_DEFAULT,
    n_rounds: int = 600,
    alpha_low: float = 0.0,
) -> Tuple[np.ndarray, str]:
    dtr = xgb.DMatrix(X_tr, label=y_tr.astype(np.float32), enable_categorical=True)
    dtr.set_base_margin(base_tr.astype(np.float32))
    dva = xgb.DMatrix(X_va, enable_categorical=True)
    dva.set_base_margin(base_va.astype(np.float32))

    preds = []
    used_device = "cuda"
    for seed in seeds:
        obj = XgbSmoothFicrObj(y_tr, gid_tr, w_tr, base_tr, lam=lam, n_rounds=n_rounds, alpha_low=alpha_low)
        params = {
            "tree_method": "hist",
            "device": used_device,
            "max_depth": 6,
            "learning_rate": 0.03,
            "subsample": 0.8,
            "colsample_bytree": 0.75,
            "min_child_weight": 30.0,
            "reg_lambda": 5.0,
            "reg_alpha": 1.0,
            "max_bin": 256,
            "seed": int(seed),
            "disable_default_eval_metric": 1,
        }
        try:
            bst = xgb.train(params, dtr, num_boost_round=n_rounds, obj=obj)
        except xgb.core.XGBoostError as e:
            if used_device == "cuda":
                print(f"[warn] CUDA XGBoost failed ({e}); falling back to CPU hist", flush=True)
                used_device = "cpu"
                params["device"] = "cpu"
                obj = XgbSmoothFicrObj(y_tr, gid_tr, w_tr, base_tr, lam=lam, n_rounds=n_rounds, alpha_low=alpha_low)
                bst = xgb.train(params, dtr, num_boost_round=n_rounds, obj=obj)
            else:
                raise
        p_va = bst.predict(dva).astype(np.float64)
        preds.append(p_va)
    return np.mean(preds, axis=0), used_device


def run_selftest() -> Dict[str, object]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    n = 400
    X = pd.DataFrame({
        "group_id": pd.Categorical(rng.choice(TARGET_COLS, size=n), categories=TARGET_COLS),
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n),
    })
    gid = X["group_id"].astype(str).to_numpy()
    caps = np.array([CAPACITY_KWH[g] for g in gid])
    y = np.clip(0.5 * caps + 3000.0 * X["x1"].to_numpy() + rng.normal(0, 800, size=n), 0.0, caps)
    # Inject some y < 0.1*C rows
    y[:40] = 0.03 * caps[:40]
    base = np.clip(0.5 * caps + 1500.0 * X["x1"].to_numpy(), 0.0, caps)
    w = np.ones(n)

    wN, wF = compute_fullsupport_omegas(y, gid, w, alpha_low=0.25)
    assert np.all(wF[:40] == 0.0), "wF must be 0 for y < 0.1*C rows"
    assert np.all(wN[:40] > 0.0), "wN must be >0 for alpha_low=0.25"

    # Verify XGBoost CUDA/CPU custom Smooth-FICR + base_margin
    pred, dev = fit_predict_xgb_sficr(X, y, gid, w, base, X, base, seeds=[42], lam=0.5, n_rounds=30, alpha_low=0.25)
    mae_before = float(np.mean(np.abs(base - y) / caps))
    mae_after = float(np.mean(np.abs(pred - y) / caps))
    assert np.isfinite(pred).all() and mae_after < mae_before, f"XGB Smooth-FICR failed to improve: {mae_after} vs {mae_before}"
    dt = time.perf_counter() - t0
    print(f"[selftest] PASS in {dt:.2f}s | device={dev} | MAE/C {mae_before:.4f} -> {mae_after:.4f}")
    return {"device": dev, "mae_before": mae_before, "mae_after": mae_after}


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
    data["meta"].setdefault("E024", {}).update(meta)
    tmp = RESULT_JSON_PATH.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(RESULT_JSON_PATH)


def _prepare_fold(ctx, train_df: pd.DataFrame, val_df: pd.DataFrame, use_c3: bool, truncate: bool, alpha_low: float = 0.0):
    """Unified fold preparation supporting either Cycle 2 F5 or Cycle 3 F5+F7+Stage-1 v2."""
    if use_c3:
        from src.cycle3_stage1_features import C3Spec, prepare_cycle3_fold
        return prepare_cycle3_fold(
            ctx, train_df, val_df,
            C3Spec(stage1="v2", full_support=not truncate, alpha_low=max(alpha_low, 0.25), f57=True),
        )

    from src.cycle2_features import Cycle2FoldTransformer
    from src.stage3_experiments import _filter_train_fold
    from src.stage4_experiments import EresSpec, _eres_prepare

    tfc = Cycle2FoldTransformer().fit(train_df)
    tfc.assert_disjoint(val_df)
    tr_f = tfc.transform(train_df)
    va_f = tfc.transform(val_df)
    fd = _eres_prepare(ctx, tr_f, va_f, EresSpec(use_physics=True, add_f346=True, backend="lgb"))
    if not truncate:
        tr_full = _filter_train_fold(fd.tr_all, ctx.bctx.outage_flags, truncate=False)
        fd.tr = tr_full
    return fd


def make_fp_xgb_sficr(ctx, seeds: Sequence[int], lam: float, n_rounds: int, alpha_low: float, use_c3: bool):
    from src.stage3_batch2 import _finalize, _group_weights, _with_categoricals

    truncate = alpha_low <= 0.0
    diag = ctx.diag.setdefault("xgb_sficr", [])

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        fd = _prepare_fold(ctx, train_df, val_df, use_c3=use_c3, truncate=truncate, alpha_low=alpha_low)
        X_tr = _with_categoricals(fd.tr, fd.feats2)
        X_va = _with_categoricals(fd.va, fd.feats2)
        y_tr = fd.tr["target_kwh"].to_numpy(dtype=np.float64)
        gid_tr = fd.tr["group_id"].to_numpy()
        w_tr = _group_weights(gid_tr)
        base_tr = fd.tr["base_kwh"].to_numpy(dtype=np.float64)
        base_va = fd.va["base_kwh"].to_numpy(dtype=np.float64)

        p_va, dev = fit_predict_xgb_sficr(
            X_tr, y_tr, gid_tr, w_tr, base_tr, X_va, base_va,
            seeds=seeds, lam=lam, n_rounds=n_rounds, alpha_low=alpha_low,
        )
        diag.append({"n_val": int(len(p_va)), "n_tr": int(len(fd.tr)), "device": dev, "n_feats": len(fd.feats2)})
        print(f"[E024-XGB] fold#{len(diag)} dev={dev} n_tr={len(fd.tr)} feats={len(fd.feats2)} alpha_low={alpha_low}", flush=True)
        return _finalize(p_va, fd.va)

    return fit_predict


def make_fp_qpp_c3(ctx, seeds: Sequence[int], n_quantiles: int, n_estimators: int, use_c3: bool):
    from src.cycle2_quantile_pp import (
        ALPHA_SHRINK_GRID,
        HOURS_PER_YEAR,
        _fit_predict_quantiles,
        apply_cqr_deltas,
        bayes_optimal_from_quantiles,
        fit_cqr_deltas,
        make_quantile_levels,
    )
    from src.metrics import evaluate_group
    from src.stage3_batch2 import _finalize, _outage_mask, inner_purged_month_blocks
    from src.stage3_experiments import _filter_train_fold

    alphas = make_quantile_levels(n_quantiles)
    mid_idx = int(np.argmin(np.abs(alphas - 0.5)))
    diag = ctx.diag.setdefault("qpp_c3", [])

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        fd = _prepare_fold(ctx, train_df, val_df, use_c3=use_c3, truncate=True)
        b = _ctx_bctx(ctx)
        tr_all = fd.tr_all

        q_in = np.full((len(tr_all), len(alphas)), np.nan, dtype=np.float64)
        for fit_m, val_m in inner_purged_month_blocks(tr_all["forecast_kst_dtm"]):
            fit_rows = _filter_train_fold(tr_all.loc[fit_m], b.outage_flags, truncate=True)
            pred_rows = tr_all.loc[val_m]
            q_in[val_m] = _fit_predict_quantiles(fit_rows, pred_rows, fd.feats2, alphas, seeds[:1], n_estimators)
        assert np.isfinite(q_in).all()

        y_tr_all = tr_all["target_kwh"].to_numpy(dtype=np.float64)
        gid_tr_all = tr_all["group_id"].to_numpy()
        valid_tr = np.isfinite(y_tr_all) & ~_outage_mask(tr_all, b.outage_flags)
        deltas, cqr_diag = fit_cqr_deltas(y_tr_all, q_in, gid_tr_all, valid_tr, alphas)
        q_in_cal = apply_cqr_deltas(q_in, gid_tr_all, deltas)

        ns_by_g = {}
        alpha_by_g = {}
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

            y_b_in = bayes_optimal_from_quantiles(q_in_cal[gm_val], alphas, cap, n_ann, s_ann)
            y_m_in = q_in_cal[gm_val, mid_idx]
            y_true_g = y_tr_all[gm_val]
            best_a, best_sc = 0.0, -1e9
            for a in ALPHA_SHRINK_GRID:
                sc = float(evaluate_group(y_true_g, np.clip((1.0 - a) * y_m_in + a * y_b_in, 0.0, cap), cap)["score"])
                if sc > best_sc + 1e-10:
                    best_sc, best_a = sc, float(a)
            alpha_by_g[g] = best_a

        q_va_raw = _fit_predict_quantiles(fd.tr, fd.va, fd.feats2, alphas, seeds, n_estimators)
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
            out[gm] = np.clip((1.0 - alpha_by_g[g]) * y_m + alpha_by_g[g] * y_b, 0.0, cap)

        diag.append({"n_val": int(len(out)), "n_feats": len(fd.feats2), "alpha_by_g": alpha_by_g, **cqr_diag})
        print(f"[E024-QPP] fold#{len(diag)} feats={len(fd.feats2)} cov_err={cqr_diag['inner_cqr_mean_cov_err']:.4f}", flush=True)
        return _finalize(out, fd.va)

    return fit_predict


def _build_ctx(seeds: Sequence[int], use_c3: bool, smoke: bool = False):
    if use_c3:
        from src.cycle3_stage1_features import build_c3_context
        return build_c3_context(seeds, smoke=smoke)
    from src.cycle2_features import E017_ADOPTED_COLS, add_cycle2_stateless_features
    from src.stage4_experiments import _build_stage4_context

    ctx = _build_stage4_context(seeds, rebuild_base=False)
    ctx.bctx.base = add_cycle2_stateless_features(ctx.bctx.base)
    ctx.bctx.base_feats = list(dict.fromkeys(list(ctx.bctx.base_feats) + list(E017_ADOPTED_COLS)))
    return ctx


def _ctx_bctx(ctx):
    return ctx.s4.bctx if hasattr(ctx, "s4") else ctx.bctx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", type=str, default="E024_xgb_cuda_sficr")
    ap.add_argument("--seeds", type=str, default="42,2024,2026")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--alpha-low", type=float, default=0.0)
    ap.add_argument("--n-rounds", type=int, default=600)
    ap.add_argument("--quantiles", type=int, default=9)
    ap.add_argument("--qpp-trees", type=int, default=200)
    ap.add_argument("--use-c3", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    st = run_selftest()
    if args.selftest:
        return

    from src.stage3_batch2 import CLEAN, run_gate_a_only
    from src.validate import run_dual_gate_experiment

    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    keys = [k.strip() for k in args.only.split(",") if k.strip()]
    ctx = _build_ctx(seeds[:1] if args.smoke else seeds, use_c3=args.use_c3, smoke=args.smoke)
    bctx = _ctx_bctx(ctx)

    for key in keys:
        if not args.smoke and not args.force and key in _load_json(RESULT_JSON_PATH)["experiments"]:
            print(f"[skip] {key} already completed")
            continue
        ctx.diag.clear()
        if key.startswith("E024_xgb"):
            fp = make_fp_xgb_sficr(
                ctx, seeds=seeds[:1] if args.smoke else seeds,
                lam=args.lam, n_rounds=150 if args.smoke else args.n_rounds,
                alpha_low=args.alpha_low, use_c3=args.use_c3,
            )
        elif key.startswith("E024_qpp"):
            fp = make_fp_qpp_c3(
                ctx, seeds=seeds[:1], n_quantiles=args.quantiles,
                n_estimators=100 if args.smoke else args.qpp_trees, use_c3=args.use_c3,
            )
        else:
            raise ValueError(f"Unknown key {key}")

        t0 = time.perf_counter()
        if args.smoke:
            ga = run_gate_a_only(bctx.base, bctx.outage_flags, fp, f"{key} [SMOKE]")
            print(
                f"[SMOKE done] {key} in {time.perf_counter()-t0:.1f}s | "
                f"Gate A Full={ga['full']['overall']['score']:.4f} Clean={ga[CLEAN]['overall']['score']:.4f}"
            )
            continue

        res = run_dual_gate_experiment(bctx.base, bctx.outage_flags, fp, key)
        dt = time.perf_counter() - t0
        OOFS_DIR.mkdir(parents=True, exist_ok=True)
        res["holdout_pred"].to_parquet(OOFS_DIR / f"oof_{key}_holdout.parquet", index=False)
        res["cv_oof"].to_parquet(OOFS_DIR / f"oof_{key}_cv.parquet", index=False)
        rec = {
            "name": key,
            "gate_a": res["gate_a"],
            "gate_b": res["gate_b"],
            "elapsed_sec": round(dt, 1),
            "config": {"lam": args.lam, "alpha_low": args.alpha_low, "use_c3": args.use_c3, "seeds": list(seeds)},
            "diag": dict(ctx.diag),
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
