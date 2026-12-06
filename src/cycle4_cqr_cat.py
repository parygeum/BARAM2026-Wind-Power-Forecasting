"""Cycle 4 E029 & E030: Oblivious-Tree CatBoost 19-Quantile MultiQuantile CQR Bayes PP & Upgraded F5/F7+S1v2 LGB CQR.

=====================================================================================
WORKFLOW MAP  (D030: read this block first)
=====================================================================================
 Reference baselines:
   - Cycle 2 c2_E018_qpp_q9 (LGB 9Q CQR, E014 feats): Gate A Clean 0.6588 / Gate B Clean 0.6547
   - Cycle 3 E026_4family_exact:                      Gate A Clean 0.6713 / Gate B Clean 0.6617

 [A] E030_cat_mq19_cqr (Symmetric Oblivious-Tree 19-Quantile Single-Model + CQR Bayes PP):
       - Fits ONE CatBoostRegressor(loss_function="MultiQuantile:alpha=0.05,0.10,...,0.95",
         depth=6, l2_leaf_reg=5.0) jointly on capacity-normalized E-res residual
         r_i = (y_i - base_kwh_i) / C_g with F5+F7 + Stage-1 v2 features!
       - Reconstructs all 19 quantiles: q_k = clip(base_kwh + C_g * r_hat_k, 0, C_g) +
         Chernozhukov rearrangement.
       - Strictly inside outer train fold: 6-fold purged(+-48h) inner OOF -> CQR additive
         calibration delta_k (cov_err -> 0) -> 200-pt inverse-CDF sample-wise expected Score
         maximization -> per-group shrinkage alpha_g selected on inner OOF official Score.
       - Brings BOTH (1) 19-quantile fine resolution AND (2) symmetric oblivious-tree
         inductive bias (completely distinct from XGB depth-wise & LGB leaf-wise!).

 [B] E029_lgb_q9_c3 (Upgraded F5+F7 + Stage-1 v2 LightGBM 9-Quantile CQR Bayes PP):
       - Upgrades c2_E018_qpp_q9 (20% weight in E026) with Cycle 3 winning F5+F7 + Stage-1 v2.

 [C] Outputs (strictly inside runs/cycle4/):
       runs/cycle4/metrics/cycle4_experiments.json (atomic merge-write)
       runs/cycle4/oofs/oof_{key}_{holdout,cv}.parquet

 Run:
   python -m src.cycle4_cqr_cat --selftest
   python -m src.cycle4_cqr_cat --smoke --only E030_cat_mq19_cqr
   python -m src.cycle4_cqr_cat --only E030_cat_mq19_cqr --seeds 42,2024,2026 --iterations 700
   python -m src.cycle4_cqr_cat --only E029_lgb_q9_c3 --seeds 42 --qpp-trees 200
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
from catboost import CatBoostRegressor, Pool

from src.config import CAPACITY_KWH, EVAL_MIN_RATIO, ROOT_DIR, TARGET_COLS
from src.cycle2_quantile_pp import (
    ALPHA_SHRINK_GRID,
    HOURS_PER_YEAR,
    _fit_predict_quantiles,
    apply_cqr_deltas,
    bayes_optimal_from_quantiles,
    fit_cqr_deltas,
    make_quantile_levels,
    rearrange_and_clip,
)
from src.cycle3_stage1_features import C3Spec, build_c3_context, prepare_cycle3_fold
from src.metrics import evaluate_group

CYCLE4_DIR = ROOT_DIR / "runs" / "cycle4"
METRICS_DIR = CYCLE4_DIR / "metrics"
OOFS_DIR = CYCLE4_DIR / "oofs"
RESULT_JSON_PATH = METRICS_DIR / "cycle4_experiments.json"
DEFAULT_SEEDS: Tuple[int, ...] = (42, 2024, 2026)


def _cat_prep_df(df: pd.DataFrame, feats: List[str]) -> Tuple[pd.DataFrame, List[int]]:
    X = df[feats].copy()
    cat_idx = []
    for i, c in enumerate(feats):
        if c == "group_id" or str(X[c].dtype) in ("object", "category", "string"):
            X[c] = X[c].astype(str)
            cat_idx.append(i)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(np.float32)
    return X, cat_idx


def fit_predict_cat_multiquantile(
    fit_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    feats: List[str],
    alphas: np.ndarray,
    seeds: Sequence[int],
    iterations: int = 700,
    depth: int = 6,
) -> np.ndarray:
    """Fit single-model CatBoost MultiQuantile on normalized residual r = (y - base)/C."""
    from src.stage3_batch2 import _group_weights

    X_tr, cat_idx = _cat_prep_df(fit_df, feats)
    X_va, _ = _cat_prep_df(pred_df, feats)

    y_tr = fit_df["target_kwh"].to_numpy(dtype=np.float64)
    gid_tr = fit_df["group_id"].to_numpy()
    cap_tr = np.array([CAPACITY_KWH[g] for g in gid_tr], dtype=np.float64)
    base_tr = fit_df["base_kwh"].to_numpy(dtype=np.float64)
    r_tr = (y_tr - base_tr) / cap_tr
    w_tr = _group_weights(gid_tr)

    gid_va = pred_df["group_id"].to_numpy()
    cap_va = np.array([CAPACITY_KWH[g] for g in gid_va], dtype=np.float64)
    base_va = pred_df["base_kwh"].to_numpy(dtype=np.float64)

    alpha_str = ",".join(f"{float(a):.4g}" for a in alphas)
    loss_fn = f"MultiQuantile:alpha={alpha_str}"
    pool_tr = Pool(X_tr, label=r_tr, weight=w_tr, cat_features=cat_idx)
    pool_va = Pool(X_va, cat_features=cat_idx)

    q_acc = np.zeros((len(pred_df), len(alphas)), dtype=np.float64)
    for seed in seeds:
        model = CatBoostRegressor(
            loss_function=loss_fn,
            iterations=int(iterations),
            learning_rate=0.045,
            depth=int(depth),
            l2_leaf_reg=5.0,
            random_seed=int(seed),
            thread_count=-1,
            verbose=False,
        )
        model.fit(pool_tr)
        r_hat = np.asarray(model.predict(pool_va), dtype=np.float64)  # (N_va, Q)
        q_acc += base_va[:, None] + cap_va[:, None] * r_hat
    q_acc /= float(len(seeds))
    return rearrange_and_clip(q_acc, cap_va)


def run_selftest() -> Dict[str, object]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    n = 400
    alphas = make_quantile_levels(19)
    gids = rng.choice(TARGET_COLS, size=n)
    caps = np.array([CAPACITY_KWH[g] for g in gids], dtype=np.float64)
    x1 = rng.normal(size=n)
    base = np.clip(0.5 * caps + 2000.0 * x1, 0.0, caps)
    y = np.clip(base + rng.normal(0.0, 1500.0, size=n), 0.12 * caps, caps)
    df = pd.DataFrame({"group_id": gids, "x1": x1, "x2": rng.normal(size=n), "base_kwh": base, "target_kwh": y})

    q_pred = fit_predict_cat_multiquantile(df, df, ["group_id", "x1", "x2"], alphas, seeds=[42], iterations=40, depth=4)
    assert q_pred.shape == (n, 19), f"bad shape {q_pred.shape}"
    assert np.isfinite(q_pred).all()
    assert np.all(np.diff(q_pred, axis=1) >= -1e-9), "quantile crossing after rearrangement"
    assert np.all(q_pred >= -1e-9) and np.all(q_pred <= caps[:, None] + 1e-9)
    dt = time.perf_counter() - t0
    print(f"[selftest] PASS in {dt:.2f}s | CatBoost MultiQuantile 19Q shape={q_pred.shape}")
    return {"elapsed_sec": round(dt, 2), "n_quantiles": 19}


def make_fp_cqr_c4(
    ctx,
    backend: str,
    alphas: np.ndarray,
    seeds: Sequence[int],
    iterations: int = 400,
    depth: int = 5,
    qpp_trees: int = 200,
):
    """Fold fit_predict for E030 (CatBoost MultiQuantile) or E029 (LGB 9Q) on Cycle 3 F5+F7+S1v2."""
    from src.stage3_batch2 import _finalize, _outage_mask, inner_purged_month_blocks
    from src.stage3_experiments import _filter_train_fold

    mid_idx = int(np.argmin(np.abs(alphas - 0.5)))
    diag = ctx.diag.setdefault(f"cqr_{backend}", [])
    spec = C3Spec(stage1="v2", full_support=False, f57=True)

    def _fit_q(fit_rows, pred_rows, feats2, s_list):
        if backend == "cat":
            return fit_predict_cat_multiquantile(fit_rows, pred_rows, feats2, alphas, s_list, iterations=iterations, depth=depth)
        return _fit_predict_quantiles(fit_rows, pred_rows, feats2, alphas, s_list, n_estimators=qpp_trees)

    def fit_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        t0 = time.perf_counter()
        fd = prepare_cycle3_fold(ctx, train_df, val_df, spec)
        b = ctx.s4.bctx
        tr_all = fd.tr_all

        # 1) Inner 6-fold purged OOF quantiles (1 seed for speed)
        q_in = np.full((len(tr_all), len(alphas)), np.nan, dtype=np.float64)
        for fit_m, val_m in inner_purged_month_blocks(tr_all["forecast_kst_dtm"]):
            fit_rows = _filter_train_fold(tr_all.loc[fit_m], b.outage_flags, truncate=True)
            pred_rows = tr_all.loc[val_m]
            q_in[val_m] = _fit_q(fit_rows, pred_rows, fd.feats2, seeds[:1])
        assert np.isfinite(q_in).all()

        y_tr_all = tr_all["target_kwh"].to_numpy(dtype=np.float64)
        gid_tr_all = tr_all["group_id"].to_numpy()
        valid_tr = np.isfinite(y_tr_all) & ~_outage_mask(tr_all, b.outage_flags)

        # 2) CQR calibration on outer train fold
        deltas, cqr_diag = fit_cqr_deltas(y_tr_all, q_in, gid_tr_all, valid_tr, alphas)
        q_in_cal = apply_cqr_deltas(q_in, gid_tr_all, deltas)

        # 3) Annualized N_g, S_g + per-group shrinkage alpha_g on inner OOF
        ns_by_g: Dict[str, Tuple[float, float]] = {}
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

            y_b_in = bayes_optimal_from_quantiles(q_in_cal[gm_val], alphas, cap, n_ann, s_ann)
            y_m_in = q_in_cal[gm_val, mid_idx]
            y_true_g = y_tr_all[gm_val]
            best_a, best_sc = 0.0, -1e9
            for a in ALPHA_SHRINK_GRID:
                sc = float(evaluate_group(y_true_g, np.clip((1.0 - a) * y_m_in + a * y_b_in, 0.0, cap), cap)["score"])
                if sc > best_sc + 1e-10:
                    best_sc, best_a = sc, float(a)
            alpha_by_g[g] = best_a

        # 4) Outer quantile fit -> CQR -> sample-wise Bayes -> shrinkage
        q_va_raw = _fit_q(fd.tr, fd.va, fd.feats2, seeds)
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

        rec = {
            "n_val": int(len(out)), "backend": backend, "n_q": len(alphas),
            "n_feats": len(fd.feats2), "alpha_by_g": alpha_by_g, "sec": round(time.perf_counter() - t0, 1),
            **cqr_diag,
        }
        diag.append(rec)
        print(
            f"[C4-CQR-{backend.upper()}] fold#{len(diag)} Q={len(alphas)} feats={len(fd.feats2)} "
            f"cov_err={cqr_diag['inner_cqr_mean_cov_err']:.4f} alpha_g={alpha_by_g} ({rec['sec']}s)",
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
    data["meta"].setdefault("C4_CQR", {}).update(meta)
    tmp = RESULT_JSON_PATH.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(RESULT_JSON_PATH)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", type=str, default="E030_cat_mq19_cqr")
    ap.add_argument("--seeds", type=str, default="42,2024,2026")
    ap.add_argument("--iterations", type=int, default=400)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--quantiles", type=int, default=9)
    ap.add_argument("--qpp-trees", type=int, default=200)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    st = run_selftest()
    if args.selftest:
        return

    from src.stage3_batch2 import CLEAN, run_gate_a_only
    from src.validate import run_dual_gate_experiment

    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    keys = [k.strip() for k in args.only.split(",") if k.strip()]
    ctx = build_c3_context(seeds[:1] if args.smoke else seeds, smoke=args.smoke)
    bctx = ctx.s4.bctx

    for key in keys:
        if not args.smoke and not args.force and key in _load_json(RESULT_JSON_PATH)["experiments"]:
            print(f"[skip] {key} already completed")
            continue
        ctx.diag.clear()
        if key.startswith("E030_cat"):
            fp = make_fp_cqr_c4(
                ctx, backend="cat", alphas=make_quantile_levels(args.quantiles),
                seeds=seeds[:1] if args.smoke else seeds,
                iterations=150 if args.smoke else args.iterations,
                depth=args.depth,
            )
        elif key == "E029_lgb_q9_c3":
            fp = make_fp_cqr_c4(
                ctx, backend="lgb", alphas=make_quantile_levels(9),
                seeds=seeds[:1],
                qpp_trees=100 if args.smoke else args.qpp_trees,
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
            "config": {"iterations": args.iterations, "qpp_trees": args.qpp_trees, "seeds": list(seeds)},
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
